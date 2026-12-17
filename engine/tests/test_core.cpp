#include <gtest/gtest.h>

#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/core/zobrist.hpp"

#include <random>

using namespace shogi;

namespace {

Bitboard naive_ray_attacks(Square sq, const Bitboard& occ,
                           const int df[], const int dr[], int n_dirs) {
    Bitboard res = Bitboard::empty();
    const int f0 = static_cast<int>(file_of(sq));
    const int r0 = static_cast<int>(rank_of(sq));
    for (int d = 0; d < n_dirs; ++d) {
        int f = f0 + df[d];
        int r = r0 + dr[d];
        while (f >= 0 && f < FILE_NB && r >= 0 && r < RANK_NB) {
            Square s = make_square(static_cast<File>(f), static_cast<Rank>(r));
            res.set(s);
            if (occ.test(s)) break;
            f += df[d];
            r += dr[d];
        }
    }
    return res;
}

} // namespace

TEST(BitboardTest, BasicOperationsAndUnusedBits) {
    bb::init();
    Bitboard b = Bitboard::empty();
    EXPECT_TRUE(b.none());
    EXPECT_FALSE(b.any());
    EXPECT_EQ(b.popcount(), 0);

    Bitboard all = ~b;
    EXPECT_EQ(all.popcount(), 81);
    EXPECT_EQ(all.p[0] >> 63, 0ULL);
    EXPECT_EQ(all.p[1] >> 18, 0ULL);

    // Test squares spanning the 63-bit boundary (SQ_79 = 62, SQ_81 = 63, SQ_99 = 80)
    b.set(SQ_11);
    b.set(SQ_79);
    b.set(SQ_81);
    b.set(SQ_99);
    EXPECT_EQ(b.popcount(), 4);
    EXPECT_TRUE(b.more_than_one());
    EXPECT_EQ(b.pop_lsb(), SQ_11);
    EXPECT_EQ(b.pop_lsb(), SQ_79);
    EXPECT_EQ(b.pop_lsb(), SQ_81);
    EXPECT_FALSE(b.more_than_one());
    EXPECT_EQ(b.pop_lsb(), SQ_99);
    EXPECT_TRUE(b.none());
}

TEST(BitboardTest, SlidingAttacksMatchNaiveRayCast) {
    bb::init();
    std::mt19937_64 rng(42);

    constexpr int rook_df[4] = {-1, 1, 0, 0};
    constexpr int rook_dr[4] = {0, 0, -1, 1};
    constexpr int bish_df[4] = {-1, -1, 1, 1};
    constexpr int bish_dr[4] = {-1, 1, -1, 1};
    constexpr int b_lance_df[1] = {0};
    constexpr int b_lance_dr[1] = {-1};
    constexpr int w_lance_df[1] = {0};
    constexpr int w_lance_dr[1] = {1};

    for (int trial = 0; trial < 200; ++trial) {
        Bitboard occ(rng() & Bitboard::ALL_MASK_P0, rng() & Bitboard::ALL_MASK_P1);
        for (int s = 0; s < SQ_NB; ++s) {
            Square sq = static_cast<Square>(s);
            EXPECT_EQ(bb::rook_attacks(sq, occ),
                      naive_ray_attacks(sq, occ, rook_df, rook_dr, 4));
            EXPECT_EQ(bb::bishop_attacks(sq, occ),
                      naive_ray_attacks(sq, occ, bish_df, bish_dr, 4));
            EXPECT_EQ(bb::lance_attacks(BLACK, sq, occ),
                      naive_ray_attacks(sq, occ, b_lance_df, b_lance_dr, 1));
            EXPECT_EQ(bb::lance_attacks(WHITE, sq, occ),
                      naive_ray_attacks(sq, occ, w_lance_df, w_lance_dr, 1));
        }
    }
}

TEST(PositionTest, SfenRoundTripAndConsistency) {
    Position pos;
    StateInfo st;

    ASSERT_TRUE(pos.set_startpos(st));
    EXPECT_TRUE(pos.is_consistent());
    EXPECT_EQ(pos.to_sfen(), std::string(STARTPOS_SFEN));
    EXPECT_EQ(pos.king_square(BLACK), SQ_59);
    EXPECT_EQ(pos.king_square(WHITE), SQ_51);
    EXPECT_FALSE(pos.in_check());

    // Complex midgame SFEN with promoted pieces and multi-count hands
    const std::string complex_sfen =
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 42";
    ASSERT_TRUE(pos.set_sfen(complex_sfen, st));
    EXPECT_TRUE(pos.is_consistent());
    EXPECT_EQ(pos.to_sfen(), complex_sfen);
    EXPECT_EQ(pos.side_to_move(), WHITE);
    EXPECT_EQ(pos.hand(BLACK).count(ROOK), 1U);
    EXPECT_EQ(pos.hand(BLACK).count(GOLD), 1U);
    EXPECT_EQ(pos.hand(WHITE).count(PAWN), 5U);
    EXPECT_EQ(pos.game_ply(), 42);

    // Invalid SFENs must be rejected
    EXPECT_FALSE(pos.set_sfen("invalid", st));
    EXPECT_FALSE(pos.set_sfen("9/9/9/9/9/9/9/9 b - 1", st)); // Only 8 ranks
    EXPECT_FALSE(pos.set_sfen("9/9/9/9/9/9/9/9/9 x - 1", st)); // Bad turn
}

TEST(PositionTest, DoUndoRestoresExactState) {
    Position pos;
    StateInfo root_st;
    ASSERT_TRUE(pos.set_startpos(root_st));

    const std::string orig_sfen = pos.to_sfen();
    const Key orig_key = pos.key();

    MoveList list1;
    generate_legal(pos, list1);
    StateInfo st1, st2;

    for (Move m1 : list1) {
        pos.do_move(m1, st1);
        ASSERT_TRUE(pos.is_consistent()) << "After move " << m1.to_usi();

        MoveList list2;
        generate_legal(pos, list2);
        for (Move m2 : list2) {
            pos.do_move(m2, st2);
            ASSERT_TRUE(pos.is_consistent()) << "After " << m1.to_usi() << " " << m2.to_usi();
            pos.undo_move(m2);
        }

        pos.undo_move(m1);
        ASSERT_TRUE(pos.is_consistent());
        EXPECT_EQ(pos.key(), orig_key);
        EXPECT_EQ(pos.to_sfen(), orig_sfen);
    }
}

TEST(PositionTest, NormalRepetitionIsDraw) {
    Position pos;
    StateInfo states[20];
    ASSERT_TRUE(pos.set_startpos(states[0]));

    // Repeat a 4-ply cycle (2h3h, 8b7b, 3h2h, 7b8b) three times to reach 4th occurrence
    const char* cycle[4] = {"2h3h", "8b7b", "3h2h", "7b8b"};
    int idx = 0;
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 4; ++i) {
            Move m = pos.parse_usi_move(cycle[i]);
            ASSERT_FALSE(m.is_none()) << cycle[i];
            ASSERT_TRUE(is_legal_move(pos, m)) << cycle[i];
            pos.do_move(m, states[idx + 1]);
            ++idx;

            if (rep == 2 && i == 3) {
                EXPECT_EQ(pos.is_repetition(), RepetitionState::DRAW);
            } else {
                EXPECT_EQ(pos.is_repetition(), RepetitionState::NONE);
            }
        }
    }
}

TEST(PositionTest, PerpetualCheckRepetitionWinAndLose) {
    // Black Rook at 2b checks White King at 1a (by moving 2b <-> 2a? Wait: Rook on 2c checks 1a via 2a/1c).
    // Simple clean setup:
    // White King on 5a, White Golds on 4b & 6b? No, let White King oscillate 5a <-> 4a,
    // and Black Rook oscillate 5c <-> 4c, with White pawns blocking nothing, Black King safely at 5i.
    // Wait: if Black Rook moves 4c -> 5c (checks 5a), White King moves 5a -> 4a (evades),
    // Black Rook moves 5c -> 4c (checks 4a), White King moves 4a -> 5a (evades).
    // Add White Lances on 3a, 6a and White Pawns on 3b, 6b? Not even needed, just play that exact sequence!
    Position pos;
    StateInfo states[20];
    ASSERT_TRUE(pos.set_sfen("4k4/9/5R3/9/9/9/9/9/4K4 b - 1", states[0]));

    const char* cycle[4] = {"4c5c", "5a4a", "5c4c", "4a5a"};
    int idx = 0;
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 4; ++i) {
            Move m = pos.parse_usi_move(cycle[i]);
            ASSERT_FALSE(m.is_none()) << cycle[i];
            ASSERT_TRUE(is_legal_move(pos, m)) << cycle[i];
            pos.do_move(m, states[idx + 1]);
            ++idx;

            if (rep == 2 && i == 3) {
                // At 4th occurrence of start position (Black to move),
                // Black gave perpetual check on every move -> Black LOSES!
                EXPECT_EQ(pos.is_repetition(), RepetitionState::LOSE);
            }
        }
    }

    // One more Black check reaches 4th occurrence of the White-to-move checked position!
    Move m_extra = pos.parse_usi_move("4c5c");
    ASSERT_TRUE(is_legal_move(pos, m_extra));
    pos.do_move(m_extra, states[idx + 1]);
    // Now White to move, Black gave perpetual check -> White WINS!
    EXPECT_EQ(pos.is_repetition(), RepetitionState::WIN);
}
