#include <gtest/gtest.h>

#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

using namespace shogi;

namespace {

// Completely independent brute-force legal move oracle (no pin/evasion/uchifuzume shortcuts).
// Generates all pseudo-legal moves, executes each move, checks king safety, and for pawn drops
// checks whether the opponent has at least one legal reply (detecting uchifuzume directly).
std::vector<Move> naive_generate_legal(Position& pos, bool check_uchifuzume = true) {
    const Color us = pos.side_to_move();
    const Color them = ~us;
    std::vector<Move> legal;

    auto try_move = [&](Move m) {
        StateInfo st;
        pos.do_move(m, st);
        const Square our_ksq = pos.king_square(us);
        bool king_safe = (our_ksq == SQ_NONE) || pos.attackers_to(them, our_ksq).none();
        bool illegal_uchifuzume = false;
        if (king_safe && check_uchifuzume && m.is_drop() && m.drop_piece_type() == PAWN) {
            // If this pawn drop gives check and opponent has ZERO legal replies, it is uchifuzume!
            if (pos.in_check()) {
                auto replies = naive_generate_legal(pos, false);
                if (replies.empty()) {
                    illegal_uchifuzume = true;
                }
            }
        }
        pos.undo_move(m);
        if (king_safe && !illegal_uchifuzume) {
            legal.push_back(m);
        }
    };

    const Bitboard occ = pos.occupied();

    // 1. All board moves
    for (int s = 0; s < SQ_NB; ++s) {
        const Square from = static_cast<Square>(s);
        const Piece pc = pos.piece_on(from);
        if (pc == NO_PIECE || color_of(pc) != us) continue;
        const PieceType pt = type_of(pc);

        Bitboard att = bb::piece_attacks(us, pt, from, occ) & ~pos.pieces(us);
        while (att.any()) {
            const Square to = att.pop_lsb();
            const Piece cap = pos.piece_on(to);
            const Rank rr = relative_rank(us, to);

            const bool can_prom = can_promote(pt) && (is_promotion_zone(us, from) || is_promotion_zone(us, to));
            const bool dead_unprom = ((pt == PAWN || pt == LANCE) && rr == RANK_1)
                                  || (pt == KNIGHT && rr <= RANK_2);

            if (can_prom) {
                try_move(Move::make_move(from, to, pc, cap, true));
            }
            if (!dead_unprom) {
                try_move(Move::make_move(from, to, pc, cap, false));
            }
        }
    }

    // 2. All drops
    const Hand h = pos.hand(us);
    for (int pt_i = PAWN; pt_i <= GOLD; ++pt_i) {
        const PieceType pt = static_cast<PieceType>(pt_i);
        if (!h.has(pt)) continue;

        for (int s = 0; s < SQ_NB; ++s) {
            const Square to = static_cast<Square>(s);
            if (pos.piece_on(to) != NO_PIECE) continue;
            const Rank rr = relative_rank(us, to);
            if ((pt == PAWN || pt == LANCE) && rr == RANK_1) continue;
            if (pt == KNIGHT && rr <= RANK_2) continue;
            if (pt == PAWN && (pos.pieces(us, PAWN) & bb::file_bb(file_of(to))).any()) continue;

            try_move(Move::make_drop(pt, to, us));
        }
    }

    return legal;
}

void verify_against_oracle_recursive(Position& pos, int depth) {
    MoveList fast_list;
    generate_legal(pos, fast_list);
    auto oracle_list = naive_generate_legal(pos);

    std::set<uint32_t> fast_set;
    for (Move m : fast_list) fast_set.insert(m.raw());
    std::set<uint32_t> oracle_set;
    for (Move m : oracle_list) oracle_set.insert(m.raw());

    ASSERT_EQ(fast_list.size(), fast_set.size()) << "Duplicate moves in SFEN: " << pos.to_sfen();
    ASSERT_EQ(fast_set, oracle_set) << "Mismatch vs oracle in SFEN: " << pos.to_sfen();

    if (depth <= 1) return;

    StateInfo st;
    for (Move m : fast_list) {
        pos.do_move(m, st);
        verify_against_oracle_recursive(pos, depth - 1);
        pos.undo_move(m);
    }
}

} // namespace

TEST(PerftTest, StartposExactCountsDepth1To5) {
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    EXPECT_EQ(perft(pos, 1), 30ULL);
    EXPECT_EQ(perft(pos, 2), 900ULL);
    EXPECT_EQ(perft(pos, 3), 25470ULL);
    EXPECT_EQ(perft(pos, 4), 719731ULL);
    EXPECT_EQ(perft(pos, 5), 19861490ULL);
}

TEST(PerftTest, MatchesBruteForceOracleOnComplexPositions) {
    // A diverse set of tactical positions covering checks, double checks, pins,
    // promotions, captures, drops, nifu, and uchifuzume.
    const std::vector<std::string> test_sfens = {
        std::string(STARTPOS_SFEN),
        // Complex midgame with hands and promoted pieces
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        // Near-uchifuzume & pin tactics
        "3lkg2R/3l1l3/4G4/9/9/9/9/9/4K4 b 2P 1",
        // Mutual checks and promotion zone combat
        "lnsg1gsnl/1r4kb1/p1pppp1pp/1p4p2/9/2P3P2/PP1PPP1PP/1BG3SR1/LNS1KG1NL b - 1",
        // Heavy drop & evasion position
        "4k4/4r4/4P4/2b3B2/9/9/4p4/4R4/4K4 b RBGSLNP2p 1",
    };

    for (const auto& sfen : test_sfens) {
        Position pos;
        StateInfo st;
        ASSERT_TRUE(pos.set_sfen(sfen, st)) << sfen;
        // Depth 2 exhaustive oracle check tests both root and all child positions
        verify_against_oracle_recursive(pos, 2);
    }
}

TEST(PerftTest, MaxLegalMovesPosition593) {
    // Famous Shogi position with 593 legal moves (the theoretical maximum in a legal game)
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1", st));

    MoveList list;
    generate_legal(pos, list);
    EXPECT_EQ(list.size(), 593U);
}
