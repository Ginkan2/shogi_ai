#include <gtest/gtest.h>

#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace shogi;

namespace {

bool has_usi_move(const Position& pos, const std::string& usi) {
    MoveList list;
    generate_legal(pos, list);
    for (Move m : list) {
        if (m.to_usi() == usi) return true;
    }
    return false;
}

} // namespace

TEST(MoveGenTest, StartposMoveCount) {
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    MoveList list;
    generate_legal(pos, list);
    EXPECT_EQ(list.size(), 30U);
}

TEST(MoveGenTest, NifuRule) {
    // Black unpromoted pawn on 5g, Black tokin (+P) on 4g, White pawn on 3c, Black has P in hand
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/9/6p2/9/9/9/4P+P3/9/4K4 b P 1", st));

    // File 5 already has Black's unpromoted pawn -> Nifu (illegal)
    EXPECT_FALSE(has_usi_move(pos, "P*5e"));
    // File 4 has Black's promoted pawn (tokin) -> NOT Nifu (legal)
    EXPECT_TRUE(has_usi_move(pos, "P*4e"));
    // File 3 has opponent's pawn only -> NOT Nifu (legal)
    EXPECT_TRUE(has_usi_move(pos, "P*3e"));
    // Rank 1 (last rank for Black) -> Dead rank (illegal)
    EXPECT_FALSE(has_usi_move(pos, "P*2a"));
    EXPECT_TRUE(has_usi_move(pos, "P*2b"));
}

TEST(MoveGenTest, UchifuzumeStrictAndSubtleCases) {
    Position pos;
    StateInfo st;

    // 1. Classic true uchifuzume: White King at 5a surrounded by own pieces at 4a, 6a, 4b, 6b;
    //    Black Gold at 5c defends 5b. Dropping P*5b is illegal uchifuzume!
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_TRUE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_FALSE(has_usi_move(pos, "P*5b"));

    // 2. Apparent uchifuzume: King can escape to 6a (6a is empty and safe) -> legal!
    ASSERT_TRUE(pos.set_sfen("4kl3/3l1l3/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_FALSE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 3. Apparent uchifuzume: 5b is NOT defended (no Black Gold at 5c), so King can capture P*5b -> legal!
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/9/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_FALSE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 4. Apparent uchifuzume: White Gold at 4a can capture on 5b -> legal!
    ASSERT_TRUE(pos.set_sfen("3lkg3/3l1l3/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_FALSE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 5. Subtle true uchifuzume: White Gold at 4a attacks 5b, BUT is pinned to White King at 5a by Black Rook at 1a!
    ASSERT_TRUE(pos.set_sfen("3lkg2R/3l1l3/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_TRUE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_FALSE(has_usi_move(pos, "P*5b"));

    // 6. Subtle NON-uchifuzume: Black Bishop at 3d attacks 6a through 5b.
    //    Dropping P*5b BLOCKS the Black Bishop's diagonal, opening 6a as an escape square for White King!
    //    (Note: 4b is blocked by White Lance, 6b by White Lance, 4a by White Lance, 5b defended by Black Gold at 5c)
    ASSERT_TRUE(pos.set_sfen("4kl3/3l1l3/4G4/6B2/9/9/9/9/4K4 b P 1", st));
    EXPECT_FALSE(pos.is_pawn_drop_mate(SQ_52));
    EXPECT_TRUE(has_usi_move(pos, "P*5b"));

    // 7. Advancing a pawn on the board to mate (突き歩詰め) IS legal!
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4P4/4G4/9/9/9/9/4K4 b - 1", st));
    EXPECT_TRUE(has_usi_move(pos, "5c5b"));
    EXPECT_TRUE(has_usi_move(pos, "5c5b+"));

    // 8. White uchifuzume (symmetric orientation): Black King at 5i trapped, White drops P*5h
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/4g4/3L1L3/3LKL3 w p 1", st));
    EXPECT_TRUE(pos.is_pawn_drop_mate(SQ_58));
    EXPECT_FALSE(has_usi_move(pos, "P*5h"));
}

TEST(MoveGenTest, DoubleCheckOnlyAllowsKingMoves) {
    // Black King at 5i in double check from White Rook at 5e and White Bishop at 2f.
    // Black has Rook at 1e (could capture 5e if single check) and Gold in hand (could interpose).
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r3R/7b1/9/9/4K4 b G 1", st));
    EXPECT_TRUE(pos.checkers().more_than_one());

    MoveList list;
    generate_legal(pos, list);
    for (Move m : list) {
        EXPECT_FALSE(m.is_drop()) << "Drop illegal in double check: " << m.to_usi();
        EXPECT_EQ(type_of(m.moved_piece()), KING) << "Non-king move illegal in double check: " << m.to_usi();
    }
    // 4h is attacked by Bishop at 2f, 5h is attacked by Rook at 5e -> only 6i, 4i, 6h are legal!
    EXPECT_EQ(list.size(), 3U);
    EXPECT_TRUE(has_usi_move(pos, "5i6i"));
    EXPECT_TRUE(has_usi_move(pos, "5i4i"));
    EXPECT_TRUE(has_usi_move(pos, "5i6h"));
}

TEST(MoveGenTest, KingCannotStepBackwardsAlongSlidingCheckRay) {
    // Black King at 5h checked by White Rook at 5b.
    // 5i is directly behind Black King along the 5-file ray -> ILLEGAL!
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/4r4/9/9/9/9/9/4K4/9 b - 1", st));
    EXPECT_FALSE(has_usi_move(pos, "5h5i"));
    EXPECT_FALSE(has_usi_move(pos, "5h5g"));
    EXPECT_TRUE(has_usi_move(pos, "5h4h"));
    EXPECT_TRUE(has_usi_move(pos, "5h6h"));
}

TEST(MoveGenTest, PinnedPieceRestrictedToPinRay) {
    // Black King at 5i, Black Rook at 5e pinned by White Rook at 5b.
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/4r4/9/9/4R4/9/9/9/4K4 b - 1", st));
    EXPECT_TRUE(pos.pinned(BLACK).test(SQ_55));

    // Along the pin file (5-file): legal (including capturing the pinner 5e5b / 5e5b+)
    EXPECT_TRUE(has_usi_move(pos, "5e5d"));
    EXPECT_TRUE(has_usi_move(pos, "5e5b"));
    EXPECT_TRUE(has_usi_move(pos, "5e5b+"));
    // Off the pin file (rank moves): illegal!
    EXPECT_FALSE(has_usi_move(pos, "5e4e"));
    EXPECT_FALSE(has_usi_move(pos, "5e6e"));
}

TEST(MoveGenTest, MandatoryPromotionAndDeadRankDrops) {
    // Black Pawn on 5b, Black Lance on 6b, Black Knight on 7c; Black has P, L, N in hand
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("8k/3LP4/2N6/9/9/9/9/9/4K4 b PLN 1", st));

    // Pawn 5b->5a MUST promote
    EXPECT_TRUE(has_usi_move(pos, "5b5a+"));
    EXPECT_FALSE(has_usi_move(pos, "5b5a"));

    // Lance 6b->6a MUST promote
    EXPECT_TRUE(has_usi_move(pos, "6b6a+"));
    EXPECT_FALSE(has_usi_move(pos, "6b6a"));

    // Knight 7c->6a / 8a MUST promote
    EXPECT_TRUE(has_usi_move(pos, "7c6a+"));
    EXPECT_FALSE(has_usi_move(pos, "7c6a"));
    EXPECT_TRUE(has_usi_move(pos, "7c8a+"));
    EXPECT_FALSE(has_usi_move(pos, "7c8a"));

    // Dead-rank drops
    EXPECT_FALSE(has_usi_move(pos, "P*2a"));
    EXPECT_TRUE(has_usi_move(pos, "P*2b"));
    EXPECT_FALSE(has_usi_move(pos, "L*2a"));
    EXPECT_TRUE(has_usi_move(pos, "L*2b"));
    EXPECT_FALSE(has_usi_move(pos, "N*2a"));
    EXPECT_FALSE(has_usi_move(pos, "N*2b"));
    EXPECT_TRUE(has_usi_move(pos, "N*2c"));

    // Knight on 7d moving to 6b / 8b (rank 2 for Black) MUST ALSO promote!
    ASSERT_TRUE(pos.set_sfen("8k/9/9/2N6/9/9/9/9/4K4 b - 1", st));
    EXPECT_TRUE(has_usi_move(pos, "7d6b+"));
    EXPECT_FALSE(has_usi_move(pos, "7d6b"));
    EXPECT_TRUE(has_usi_move(pos, "7d8b+"));
    EXPECT_FALSE(has_usi_move(pos, "7d8b"));
}

TEST(MoveGenTest, FastIsLegalAndGenerateQuietsExactParity) {
    const char* sfens[] = {
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1",
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        "4k4/9/4P4/9/4r4/9/4R4/9/4K4 b P 1",         // Pinned rook + pawn in hand
        "4k4/9/9/9/9/9/4r4/9/4K4 b G 1",              // Single check
        "4k4/9/9/9/1b2r4/9/9/9/4K4 b G 1",            // Double check
        "3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b P 1",        // Uchifuzume
    };

    MoveList prev_legal;
    for (const char* sfen : sfens) {
        Position pos;
        StateInfo st;
        ASSERT_TRUE(pos.set_sfen(sfen, st)) << sfen;

        MoveList legal;
        generate_legal(pos, legal);

        // 1) Every legal move must pass fast O(1) is_legal_move
        for (Move m : legal) {
            EXPECT_TRUE(is_legal_move(pos, m)) << "Legal move rejected on " << sfen << ": " << m.to_usi();
        }

        // 2) Stale moves from previous position not in legal must be rejected
        for (Move m : prev_legal) {
            EXPECT_EQ(is_legal_move(pos, m), legal.contains(m))
                << "Stale move mismatch on " << sfen << ": " << m.to_usi();
        }

        // 3) When not in check, generate_captures + generate_quiets must be an exact disjoint partition of generate_legal
        if (!pos.in_check()) {
            MoveList caps, quiets;
            generate_captures(pos, caps);
            generate_quiets(pos, quiets);

            EXPECT_EQ(caps.size() + quiets.size(), legal.size()) << "Partition size mismatch on " << sfen;
            for (Move m : caps) {
                EXPECT_TRUE(legal.contains(m)) << "Illegal capture on " << sfen << ": " << m.to_usi();
                EXPECT_FALSE(quiets.contains(m)) << "Duplicate move in captures & quiets: " << m.to_usi();
            }
            for (Move m : quiets) {
                EXPECT_TRUE(legal.contains(m)) << "Illegal quiet on " << sfen << ": " << m.to_usi();
            }
        }

        prev_legal = legal;
    }
}
