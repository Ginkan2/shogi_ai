#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/core/zobrist.hpp"
#include "shogi/search/mate_solver.hpp"
#include "shogi/usi/usi_engine.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <sstream>
#include <string>
#include <vector>

namespace shogi {
namespace {

struct MateTestEnv {
    MateTestEnv() {
        bb::init();
        zobrist::init();
    }
};

static MateTestEnv g_mate_env;

// Exhaustive recursive oracle verifying that `first_move` is a 100% forced checkmate
// within `max_plies` plies (zero false positives possible).
bool verify_forced_mate_rec(Position& pos, int plies_left, bool attacker_turn);

bool verify_forced_mate_move(Position& pos, Move m, int plies_left) {
    if (!is_legal_move(pos, m)) return false;
    StateInfo st;
    pos.do_move(m, st);
    const bool ok = pos.in_check() && verify_forced_mate_rec(pos, plies_left - 1, false);
    pos.undo_move(m);
    return ok;
}

bool verify_forced_mate_rec(Position& pos, int plies_left, bool attacker_turn) {
    if (!attacker_turn) {
        MoveList evasions;
        generate_legal(pos, evasions);
        if (evasions.empty()) return true; // Checkmate!
        if (plies_left <= 0) return false;
        StateInfo st;
        for (Move ev : evasions) {
            pos.do_move(ev, st);
            const bool mated = verify_forced_mate_rec(pos, plies_left - 1, true);
            pos.undo_move(ev);
            if (!mated) return false;
        }
        return true;
    } else {
        if (plies_left <= 0) return false;
        MoveList checks;
        generate_checks(pos, checks);
        StateInfo st;
        for (Move m : checks) {
            pos.do_move(m, st);
            const bool mated = verify_forced_mate_rec(pos, plies_left - 1, false);
            pos.undo_move(m);
            if (mated) return true;
        }
        return false;
    }
}

TEST(GenerateChecksTest, ExactMatchWithFilteredLegalMoves) {
    const std::vector<std::string> sfens = {
        // 1. Startpos
        std::string(STARTPOS_SFEN),
        // 2. Complex midgame with hands and promotions
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        // 3. Discovered check by non-king piece (Black Silver blocking Black Rook)
        "4k4/9/9/4S4/9/9/4R4/9/4K4 b - 1",
        // 4. Discovered check by King moving off Black Rook's ray
        "4k4/9/9/9/4K4/9/4R4/9/9 b - 1",
        // 5. In-check counter-check (single check where block/capture gives check or discovered check)
        "4k4/9/9/9/1r2K4/9/4R4/9/9 b G 1",
        // 6. Double check with King discovered counter-check
        "4k4/9/2b6/9/1r2K4/9/4R4/9/9 b - 1",
        // 7. Promotion checks and non-promotion checks
        "4k4/9/3S1P3/9/3N5/9/9/9/4K4 b RBGSLNP 1",
        // 8. Uchifuzume position (pawn drop check at 5b is illegal uchifuzume and must be excluded)
        "3gkg3/9/4G4/9/9/9/9/9/4K4 b P 1",
        // 9. White to move with pins and discovered bishop check (White Lance on 6d blocks 7c Bishop)
        "4k4/9/2b6/3l5/4K4/9/9/9/9 w rbgslnp 1",
        // 10. Max-moves 593 position
        "R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1",
    };

    for (const std::string& sfen : sfens) {
        Position pos;
        StateInfo root_st;
        ASSERT_TRUE(pos.set_sfen(sfen, root_st)) << "Invalid SFEN: " << sfen;

        MoveList all_legal;
        generate_legal(pos, all_legal);
        std::vector<uint32_t> expected;
        StateInfo st;
        for (Move m : all_legal) {
            pos.do_move(m, st);
            if (pos.in_check()) {
                expected.push_back(m.raw());
            }
            pos.undo_move(m);
        }

        MoveList checks;
        generate_checks(pos, checks);
        std::vector<uint32_t> actual;
        actual.reserve(checks.size());
        for (Move m : checks) {
            actual.push_back(m.raw());
        }

        std::sort(expected.begin(), expected.end());
        std::sort(actual.begin(), actual.end());

        // Verify zero duplicates
        EXPECT_EQ(std::unique(actual.begin(), actual.end()), actual.end()) << "Duplicate check move in SFEN: " << sfen;
        EXPECT_EQ(actual, expected) << "Check mismatch in SFEN: " << sfen;
    }
}

TEST(Mate3PlyTest, FindsExact3PlyMatesAndZeroFalsePositives) {
    Position pos;
    StateInfo st;

    // 1. Verified 3-ply mate (NOT 1-ply mate)
    ASSERT_TRUE(pos.set_sfen("7sk/6G2/p7P/9/9/9/9/9/4K4 b RG 1", st));
    EXPECT_TRUE(find_mate_in_1(pos).is_none());
    const Move m3 = find_mate_in_3(pos, true);
    ASSERT_FALSE(m3.is_none());
    EXPECT_TRUE(verify_forced_mate_move(pos, m3, 3)) << "Move " << m3.to_usi() << " is not a forced mate in 3";

    // 2. Non-contact 3-ply mate ending in promotion to Dragon:
    //    5lk2/9/5PPPP/9/9/9/9/9/4K4 b R 1 -> 1. R*3b 2. 3a2a 3. 3b2b+
    ASSERT_TRUE(pos.set_sfen("5lk2/9/5PPPP/9/9/9/9/9/4K4 b R 1", st));
    EXPECT_TRUE(find_mate_in_1(pos).is_none());
    const Move m3_rook = find_mate_in_3(pos, true);
    ASSERT_FALSE(m3_rook.is_none());
    EXPECT_TRUE(verify_forced_mate_move(pos, m3_rook, 3)) << "Move " << m3_rook.to_usi() << " is not a forced mate in 3";

    // 3. Non-mate positions: must return Move::none() (zero false positives)
    ASSERT_TRUE(pos.set_startpos(st));
    EXPECT_TRUE(find_mate_in_3(pos, true).is_none());

    // Uchifuzume trap (only pawn in hand -> illegal)
    ASSERT_TRUE(pos.set_sfen("3gkg3/9/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_TRUE(find_mate_in_3(pos, true).is_none());

    // Escape squares exist (Silver drop on 5b leaves 4b/6b open)
    ASSERT_TRUE(pos.set_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b S 1", st));
    EXPECT_TRUE(find_mate_in_3(pos, true).is_none());
}

TEST(DfpnTest, Solves3Ply5Ply7PlyTsumeAndRejectsNonMates) {
    DfpnSolver solver(16);
    std::atomic<bool> stop{false};
    Position pos;
    StateInfo st;

    // 1. 3-ply mate
    {
        ASSERT_TRUE(pos.set_sfen("7sk/6G2/p7P/9/9/9/9/9/4K4 b RG 1", st));
        const Key orig_key = pos.key();
        const MateResult res = solver.solve(pos, 50000, 2000, stop, 15);
        EXPECT_EQ(pos.key(), orig_key);
        ASSERT_EQ(res.status, MateStatus::PROVEN);
        ASSERT_FALSE(res.pv.empty());
        EXPECT_TRUE(verify_forced_mate_move(pos, res.pv[0], 3));
    }

    // 2. 5-ply sacrifice liquidation mate (2 unblocked White defenders on 2b: 3a Gold + 9b Rook)
    {
        ASSERT_TRUE(pos.set_sfen("6g1k/r7l/6GPP/9/9/9/9/7R1/4K4 b G 1", st));
        EXPECT_TRUE(find_mate_in_3(pos, true).is_none());
        const Key orig_key = pos.key();
        const MateResult res = solver.solve(pos, 50000, 2000, stop, 15);
        EXPECT_EQ(pos.key(), orig_key);
        ASSERT_EQ(res.status, MateStatus::PROVEN);
        ASSERT_GE(res.pv.size(), 5u);
        EXPECT_TRUE(verify_forced_mate_move(pos, res.pv[0], 5));
    }

    // 3. 7-ply sacrifice liquidation mate (3 unblocked White defenders on 2b: 2a Gold + 3a Silver + 9b Rook)
    {
        ASSERT_TRUE(pos.set_sfen("6sgk/r7l/6GPP/6N2/9/9/9/7R1/4K4 b G 1", st));
        EXPECT_TRUE(find_mate_in_3(pos, true).is_none());
        const Key orig_key = pos.key();
        const MateResult res = solver.solve(pos, 100000, 3000, stop, 15);
        EXPECT_EQ(pos.key(), orig_key);
        ASSERT_EQ(res.status, MateStatus::PROVEN);
        ASSERT_GE(res.pv.size(), 7u);
        EXPECT_TRUE(verify_forced_mate_move(pos, res.pv[0], 7));
    }

    // 4. Disproven: no checks at all (startpos) -> immediate DISPROVEN in 1 node
    {
        ASSERT_TRUE(pos.set_startpos(st));
        const MateResult res = solver.solve(pos, 10000, 1000, stop, 15);
        EXPECT_EQ(res.status, MateStatus::DISPROVEN);
        EXPECT_LE(res.nodes, 5u);
    }

    // 5. Disproven: uchifuzume trap (pawn drop mate is illegal)
    {
        ASSERT_TRUE(pos.set_sfen("3gkg3/9/4G4/9/9/9/9/9/4K4 b P 1", st));
        const MateResult res = solver.solve(pos, 10000, 1000, stop, 15);
        EXPECT_EQ(res.status, MateStatus::DISPROVEN);
    }

    // 6. Disproven: perpetual check loop trap (Rook checking King back and forth with no mate)
    {
        ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/9/4R4/4K4 b - 1", st));
        const Key orig_key = pos.key();
        const MateResult res = solver.solve(pos, 50000, 1000, stop, 15);
        EXPECT_EQ(pos.key(), orig_key);
        EXPECT_NE(res.status, MateStatus::PROVEN);
    }
}

TEST(UsiTest, GoMateProtocolOutputsCheckmateAndNomate) {
    // 1. Proven 5-ply mate
    {
        UsiEngine engine;
        std::istringstream input(
            "usi\n"
            "isready\n"
            "position sfen 6g1k/8l/6GPP/5b3/9/9/9/7R1/4K4 b G 1\n"
            "go mate 2000\n"
        );
        std::ostringstream output;
        engine.loop(input, output);
        const std::string out = output.str();
        EXPECT_NE(out.find("option name UseMateSolver"), std::string::npos);
        EXPECT_NE(out.find("checkmate "), std::string::npos);
        EXPECT_EQ(out.find("checkmate nomate"), std::string::npos);
        EXPECT_EQ(out.find("checkmate timeout"), std::string::npos);
    }

    // 2. Proven nomate (startpos)
    {
        UsiEngine engine;
        std::istringstream input(
            "isready\n"
            "position startpos\n"
            "go mate 1000\n"
        );
        std::ostringstream output;
        engine.loop(input, output);
        const std::string out = output.str();
        EXPECT_NE(out.find("checkmate nomate"), std::string::npos);
    }
}

} // namespace
} // namespace shogi
