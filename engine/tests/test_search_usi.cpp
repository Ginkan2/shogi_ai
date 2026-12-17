#include <gtest/gtest.h>

#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/evaluator.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/search/searcher.hpp"
#include "shogi/usi/usi_engine.hpp"

#include <atomic>
#include <sstream>
#include <string>

using namespace shogi;

TEST(EvaluatorTest, MaterialStartposIsZeroAndSymmetric) {
    auto eval = create_evaluator("material");
    ASSERT_NE(eval, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));
    EXPECT_EQ(eval->evaluate(pos), 0);

    // Black up a Rook in hand -> strongly positive for Black, negative for White
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/9/9/4K4 b R 1", st));
    EXPECT_GT(eval->evaluate(pos), 900);

    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/9/9/9/9/4K4 w R 1", st));
    EXPECT_LT(eval->evaluate(pos), -900);
}

TEST(SearcherTest, RandomSearcherReturnsLegalMoveAndResignsWhenMated) {
    auto searcher = create_searcher("random");
    auto eval = create_evaluator("material");
    ASSERT_NE(searcher, nullptr);
    ASSERT_NE(eval, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    SearchLimits limits;
    SearchConfig config;
    config.rng_seed = 12345;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, config, stop, nullptr);
    EXPECT_FALSE(res.best_move.is_none());
    EXPECT_TRUE(is_legal_move(pos, res.best_move));

    // Checkmated position -> must return Move::none()
    ASSERT_TRUE(pos.set_sfen("3lkl3/3lGl3/4G4/9/9/9/9/9/4K4 w - 1", st));
    SearchResult mate_res = searcher->search(pos, *eval, limits, config, stop, nullptr);
    EXPECT_TRUE(mate_res.best_move.is_none());
}

TEST(SearcherTest, AlphaBetaFindsImmediateMateIn1) {
    auto searcher = create_searcher("alphabeta");
    auto eval = create_evaluator("material");
    ASSERT_NE(searcher, nullptr);

    // White King at 5a trapped by own pieces at 4a, 6a, 4b, 6b; Black Gold at 5c defends 5b.
    // Black has Gold in hand -> G*5b is immediate mate in 1!
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b G 1", st));

    SearchLimits limits;
    limits.depth = 3;
    SearchConfig config;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, config, stop, nullptr);
    EXPECT_EQ(res.best_move.to_usi(), "G*5b");
    EXPECT_TRUE(is_mate_score(res.score));
    EXPECT_EQ(mate_distance_plies(res.score), 1);
}

TEST(SearcherTest, AlphaBetaCapturesFreeRook) {
    auto searcher = create_searcher("alphabeta");
    auto eval = create_evaluator("material");

    // Undefended White Rook on 5e can be captured by Black Rook on 5g
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r4/9/4R4/9/4K4 b - 1", st));

    SearchLimits limits;
    limits.depth = 3;
    SearchConfig config;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, config, stop, nullptr);
    EXPECT_EQ(res.best_move.to_usi(), "5g5e");
    EXPECT_GT(res.score, 900);
}

TEST(UsiTest, ProtocolHandshakeOptionsAndGoDepth) {
    UsiEngine engine;
    std::istringstream input(
        "usi\n"
        "setoption name Searcher value alphabeta\n"
        "setoption name Evaluator value material\n"
        "isready\n"
        "usinewgame\n"
        "position startpos moves 7g7f 3c3d\n"
        "go depth 2\n"
    );
    std::ostringstream output;

    engine.loop(input, output);
    const std::string out = output.str();

    EXPECT_NE(out.find("id name shogi_ai"), std::string::npos);
    EXPECT_NE(out.find("usiok"), std::string::npos);
    EXPECT_NE(out.find("readyok"), std::string::npos);
    EXPECT_NE(out.find("info depth 1"), std::string::npos);
    EXPECT_NE(out.find("info depth 2"), std::string::npos);
    EXPECT_NE(out.find("bestmove "), std::string::npos);
    EXPECT_EQ(out.find("bestmove resign"), std::string::npos);
}
