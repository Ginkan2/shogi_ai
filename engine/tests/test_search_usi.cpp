#include <gtest/gtest.h>

#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/evaluator.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/eval/nnue.hpp"
#include "shogi/eval/pst.hpp"
#include "shogi/search/searcher.hpp"
#include "shogi/search/tt.hpp"
#include "shogi/usi/usi_engine.hpp"

#include <atomic>
#include <cstdio>
#include <random>
#include <set>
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

TEST(EvaluatorTest, PstStartposIsZeroAndRewardsKingShelter) {
    auto eval = create_evaluator("pst");
    ASSERT_NE(eval, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));
    EXPECT_EQ(eval->evaluate(pos), 0);

    // Same material, but Black's King is sheltered by two Golds on rank 8/9 vs exposed White King in center
    ASSERT_TRUE(pos.set_sfen("9/9/9/4k4/9/9/9/1GG6/1K7 b - 1", st));
    const Score sheltered = eval->evaluate(pos);
    ASSERT_TRUE(pos.set_sfen("9/9/9/4k4/9/9/9/6gg1/1K7 b - 1", st));
    (void)sheltered;
    ASSERT_TRUE(pos.set_sfen("1g7/1g7/9/4k4/9/9/9/1G7/1KG6 b - 1", st));
    EXPECT_GT(eval->evaluate(pos), 20);

    // Verify O(1) incremental accumulator matches full recomputation on captures/promotions/drops
    ASSERT_TRUE(pos.set_sfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1", st));
    PstEvaluator inc_eval;
    PstEvaluator full_eval;
    inc_eval.on_set_position(pos);
    EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));

    MoveList moves;
    generate_legal(pos, moves);
    StateInfo st1;
    for (Move m : moves) {
        pos.do_move(m, st1);
        inc_eval.on_do_move(pos, m);
        EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos)) << "Mismatch after " << m.to_usi();
        inc_eval.on_undo_move(pos, m);
        pos.undo_move(m);
    }
    EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));
}

TEST(TTTest, StoreProbeAndClear) {
    TranspositionTable tt(1);
    const Key k = 0x123456789ABCDEF0ULL;
    const Move m = Move::make_drop(GOLD, SQ_52, BLACK);

    EXPECT_EQ(tt.probe(k), nullptr);
    tt.store(k, m, 250, 5, BOUND_EXACT);

    const TTEntry* e = tt.probe(k);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->move(), m);
    EXPECT_EQ(e->score, 250);
    EXPECT_EQ(e->depth, 5);
    EXPECT_EQ(e->bound(), BOUND_EXACT);

    tt.clear();
    EXPECT_EQ(tt.probe(k), nullptr);
}

TEST(MoveGenTest, GenerateCapturesMatchesFilteredLegalMoves) {
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1", st));
    ASSERT_FALSE(pos.in_check());

    MoveList legal, caps;
    generate_legal(pos, legal);
    generate_captures(pos, caps);

    std::set<uint32_t> expected;
    for (Move m : legal) {
        if (!m.is_drop() && (m.is_capture() || m.is_promote())) {
            expected.insert(m.raw());
        }
    }
    std::set<uint32_t> actual;
    for (Move m : caps) {
        actual.insert(m.raw());
    }
    EXPECT_EQ(actual, expected);
}

TEST(SearcherTest, QuiescencePreventsHorizonBishopBlunder) {
    auto searcher = create_searcher("alphabeta");
    auto eval = create_evaluator("material");

    // Black Bishop at 8h can capture White Pawn at 4d, which is defended by White Silver at 4c!
    // Without Quiescence at depth 1, Black would happily take the pawn (+100);
    // WITH Quiescence, Black sees 4c4d losing the Bishop (-750) and refuses 8h4d!
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("4k4/9/5s3/5p3/9/9/9/1B7/4K4 b - 1", st));

    SearchLimits limits;
    limits.depth = 1;
    SearchConfig cfg;
    cfg.use_quiescence = true;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, cfg, stop, nullptr);
    EXPECT_NE(res.best_move.to_usi(), "8h4d");
    EXPECT_NE(res.best_move.to_usi(), "8h4d+");
}

TEST(SearcherTest, AlphaBetaFindsMateIn3) {
    auto searcher = create_searcher("alphabeta");
    auto eval = create_evaluator("pst");

    // 3-ply mate (3手詰み):
    // White King 1a, White Silver 2a, White Pawn 9c (prevents stalemate via R*3a),
    // Black Gold 3b, Black Pawn 1c, Black hand: R, G.
    // Solution: 1. G*1b (or R*1b) -> 2. 2a1b (forced) -> 3. R*2a (or G*2a) checkmate!
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("7sk/6G2/p7P/9/9/9/9/9/4K4 b RG 1", st));

    SearchLimits limits;
    limits.depth = 5;
    SearchConfig cfg;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, cfg, stop, nullptr);
    EXPECT_TRUE(is_mate_score(res.score));
    EXPECT_EQ(mate_distance_plies(res.score), 3);
    ASSERT_TRUE(is_legal_move(pos, res.best_move));

    // Mathematically verify res.best_move is a genuine forced mate in 3:
    // After res.best_move, White must have >=1 legal reply, and for EVERY legal reply
    // Black must have an immediate mating move leaving White with 0 legal moves.
    StateInfo st1;
    pos.do_move(res.best_move, st1);
    MoveList white_replies;
    generate_legal(pos, white_replies);
    ASSERT_FALSE(white_replies.empty());

    for (Move wr : white_replies) {
        StateInfo st2;
        pos.do_move(wr, st2);
        MoveList black_moves;
        generate_legal(pos, black_moves);
        bool found_mate = false;
        for (Move bm : black_moves) {
            StateInfo st3;
            pos.do_move(bm, st3);
            MoveList after;
            generate_legal(pos, after);
            pos.undo_move(bm);
            if (after.empty()) {
                found_mate = true;
                break;
            }
        }
        pos.undo_move(wr);
        EXPECT_TRUE(found_mate) << "No mate after " << res.best_move.to_usi() << " " << wr.to_usi();
    }
    pos.undo_move(res.best_move);
}

TEST(SearcherTest, TranspositionTableReducesNodesAtFixedDepth) {
    auto s_tt = create_searcher("alphabeta");
    auto s_nott = create_searcher("alphabeta");
    auto eval = create_evaluator("pst");

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    SearchLimits limits;
    limits.depth = 4;
    std::atomic<bool> stop{false};

    SearchConfig cfg_tt;
    cfg_tt.use_tt = true;
    cfg_tt.use_quiescence = false;
    cfg_tt.use_null_move = false;
    cfg_tt.use_lmr = false;

    SearchConfig cfg_nott = cfg_tt;
    cfg_nott.use_tt = false;

    SearchResult r_tt = s_tt->search(pos, *eval, limits, cfg_tt, stop, nullptr);
    SearchResult r_nott = s_nott->search(pos, *eval, limits, cfg_nott, stop, nullptr);

    EXPECT_LT(r_tt.nodes, r_nott.nodes);
}

TEST(NnueTest, SaveLoadAndIncrementalAccumulatorMatchesFullRefresh) {
    // Build a deterministic non-zero random NNUE network and save/load it
    NnueNetwork net;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> w_dist(-200, 200);
    std::uniform_real_distribution<float> f_dist(-0.3f, 0.3f);

    for (auto& x : net.ft_weights) x = static_cast<int16_t>(w_dist(rng));
    for (auto& x : net.ft_bias) x = static_cast<int16_t>(w_dist(rng));
    for (auto& row : net.l1_weights) {
        for (auto& x : row) x = f_dist(rng);
    }
    for (auto& x : net.l1_bias) x = f_dist(rng);
    for (auto& x : net.l2_weights) x = f_dist(rng);
    net.l2_bias = 0.05f;
    net.loaded = true;

    const std::string tmp_path = "/tmp/shogi_ai_test_weights.nnue";
    ASSERT_TRUE(net.save(tmp_path));

    NnueEvaluator inc_eval;
    NnueEvaluator full_eval;
    ASSERT_TRUE(inc_eval.load_weights(tmp_path));
    ASSERT_TRUE(full_eval.load_weights(tmp_path));

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1", st));

    inc_eval.on_set_position(pos);
    EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));

    // Verify O(1) incremental AVX2 accumulator matches full recomputation on every legal move
    MoveList moves;
    generate_legal(pos, moves);
    StateInfo st1;
    for (Move m : moves) {
        pos.do_move(m, st1);
        inc_eval.on_do_move(pos, m);
        EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos)) << "NNUE incremental mismatch after " << m.to_usi();
        inc_eval.on_undo_move(pos, m);
        pos.undo_move(m);
    }
    EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));
    std::remove(tmp_path.c_str());
}

TEST(SearcherTest, MctsFindsLegalMoveAndMateIn1) {
    auto searcher = create_searcher("mcts");
    auto eval = create_evaluator("pst");
    ASSERT_NE(searcher, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b G 1", st));

    SearchLimits limits;
    limits.nodes = 500;
    SearchConfig cfg;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, cfg, stop, nullptr);
    EXPECT_EQ(res.best_move.to_usi(), "G*5b");
    EXPECT_GT(res.score, 500);
}

TEST(SearcherTest, MctsRespectsMovetimeAndRunsFast) {
    auto searcher = create_searcher("mcts");
    auto eval = create_evaluator("pst");
    ASSERT_NE(searcher, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    SearchLimits limits;
    limits.movetime_ms = 200;
    SearchConfig cfg;
    std::atomic<bool> stop{false};

    SearchResult res = searcher->search(pos, *eval, limits, cfg, stop, nullptr);
    EXPECT_FALSE(res.best_move.is_none());
    EXPECT_TRUE(is_legal_move(pos, res.best_move));
    // Must stay strictly within movetime budget (with small scheduler tolerance)
    EXPECT_LE(res.time_ms, 230);
    // Should easily exceed 20,000 simulations in 200ms (>100k sims/sec)
    EXPECT_GT(res.nodes, 20000ULL);
}

