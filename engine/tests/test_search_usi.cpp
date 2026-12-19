#include <gtest/gtest.h>

#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/evaluator.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/eval/nnue.hpp"
#include "shogi/eval/pst.hpp"
#include "shogi/search/alphabeta_searcher.hpp"
#include "shogi/search/opening_book.hpp"
#include "shogi/search/searcher.hpp"
#include "shogi/search/tt.hpp"
#include "shogi/usi/usi_engine.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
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

    TTEntry e;
    EXPECT_FALSE(tt.probe(k, e));
    tt.store(k, m, 250, 5, BOUND_EXACT);

    ASSERT_TRUE(tt.probe(k, e));
    EXPECT_EQ(e.move(), m);
    EXPECT_EQ(e.score, 250);
    EXPECT_EQ(e.depth, 5);
    EXPECT_EQ(e.bound(), BOUND_EXACT);

    tt.clear();
    EXPECT_FALSE(tt.probe(k, e));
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
    // Verify SHOGINN6 (384x2 SCReLU), SHOGINN5 (256x2 CReLU), SHOGINN4, and legacy SHOGINN3
    for (uint32_t ver : {6U, 5U, 4U, 3U}) {
        NnueNetwork net(ver);
        std::mt19937 rng(777 + ver);
        std::uniform_int_distribution<int> ft_dist(-35, 35);
        std::uniform_int_distribution<int> l1_dist(-127, 127);
        std::uniform_int_distribution<int> l1b_dist(-2000, 2000);
        std::uniform_int_distribution<int> l2_dist(-120, 120);

        for (auto& x : net.ft_weights) x = static_cast<int16_t>(ft_dist(rng));
        for (int i = 0; i < net.h1; ++i) net.ft_bias[i] = static_cast<int16_t>(ft_dist(rng));
        for (auto& hd : net.heads) {
            for (auto& row : hd.l1_weights) {
                for (int i = 0; i < 2 * net.h1; ++i) row[i] = static_cast<int8_t>(l1_dist(rng));
            }
            for (auto& x : hd.l1_bias) x = l1b_dist(rng);
            if (ver >= 4U) {
                for (auto& row : hd.l2_weights_hidden) {
                    for (auto& x : row) x = static_cast<int8_t>(l1_dist(rng));
                }
                for (auto& x : hd.l2_bias_hidden) x = l1b_dist(rng);
            }
            for (auto& x : hd.l2_weights) x = static_cast<int16_t>(l2_dist(rng));
            hd.l2_bias = 150;
        }
        net.loaded = true;

        const std::string tmp_path = "/tmp/shogi_ai_test_weights_v" + std::to_string(ver) + ".nnue";
        ASSERT_TRUE(net.save(tmp_path));

        NnueEvaluator inc_eval;
        NnueEvaluator full_eval;
        ASSERT_TRUE(inc_eval.load_weights(tmp_path));
        ASSERT_TRUE(full_eval.load_weights(tmp_path));

        // Position 1: Complex midgame with hands, captures, promotions, drops, and both Kings
        // Position 2: King movement position (tests both own-king refresh AND enemy-king O(1) update)
        const std::vector<std::string> sfens = {
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "4k4/9/9/9/9/9/5K3/9/9 b G 1",
        };

        for (const auto& sfen : sfens) {
            Position pos;
            StateInfo st;
            ASSERT_TRUE(pos.set_sfen(sfen, st));

            inc_eval.on_set_position(pos);
            EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));
            // Exact bit-for-bit parity between AVX2/AVX-VNNI SIMD and scalar reference
            EXPECT_EQ(inc_eval.evaluate(pos), inc_eval.forward_scalar_debug(pos));

            MoveList moves;
            generate_legal(pos, moves);
            StateInfo st1;
            for (Move m : moves) {
                pos.do_move(m, st1);
                inc_eval.on_do_move(pos, m);
                EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos))
                    << "NNUE v" << ver << " incremental mismatch after " << m.to_usi();
                EXPECT_EQ(inc_eval.evaluate(pos), inc_eval.forward_scalar_debug(pos))
                    << "NNUE v" << ver << " SIMD vs scalar mismatch after " << m.to_usi();
                inc_eval.on_undo_move(pos, m);
                pos.undo_move(m);
            }
            EXPECT_EQ(inc_eval.evaluate(pos), full_eval.evaluate(pos));
        }

        std::remove(tmp_path.c_str());
    }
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

TEST(TTTest, FourWayClusterPreservesFourCollidingKeys) {
    TranspositionTable tt(1);
    const size_t num_clusters = tt.entry_count() / TTCluster::WAYS;
    const Key base = 0x0000000000001234ULL;

    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        const Key k = base + static_cast<Key>(i * num_clusters);
        tt.store(k, Move::make_drop(GOLD, static_cast<Square>(SQ_51 + i), BLACK),
                 static_cast<Score>(100 + i * 10), static_cast<int>(4 + i), BOUND_EXACT);
    }

    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        const Key k = base + static_cast<Key>(i * num_clusters);
        TTEntry e;
        ASSERT_TRUE(tt.probe(k, e)) << "Evicted colliding key " << i;
        EXPECT_EQ(e.score, static_cast<Score>(100 + i * 10));
        EXPECT_EQ(e.depth, static_cast<int>(4 + i));
    }
}

TEST(SeeTest, ShogiCapturesTradesAndXrays) {
    Position pos;
    StateInfo st;

    // 1. Bishop takes pawn defended by Silver -> clearly losing (-1535)
    ASSERT_TRUE(pos.set_sfen("4k4/9/5s3/5p3/9/9/9/1B7/4K4 b - 1", st));
    Move b_takes_p = pos.parse_usi_move("8h4d");
    ASSERT_FALSE(b_takes_p.is_none());
    EXPECT_FALSE(pos.see_ge(b_takes_p, 0));
    EXPECT_TRUE(pos.see_ge(b_takes_p, -2000));

    // 2. Rook takes undefended Rook -> clearly winning (+2050)
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r4/9/4R4/9/4K4 b - 1", st));
    Move r_takes_r = pos.parse_usi_move("5g5e");
    EXPECT_TRUE(pos.see_ge(r_takes_r, 0));
    EXPECT_TRUE(pos.see_ge(r_takes_r, 2000));

    // 3. Equal Rook trade (White Rook on 5e defended by White Rook on 5c) -> 0 >= 0, but NOT >= 1
    ASSERT_TRUE(pos.set_sfen("4k4/9/4r4/9/4r4/9/4R4/9/4K4 b - 1", st));
    EXPECT_TRUE(pos.see_ge(pos.parse_usi_move("5g5e"), 0));
    EXPECT_FALSE(pos.see_ge(pos.parse_usi_move("5g5e"), 1));

    // 4. X-ray battery: Black Gold on 5f + x-ray Black Rook on 5g vs White Silver on 5e defended by White Gold on 5d.
    //    G takes S (+1125), G takes G (-1230), x-ray R takes G (+1230) -> net +1125!
    //    (Without the x-ray Rook behind 5f, net would be -105 < 0!)
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/4g4/4s4/4G4/4R4/9/4K4 b - 1", st));
    Move g_takes_s = pos.parse_usi_move("5f5e");
    EXPECT_TRUE(pos.see_ge(g_takes_s, 0));
    EXPECT_TRUE(pos.see_ge(g_takes_s, 1000));

    // Confirm without the x-ray Rook on 5g it is indeed losing (-105 < 0)
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/4g4/4s4/4G4/9/9/4K4 b - 1", st));
    EXPECT_FALSE(pos.see_ge(pos.parse_usi_move("5f5e"), 0));
}

TEST(Mate1PlyTest, DropBoardMatesAndZeroFalsePositives) {
    Position pos;
    StateInfo st;

    // 1. Gold drop mate (頭金)
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b G 1", st));
    Move m1 = find_mate_in_1(pos);
    EXPECT_EQ(m1.to_usi(), "G*5b");

    // 2. Uchifuzume (only Pawn in hand) -> MUST return Move::none()!
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4G4/9/9/9/9/9/4K4 b P 1", st));
    EXPECT_TRUE(find_mate_in_1(pos).is_none());

    // 3. Board move mate: Black Gold at 4c or 5c moves to 5b defended by the other Gold
    ASSERT_TRUE(pos.set_sfen("3lkl3/3l1l3/4GG3/9/9/9/9/9/4K4 b - 1", st));
    Move m3 = find_mate_in_1(pos);
    EXPECT_TRUE(m3.to_usi() == "4c5b" || m3.to_usi() == "5c5b");

    // 4. Not mate when White Silver at 4a can capture 5b
    ASSERT_TRUE(pos.set_sfen("3lks3/3l1l3/4G4/9/9/9/9/9/4K4 b G 1", st));
    EXPECT_TRUE(find_mate_in_1(pos).is_none());

    // 5. Zero-false-positive sweep across complex tactical positions & children
    const std::vector<std::string> sfens = {
        "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
        "7sk/6G2/p7P/9/9/9/9/9/4K4 b RG 1",
        "4k4/4r4/4P4/2b3B2/9/9/4p4/4R4/4K4 b RBGSLNP2p 1",
    };
    for (const auto& s : sfens) {
        ASSERT_TRUE(pos.set_sfen(s, st));
        MoveList legal;
        generate_legal(pos, legal);
        StateInfo child_st;
        for (Move mv : legal) {
            pos.do_move(mv, child_st);
            if (!pos.in_check()) {
                Move mate = find_mate_in_1(pos);
                if (!mate.is_none()) {
                    ASSERT_TRUE(is_legal_move(pos, mate)) << "Illegal mate1ply " << mate.to_usi();
                    StateInfo mst;
                    pos.do_move(mate, mst);
                    MoveList replies;
                    generate_legal(pos, replies);
                    EXPECT_TRUE(replies.empty()) << "False positive mate1ply " << mate.to_usi();
                    EXPECT_TRUE(pos.in_check()) << "Non-check mate1ply " << mate.to_usi();
                    pos.undo_move(mate);
                }
            }
            pos.undo_move(mv);
        }
    }
}

TEST(SearcherTest, LazySmpMultiThreadSearchScalesAndStaysConsistent) {
    auto s1 = create_searcher("alphabeta");
    auto s8 = create_searcher("alphabeta");
    auto eval = create_evaluator("pst");

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_sfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1", st));

    SearchLimits limits;
    limits.movetime_ms = 250;
    std::atomic<bool> stop{false};

    SearchConfig cfg1;
    cfg1.threads = 1;
    SearchResult r1 = s1->search(pos, *eval, limits, cfg1, stop, nullptr);

    SearchConfig cfg8;
    cfg8.threads = 8;
    SearchResult r8 = s8->search(pos, *eval, limits, cfg8, stop, nullptr);

    EXPECT_TRUE(is_legal_move(pos, r1.best_move));
    EXPECT_TRUE(is_legal_move(pos, r8.best_move));
    EXPECT_TRUE(pos.is_consistent());
    // 8 threads should search significantly more total nodes than 1 thread in the same time
    EXPECT_GT(r8.nodes, r1.nodes * 2);
}

TEST(SearcherTest, ScoreRootCandidatesFiltersBlundersAndKeepsTopMargin) {
    AlphaBetaSearcher searcher;
    auto eval = create_evaluator("pst");
    SearchConfig cfg;
    cfg.hash_mb = 16;

    // 1) Startpos: should return multiple natural opening moves within 75cp, sorted descending
    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));
    const auto start_cands = searcher.score_root_candidates(pos, *eval, 2, 75, cfg);
    ASSERT_GT(start_cands.size(), 3U);
    for (size_t i = 0; i < start_cands.size(); ++i) {
        EXPECT_TRUE(is_legal_move(pos, start_cands[i].move));
        if (i > 0) {
            EXPECT_GE(start_cands[i - 1].score, start_cands[i].score);
        }
        EXPECT_GE(start_cands[i].score, start_cands[0].score - 75);
    }

    // 2) Free rook capture: non-capturing moves must be pruned outside 75cp margin
    ASSERT_TRUE(pos.set_sfen("4k4/9/9/9/4r4/9/4R4/9/4K4 b - 1", st));
    const auto cap_cands = searcher.score_root_candidates(pos, *eval, 2, 75, cfg);
    ASSERT_FALSE(cap_cands.empty());
    EXPECT_EQ(cap_cands[0].move.to_usi(), "5g5e");
    EXPECT_EQ(cap_cands.size(), 1U);
}

TEST(UsiTest, OpeningBookLoadProbeAndUsiBookFileOption) {
    const std::string book_path = "/tmp/shogi_test_book.txt";
    {
        std::ofstream ofs(book_path);
        ofs << "# SHOGIBOOK1\n"
            << "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b -\n"
            << "2g2f 500 20 15\n"
            << "7g7f 300 12 10\n"
            << "9i9a 9999 99 99\n"; // Illegal move must be ignored cleanly
    }

    OpeningBook book;
    ASSERT_TRUE(book.load(book_path));
    EXPECT_EQ(book.position_count(), 1U);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));
    const BookProbeResult br = book.probe(pos, true, 42);
    EXPECT_EQ(br.move.to_usi(), "2g2f");
    EXPECT_EQ(br.score_cp, 15);

    // USI integration: setting BookFile returns instant book bestmove (nodes 0)
    UsiEngine engine;
    std::istringstream in(
        "usi\n"
        "setoption name BookFile value " + book_path + "\n"
        "isready\n"
        "position startpos\n"
        "go depth 4\n"
        "quit\n");
    std::ostringstream out;
    engine.loop(in, out);
    const std::string output = out.str();
    EXPECT_NE(output.find("option name BookFile type string"), std::string::npos);
    EXPECT_NE(output.find("nodes 0"), std::string::npos);
    EXPECT_NE(output.find("bestmove 2g2f"), std::string::npos);

    std::remove(book_path.c_str());
}

TEST(SearcherTest, TimeControlRespectsByoyomiLowFischerAndZeroClock) {
    AlphaBetaSearcher searcher;
    auto eval = create_evaluator("pst");
    ASSERT_NE(eval, nullptr);

    Position pos;
    StateInfo st;
    ASSERT_TRUE(pos.set_startpos(st));

    SearchConfig cfg;
    cfg.threads = 4;
    cfg.hash_mb = 32;
    cfg.network_delay_ms = 120;
    cfg.byoyomi_margin_ms = 200;
    searcher.prepare(cfg);

    std::atomic<bool> stop{false};

    // 1) 1-second byoyomi with 4 threads must finish well below 1000ms (with >=150ms safety buffer)
    {
        SearchLimits lim;
        lim.has_clock = true;
        lim.time_ms[BLACK] = 0;
        lim.time_ms[WHITE] = 0;
        lim.byoyomi_ms = 1000;
        const auto t0 = std::chrono::steady_clock::now();
        const SearchResult res = searcher.search(pos, *eval, lim, cfg, stop, nullptr);
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        EXPECT_FALSE(res.best_move.is_none());
        EXPECT_TRUE(is_legal_move(pos, res.best_move));
        EXPECT_LT(dt_ms, 850);
    }

    // 2) Low-clock Fischer (300ms remaining, 5000ms increment): MUST finish strictly below 300ms!
    {
        SearchLimits lim;
        lim.has_clock = true;
        lim.time_ms[BLACK] = 300;
        lim.time_ms[WHITE] = 10000;
        lim.inc_ms[BLACK] = 5000;
        lim.inc_ms[WHITE] = 5000;
        const auto t0 = std::chrono::steady_clock::now();
        const SearchResult res = searcher.search(pos, *eval, lim, cfg, stop, nullptr);
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        EXPECT_FALSE(res.best_move.is_none());
        EXPECT_TRUE(is_legal_move(pos, res.best_move));
        EXPECT_LT(dt_ms, 220);
    }

    // 3) Zero clock sudden death (btime 0 byoyomi 0): MUST NOT fall back to 1000ms!
    {
        SearchLimits lim;
        lim.has_clock = true;
        lim.time_ms[BLACK] = 0;
        lim.time_ms[WHITE] = 10000;
        lim.byoyomi_ms = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const SearchResult res = searcher.search(pos, *eval, lim, cfg, stop, nullptr);
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        EXPECT_FALSE(res.best_move.is_none());
        EXPECT_TRUE(is_legal_move(pos, res.best_move));
        EXPECT_LT(dt_ms, 100);
    }
}

TEST(UsiTest, PonderHitAndUsiHashPreallocationDoNotHang) {
    UsiEngine engine;
    std::istringstream in(
        "usi\n"
        "setoption name USI_Hash value 128\n"
        "setoption name Threads value 2\n"
        "setoption name NetworkDelay value 100\n"
        "setoption name ByoyomiMargin value 150\n"
        "isready\n"
        "usinewgame\n"
        "position startpos moves 7g7f 3c3d\n"
        "go ponder btime 0 wtime 0 byoyomi 450\n"
        "ponderhit\n"
    );
    std::ostringstream out;
    const auto t0 = std::chrono::steady_clock::now();
    engine.loop(in, out);
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    const std::string output = out.str();
    EXPECT_NE(output.find("option name USI_Hash type spin"), std::string::npos);
    EXPECT_NE(output.find("option name USI_Ponder type check default false"), std::string::npos);
    EXPECT_NE(output.find("option name NetworkDelay type spin"), std::string::npos);
    EXPECT_NE(output.find("option name ByoyomiMargin type spin"), std::string::npos);
    EXPECT_NE(output.find("readyok"), std::string::npos);
    EXPECT_NE(output.find("bestmove "), std::string::npos);
    EXPECT_LT(dt_ms, 1000);
}


