#include "shogi/learn/trainer.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/evaluator.hpp"
#include "shogi/search/alphabeta_searcher.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace shogi {

namespace {

struct RawSample {
    std::string sfen;
    Color stm;
    Score score;
};

std::vector<std::string> load_start_openings(const std::string& path) {
    std::vector<std::string> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "Warning: cannot open start-openings file: " << path << '\n';
        return out;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        size_t pos = 0;
        while (pos < line.size() && line[pos] == ' ') ++pos;
        if (pos >= line.size() || line[pos] == '#') continue;
        std::string s = line.substr(pos);
        if (s.rfind("sfen ", 0) == 0) {
            s = s.substr(5);
        }
        if (!s.empty()) {
            out.push_back(std::move(s));
        }
    }
    return out;
}

Move sample_opening_candidate(const std::vector<RootMoveScore>& candidates,
                              float temp_cp,
                              std::mt19937_64& rng) {
    if (candidates.empty()) return Move::none();
    if (candidates.size() == 1) return candidates[0].move;

    if (temp_cp <= 1e-3f) {
        std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
        return candidates[dist(rng)].move;
    }

    const Score best_sc = candidates[0].score;
    std::vector<double> weights;
    weights.reserve(candidates.size());
    for (const auto& c : candidates) {
        const double diff = static_cast<double>(c.score - best_sc) / static_cast<double>(temp_cp);
        weights.push_back(std::exp(std::max(-20.0, diff)));
    }
    std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
    return candidates[dist(rng)].move;
}

} // namespace

SelfPlayStats run_selfplay(const SelfPlayConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();

    std::ofstream ofs(cfg.output_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Error: cannot open output file: " << cfg.output_path << '\n';
        return {};
    }

    const std::vector<std::string> start_openings = load_start_openings(cfg.start_openings_path);
    const bool use_shallow_opening = (cfg.opening_mode != "random");

    const int num_threads = std::max(1, std::min(cfg.threads, cfg.num_games));
    std::atomic<int> next_game{0};
    std::atomic<int> done_games{0};
    std::atomic<uint64_t> total_samples{0};
    std::atomic<uint64_t> early_samples{0};
    std::atomic<int> black_wins{0};
    std::atomic<int> white_wins{0};
    std::atomic<int> draws{0};
    std::mutex io_mutex;

    std::cout << "[SelfPlay] Starting " << cfg.num_games << " games | threads=" << num_threads
              << " | nodes=" << cfg.nodes << " | opening_mode=" << (use_shallow_opening ? "shallow" : "random")
              << " (margin=" << cfg.opening_margin_cp << "cp, depth=" << cfg.opening_depth
              << ", temp=" << cfg.opening_temp << ") | start_openings=" << start_openings.size()
              << " (prob=" << cfg.opening_book_prob << ") | record_early=" << (cfg.record_early_plies ? 1 : 0)
              << " | late_keep=" << cfg.late_sample_prob << '\n'
              << std::flush;

    auto worker = [&](int tid) {
        std::mt19937_64 rng(cfg.seed + static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL);
        auto eval = create_evaluator(cfg.evaluator_name);
        if (!eval) eval = create_evaluator("pst");
        if (!cfg.eval_file.empty()) {
            eval->load_weights(cfg.eval_file);
        }

        AlphaBetaSearcher searcher;
        SearchConfig scfg;
        scfg.hash_mb = 16;

        SearchLimits limits;
        limits.depth = cfg.depth;
        limits.nodes = cfg.nodes;
        if (limits.depth == 0 && limits.nodes == 0) {
            limits.nodes = 2000;
        }
        std::atomic<bool> stop_flag{false};

        std::vector<RawSample> game_samples;
        game_samples.reserve(256);
        std::uniform_real_distribution<float> prob01(0.0f, 1.0f);

        while (true) {
            const int gid = next_game.fetch_add(1, std::memory_order_relaxed);
            if (gid >= cfg.num_games) break;

            searcher.clear();
            game_samples.clear();

            Position pos;
            std::deque<StateInfo> history;
            history.emplace_back();

            bool started_from_book = false;
            if (!start_openings.empty() && prob01(rng) < cfg.opening_book_prob) {
                std::uniform_int_distribution<size_t> bdist(0, start_openings.size() - 1);
                if (pos.set_sfen(start_openings[bdist(rng)], history.back())) {
                    started_from_book = true;
                }
            }
            if (!started_from_book) {
                pos.set_startpos(history.back());
            }

            // Outcome from BLACK's perspective: +1 black win, -1 white win, 0 draw
            int black_outcome = 0;
            int adjudicate_streak = 0;
            int adjudicate_sign = 0;

            int game_explore_plies = 0;
            if (started_from_book) {
                // Already in a real opening: diversify 1-3 plies via shallow search so games branch cleanly
                std::uniform_int_distribution<int> b_rp(1, 3);
                game_explore_plies = b_rp(rng);
            } else if (cfg.random_plies > 0) {
                const int min_rp = std::max(0, cfg.random_plies - 2);
                const int max_rp = cfg.random_plies + 4;
                std::uniform_int_distribution<int> rp_dist(min_rp, max_rp);
                game_explore_plies = rp_dist(rng);
            }

            uint64_t game_early_cnt = 0;

            for (int ply = 0; ply < cfg.max_plies; ++ply) {
                MoveList legal;
                generate_legal(pos, legal);
                if (legal.empty()) {
                    black_outcome = (pos.side_to_move() == BLACK) ? -1 : 1;
                    break;
                }

                const RepetitionState rep = pos.is_repetition();
                if (rep != RepetitionState::NONE) {
                    if (rep == RepetitionState::DRAW) {
                        black_outcome = 0;
                    } else if (rep == RepetitionState::WIN) {
                        black_outcome = (pos.side_to_move() == BLACK) ? 1 : -1;
                    } else {
                        black_outcome = (pos.side_to_move() == BLACK) ? -1 : 1;
                    }
                    break;
                }

                const bool in_explore = (ply < game_explore_plies);
                Move chosen = Move::none();

                if (in_explore && !use_shallow_opening) {
                    // Legacy uniform random opening mode
                    std::uniform_int_distribution<size_t> dist(0, legal.size() - 1);
                    chosen = legal[dist(rng)];
                } else {
                    const SearchResult res = searcher.search(pos, *eval, limits, scfg, stop_flag, nullptr);
                    chosen = res.best_move;
                    if (chosen.is_none()) {
                        black_outcome = (pos.side_to_move() == BLACK) ? -1 : 1;
                        break;
                    }

                    // Record quiet, non-check, non-mate positions (including opening plies when enabled)
                    const bool allow_record = (!in_explore || cfg.record_early_plies);
                    if (allow_record && !pos.in_check() && !chosen.is_capture() && !chosen.is_promote()
                        && !is_mate_score(res.score)) {
                        const int game_ply = pos.game_ply();
                        float keep_prob = 1.0f;
                        if (game_ply <= 1) {
                            keep_prob = 0.01f;  // Avoid duplicating startpos thousands of times
                        } else if (game_ply == 2) {
                            keep_prob = 0.10f;  // Moderate ply-2 sampling to avoid ~20-position bloat
                        } else if (game_ply > cfg.early_ply_max) {
                            keep_prob = cfg.late_sample_prob;
                        }
                        if (keep_prob >= 1.0f || prob01(rng) < keep_prob) {
                            const Score clamped = std::clamp<Score>(res.score, -2500, 2500);
                            game_samples.push_back(RawSample{pos.to_sfen(), pos.side_to_move(), clamped});
                            if (game_ply <= 10) {
                                ++game_early_cnt;
                            }
                        }
                    }

                    // In natural opening exploration plies, diversify among top-margin shallow-search candidates
                    if (in_explore && use_shallow_opening && !is_mate_score(res.score)
                        && std::abs(res.score) < 1200) {
                        const auto cands = searcher.score_root_candidates(
                            pos, *eval, std::max(1, cfg.opening_depth),
                            static_cast<Score>(std::max(10, cfg.opening_margin_cp)),
                            scfg, res.best_move);
                        const Move sampled = sample_opening_candidate(cands, cfg.opening_temp, rng);
                        if (!sampled.is_none()) {
                            chosen = sampled;
                        }
                    }

                    // Resign adjudication when decisive advantage persists
                    if (!in_explore && std::abs(res.score) >= 2400) {
                        const int cur_sign = (pos.side_to_move() == BLACK)
                                                 ? (res.score > 0 ? 1 : -1)
                                                 : (res.score > 0 ? -1 : 1);
                        if (cur_sign == adjudicate_sign) {
                            ++adjudicate_streak;
                        } else {
                            adjudicate_sign = cur_sign;
                            adjudicate_streak = 1;
                        }
                        if (adjudicate_streak >= 4) {
                            black_outcome = adjudicate_sign;
                            break;
                        }
                    } else {
                        adjudicate_streak = 0;
                    }
                }

                history.emplace_back();
                pos.do_move(chosen, history.back());
            }

            if (black_outcome > 0) black_wins.fetch_add(1, std::memory_order_relaxed);
            else if (black_outcome < 0) white_wins.fetch_add(1, std::memory_order_relaxed);
            else draws.fetch_add(1, std::memory_order_relaxed);

            // Format buffer outside lock
            std::string chunk;
            chunk.reserve(game_samples.size() * 88);
            for (const auto& s : game_samples) {
                const float stm_result = (black_outcome == 0)
                                             ? 0.5f
                                             : ((s.stm == BLACK) == (black_outcome > 0) ? 1.0f : 0.0f);
                chunk += s.sfen;
                chunk.push_back('\t');
                chunk += std::to_string(s.score);
                chunk.push_back('\t');
                chunk += (stm_result == 1.0f ? "1.0" : (stm_result == 0.0f ? "0.0" : "0.5"));
                chunk.push_back('\n');
            }

            {
                std::lock_guard<std::mutex> lk(io_mutex);
                ofs.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            }
            total_samples.fetch_add(game_samples.size(), std::memory_order_relaxed);
            early_samples.fetch_add(game_early_cnt, std::memory_order_relaxed);
            const int finished = done_games.fetch_add(1, std::memory_order_relaxed) + 1;

            if (finished % std::max(1, cfg.num_games / 10) == 0 || finished == cfg.num_games) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const uint64_t tot = total_samples.load();
                const uint64_t early = early_samples.load();
                const double early_pct = (tot > 0) ? (100.0 * static_cast<double>(early) / static_cast<double>(tot)) : 0.0;
                std::lock_guard<std::mutex> lk(io_mutex);
                std::cout << "[SelfPlay] " << finished << "/" << cfg.num_games
                          << " games | samples=" << tot
                          << " (ply<=10: " << std::fixed << std::setprecision(1) << early_pct << "%)"
                          << " | B=" << black_wins.load() << " W=" << white_wins.load() << " D=" << draws.load()
                          << " | " << std::fixed << std::setprecision(1) << sec << "s\n"
                          << std::flush;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        pool.emplace_back(worker, t);
    }
    for (auto& th : pool) th.join();

    ofs.flush();

    SelfPlayStats stats;
    stats.games_completed = done_games.load();
    stats.samples_written = total_samples.load();
    stats.black_wins = black_wins.load();
    stats.white_wins = white_wins.load();
    stats.draws = draws.load();
    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

RescoreStats run_rescore(const RescoreConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    RescoreStats stats;

    std::ifstream ifs(cfg.input_path);
    if (!ifs) {
        std::cerr << "Error: cannot open input file: " << cfg.input_path << '\n';
        return stats;
    }

    struct InputLine {
        std::string sfen;
        std::string result_str;
    };
    std::vector<InputLine> rows;
    rows.reserve(1200000);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        std::string res_s = line.substr(t2 + 1);
        while (!res_s.empty() && (res_s.back() == '\r' || res_s.back() == '\n' || res_s.back() == ' ')) {
            res_s.pop_back();
        }
        rows.push_back(InputLine{line.substr(0, t1), std::move(res_s)});
    }
    stats.samples_read = rows.size();
    if (rows.empty()) {
        return stats;
    }

    std::ofstream ofs(cfg.output_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Error: cannot open output file: " << cfg.output_path << '\n';
        return stats;
    }

    const int num_threads = std::max(1, std::min<int>(cfg.threads, 32));
    constexpr size_t CHUNK_SIZE = 256;
    std::atomic<size_t> next_idx{0};
    std::atomic<uint64_t> done_cnt{0};
    std::atomic<uint64_t> written_cnt{0};
    std::atomic<uint64_t> dropped_cnt{0};
    std::mutex io_mutex;

    std::cout << "[Rescore] Loaded " << rows.size() << " positions | threads=" << num_threads
              << " | nodes=" << cfg.nodes << " | drop_tactical=" << (cfg.drop_tactical ? 1 : 0)
              << " | eval=" << cfg.eval_file << '\n'
              << std::flush;

    auto worker = [&]() {
        auto eval = create_evaluator(cfg.evaluator_name);
        if (!eval) eval = create_evaluator("pst");
        if (!cfg.eval_file.empty()) {
            eval->load_weights(cfg.eval_file);
        }

        AlphaBetaSearcher searcher;
        SearchConfig scfg;
        scfg.hash_mb = 16;
        scfg.mate_solver_nodes = 2000;

        SearchLimits limits;
        limits.nodes = std::max<uint64_t>(1000, cfg.nodes);
        std::atomic<bool> stop_flag{false};

        Position pos;
        StateInfo st;
        std::string out_buf;
        out_buf.reserve(CHUNK_SIZE * 96);

        while (true) {
            const size_t start = next_idx.fetch_add(CHUNK_SIZE, std::memory_order_relaxed);
            if (start >= rows.size()) break;
            const size_t end = std::min(rows.size(), start + CHUNK_SIZE);

            searcher.clear();
            out_buf.clear();
            uint64_t local_written = 0;
            uint64_t local_dropped = 0;

            for (size_t i = start; i < end; ++i) {
                if (!pos.set_sfen(rows[i].sfen, st) || pos.in_check()) {
                    ++local_dropped;
                    continue;
                }
                const SearchResult res = searcher.search(pos, *eval, limits, scfg, stop_flag, nullptr);
                if (res.best_move.is_none() || is_mate_score(res.score)) {
                    ++local_dropped;
                    continue;
                }
                if (cfg.drop_tactical && (res.best_move.is_capture() || res.best_move.is_promote())) {
                    ++local_dropped;
                    continue;
                }
                const Score clamped = std::clamp<Score>(res.score, -2500, 2500);
                out_buf += rows[i].sfen;
                out_buf.push_back('\t');
                out_buf += std::to_string(clamped);
                out_buf.push_back('\t');
                out_buf += rows[i].result_str;
                out_buf.push_back('\n');
                ++local_written;
            }

            {
                std::lock_guard<std::mutex> lk(io_mutex);
                if (!out_buf.empty()) {
                    ofs.write(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
                }
            }

            const uint64_t prev_done = done_cnt.fetch_add(end - start, std::memory_order_relaxed);
            const uint64_t cur_done = prev_done + (end - start);
            written_cnt.fetch_add(local_written, std::memory_order_relaxed);
            dropped_cnt.fetch_add(local_dropped, std::memory_order_relaxed);

            const uint64_t step = std::max<uint64_t>(1, rows.size() / 20);
            if ((prev_done / step) != (cur_done / step) || cur_done == rows.size()) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const double pct = 100.0 * static_cast<double>(cur_done) / static_cast<double>(rows.size());
                std::lock_guard<std::mutex> lk(io_mutex);
                std::cout << "[Rescore] " << cur_done << "/" << rows.size()
                          << " (" << std::fixed << std::setprecision(1) << pct << "%)"
                          << " | kept=" << written_cnt.load() << " dropped=" << dropped_cnt.load()
                          << " | " << sec << "s\n"
                          << std::flush;
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        pool.emplace_back(worker);
    }
    for (auto& th : pool) th.join();

    ofs.flush();
    stats.samples_written = written_cnt.load();
    stats.samples_dropped = dropped_cnt.load();
    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

} // namespace shogi
