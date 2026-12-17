#include "shogi/search/alphabeta_searcher.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/eval/material.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace shogi {

namespace {

inline Score score_to_tt(Score score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score + ply;
    if (score <= -SCORE_MATE_IN_MAX_PLY) return score - ply;
    return score;
}

inline Score score_from_tt(Score score, int ply) {
    if (score >= SCORE_MATE_IN_MAX_PLY) return score - ply;
    if (score <= -SCORE_MATE_IN_MAX_PLY) return score + ply;
    return score;
}

inline size_t history_from_index(Move m) {
    if (m.is_drop()) {
        return static_cast<size_t>(SQ_NB) + static_cast<size_t>(m.drop_piece_type() - 1);
    }
    return static_cast<size_t>(m.from());
}

void pick_best(MoveList& moves, std::array<int, MAX_MOVES>& scores, size_t idx) {
    size_t best_i = idx;
    int best_s = scores[idx];
    for (size_t i = idx + 1; i < moves.size(); ++i) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != idx) {
        std::swap(moves[idx], moves[best_i]);
        std::swap(scores[idx], scores[best_i]);
    }
}

} // namespace

AlphaBetaSearcher::AlphaBetaSearcher() : tt_(64) {
    // Initialize logarithmic LMR reduction table
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d >= 3 && m >= 3) {
                lmr_table_[d][m] = std::max(1, static_cast<int>(0.65 + std::log(d) * std::log(m) / 2.35));
            } else {
                lmr_table_[d][m] = 0;
            }
        }
    }
    clear();
}

void AlphaBetaSearcher::clear() {
    tt_.clear();
    for (auto& k : killers_) k = {Move::none(), Move::none()};
    for (auto& c : history_) {
        for (auto& f : c) f.fill(0);
    }
}

int AlphaBetaSearcher::score_move(const Position& pos, Color us, Move m, Move tt_move, int ply) const {
    if (!tt_move.is_none() && m == tt_move) {
        return 2000000;
    }
    if (m.is_capture()) {
        const Score victim = MaterialEvaluator::piece_value(type_of(m.captured_piece()));
        const Score attacker = MaterialEvaluator::piece_value(type_of(m.moved_piece()));
        const int mvv_lva = victim * 10 - attacker + (m.is_promote() ? 5000 : 0);
        if (!config_.use_see || m.is_promote() || pos.see_ge(m, 0)) {
            return 1000000 + mvv_lva;
        }
        // Order losing captures below quiet moves
        return -100000 + mvv_lva;
    }
    if (m.is_promote()) {
        return 900000;
    }
    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 800000;
        if (m == killers_[ply][1]) return 790000;
    }
    return history_[us][history_from_index(m)][m.to()];
}

void AlphaBetaSearcher::update_quiet_heuristics(Color us, Move m, int depth, int ply) {
    if (m.is_capture() || m.is_promote()) return;

    if (ply < MAX_PLY && killers_[ply][0] != m) {
        killers_[ply][1] = killers_[ply][0];
        killers_[ply][0] = m;
    }

    const size_t fi = history_from_index(m);
    const Square to = m.to();
    int32_t& h = history_[us][fi][to];
    const int32_t bonus = std::min(depth * depth * 16, 4096);
    h += bonus - (h * bonus) / 32768;
}

int64_t AlphaBetaSearcher::elapsed_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_time_).count();
}

int64_t AlphaBetaSearcher::compute_time_budget_ms(const SearchLimits& limits, Color us) const {
    if (limits.infinite) return 0;
    if (limits.movetime_ms > 0) return limits.movetime_ms;

    const int64_t rem = limits.time_ms[us];
    const int64_t inc = limits.inc_ms[us];
    const int64_t byo = limits.byoyomi_ms;

    if (rem > 0 || inc > 0 || byo > 0) {
        int64_t budget = 0;
        if (rem > 0) {
            budget = rem / 28 + inc;
            if (byo > 0) {
                budget = std::max(budget, byo - 50);
            }
            budget = std::min(budget, std::max<int64_t>(10, rem + byo - 50));
        } else {
            budget = std::max<int64_t>(10, (byo > 0 ? byo : inc) - 50);
        }
        return std::max<int64_t>(10, budget);
    }

    if (limits.depth == 0 && limits.nodes == 0) {
        return 1000;
    }
    return 0;
}

bool AlphaBetaSearcher::should_stop() {
    if (aborted_) return true;
    if (stop_flag_ && stop_flag_->load(std::memory_order_relaxed)) {
        aborted_ = true;
        return true;
    }
    if (node_limit_ > 0 && nodes_ >= node_limit_) {
        aborted_ = true;
        return true;
    }
    if (hard_time_limit_ms_ > 0 && (nodes_ & 2047ULL) == 0) {
        if (elapsed_ms() >= hard_time_limit_ms_) {
            aborted_ = true;
            return true;
        }
    }
    return false;
}

Score AlphaBetaSearcher::qsearch(Position& pos, IEvaluator& eval, int ply, Score alpha, Score beta) {
    if (ply > seldepth_) {
        seldepth_ = ply;
    }

    if (ply > 0) {
        const RepetitionState rep = pos.is_repetition();
        if (rep != RepetitionState::NONE) {
            if (rep == RepetitionState::DRAW) return SCORE_DRAW;
            if (rep == RepetitionState::WIN)  return SCORE_MATE - ply;
            return -SCORE_MATE + ply;
        }
    }

    if (ply >= MAX_PLY - 1) {
        ++nodes_;
        return eval.evaluate(pos);
    }

    if (should_stop()) {
        return 0;
    }

    ++nodes_;

    const bool in_check = pos.in_check();
    Score best_score = -SCORE_INFINITE;
    Score stand_pat = -SCORE_INFINITE;

    if (!in_check) {
        stand_pat = eval.evaluate(pos);
        best_score = stand_pat;
        if (stand_pat >= beta) {
            return stand_pat;
        }
        if (stand_pat > alpha) {
            alpha = stand_pat;
        }
    }

    MoveList moves;
    if (in_check) {
        generate_legal(pos, moves);
        if (moves.empty()) {
            return -SCORE_MATE + ply;
        }
    } else {
        generate_captures(pos, moves);
        if (moves.empty()) {
            return stand_pat;
        }
    }

    std::array<int, MAX_MOVES> scores;
    const Color us = pos.side_to_move();
    for (size_t i = 0; i < moves.size(); ++i) {
        scores[i] = score_move(pos, us, moves[i], Move::none(), ply);
    }

    StateInfo st;
    for (size_t i = 0; i < moves.size(); ++i) {
        pick_best(moves, scores, i);
        const Move m = moves[i];

        // Delta + SEE pruning for hopeless/losing non-promoting captures when not in check
        if (!in_check && m.is_capture() && !m.is_promote()) {
            const Score delta = MaterialEvaluator::piece_value(type_of(m.captured_piece())) + 250;
            if (stand_pat + delta < alpha) {
                continue;
            }
            if (config_.use_see && scores[i] < 0) {
                continue;
            }
        }

        pos.do_move(m, st);
        eval.on_do_move(pos, m);

        const Score score = -qsearch(pos, eval, ply + 1, -beta, -alpha);

        eval.on_undo_move(pos, m);
        pos.undo_move(m);

        if (aborted_) return 0;

        if (score > best_score) {
            best_score = score;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    break;
                }
            }
        }
    }

    return best_score;
}

Score AlphaBetaSearcher::negamax(Position& pos, IEvaluator& eval, int depth, int ply,
                                 Score alpha, Score beta, bool allow_null, Move root_pv_hint) {
    pv_len_[ply] = 0;

    if (ply > seldepth_) {
        seldepth_ = ply;
    }

    const bool is_root = (ply == 0);
    const bool is_pv = (beta - alpha > 1);

    // 1. Repetition check at non-root nodes
    if (!is_root) {
        const RepetitionState rep = pos.is_repetition();
        if (rep != RepetitionState::NONE) {
            if (rep == RepetitionState::DRAW) return SCORE_DRAW;
            if (rep == RepetitionState::WIN)  return SCORE_MATE - ply;
            return -SCORE_MATE + ply;
        }
    }

    if (ply >= MAX_PLY - 1) {
        ++nodes_;
        return eval.evaluate(pos);
    }

    if (should_stop()) {
        return 0;
    }

    // Check extension (limited by MAX_PLY guard)
    const bool in_check = pos.in_check();
    if (in_check && depth <= 0 && ply < MAX_PLY - 2) {
        depth = 1;
    }

    // 2. Leaf node -> Quiescence Search or static evaluation
    if (depth <= 0) {
        if (config_.use_quiescence) {
            return qsearch(pos, eval, ply, alpha, beta);
        }
        ++nodes_;
        return eval.evaluate(pos);
    }

    // Mate distance pruning
    if (!is_root) {
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta = std::min(beta, SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // 3. Transposition Table probe
    const Key pos_key = pos.key();
    Move tt_move = root_pv_hint;
    if (config_.use_tt) {
        if (const TTEntry* tte = tt_.probe(pos_key)) {
            if (tt_move.is_none()) {
                tt_move = tte->move();
            }
            if (!is_pv && tte->depth >= depth) {
                const Score tt_score = score_from_tt(tte->score, ply);
                const TTBound bound = tte->bound();
                if (bound == BOUND_EXACT) {
                    return tt_score;
                }
                if (bound == BOUND_LOWER && tt_score >= beta) {
                    return tt_score;
                }
                if (bound == BOUND_UPPER && tt_score <= alpha) {
                    return tt_score;
                }
            }
        }
    }

    ++nodes_;

    // 4. Fast 1-ply mate check (when not in check at shallow depths)
    if (config_.use_mate1ply && !is_root && !in_check && depth <= 3) {
        const Move mate_move = find_mate_in_1(pos);
        if (!mate_move.is_none()) {
            const Score mate_score = SCORE_MATE - ply - 1;
            pv_table_[ply][0] = mate_move;
            pv_len_[ply] = 1;
            if (config_.use_tt) {
                tt_.store(pos_key, mate_move, score_to_tt(mate_score, ply), depth, BOUND_EXACT);
            }
            return mate_score;
        }
    }

    // Compute static evaluation once for pruning decisions on non-PV, non-check nodes
    Score static_eval = -SCORE_INFINITE;
    const bool can_prune = (!is_pv && !in_check && !is_root);
    if (can_prune) {
        static_eval = eval.evaluate(pos);

        // 4a. Reverse Futility Pruning (Static Null Move Pruning)
        if (config_.use_futility && depth <= 5 && beta < SCORE_MATE_IN_MAX_PLY) {
            const Score rfp_margin = 120 * depth;
            if (static_eval - rfp_margin >= beta) {
                return static_eval - rfp_margin;
            }
        }

        // 4b. Razoring (shallow fail-low verification via qsearch)
        if (config_.use_futility && config_.use_quiescence && depth <= 2
            && alpha > -SCORE_MATE_IN_MAX_PLY && static_eval + 260 * depth <= alpha) {
            const Score q = qsearch(pos, eval, ply, alpha, beta);
            if (aborted_) return 0;
            if (q <= alpha) {
                return q;
            }
        }

        // 4c. Null Move Pruning
        if (config_.use_null_move && allow_null && depth >= 3
            && beta < SCORE_MATE_IN_MAX_PLY && static_eval >= beta) {
            const int R = 2 + depth / 6;
            StateInfo null_st;
            pos.do_null_move(null_st);
            const Score null_score = -negamax(pos, eval, depth - 1 - R, ply + 1,
                                              -beta, -beta + 1, false);
            pos.undo_null_move();

            if (aborted_) return 0;
            if (null_score >= beta && !is_mate_score(null_score)) {
                return beta;
            }
        }
    }

    // 5. Generate & order legal moves
    MoveList moves;
    generate_legal(pos, moves);

    if (moves.empty()) {
        return -SCORE_MATE + ply;
    }

    const Color us = pos.side_to_move();
    std::array<int, MAX_MOVES> scores;
    for (size_t i = 0; i < moves.size(); ++i) {
        scores[i] = score_move(pos, us, moves[i], tt_move, ply);
    }

    const Score orig_alpha = alpha;
    Score best_score = -SCORE_INFINITE;
    Move best_move = Move::none();
    StateInfo st;
    int quiet_searched = 0;

    for (size_t i = 0; i < moves.size(); ++i) {
        pick_best(moves, scores, i);
        const Move m = moves[i];
        const bool is_quiet = !m.is_capture() && !m.is_promote();

        // Pre-move SEE pruning for clearly losing captures at shallow depths
        if (can_prune && config_.use_see && i > 0 && depth <= 4
            && m.is_capture() && !m.is_promote() && best_score > -SCORE_MATE_IN_MAX_PLY) {
            if (!pos.see_ge(m, -120 * depth)) {
                continue;
            }
        }

        pos.do_move(m, st);
        const bool gives_check = pos.in_check();

        // Move-level Futility Pruning & Late Move Pruning (quiet, non-checking moves only)
        if (can_prune && config_.use_futility && i > 0 && is_quiet && !gives_check
            && depth <= 3 && best_score > -SCORE_MATE_IN_MAX_PLY) {
            const int lmp_limit = 6 + depth * depth * 3;
            if (quiet_searched >= lmp_limit || static_eval + 140 * depth <= alpha) {
                pos.undo_move(m);
                continue;
            }
        }

        if (is_quiet) {
            ++quiet_searched;
        }

        eval.on_do_move(pos, m);

        Score score = 0;

        if (i == 0 || !config_.use_pvs) {
            score = -negamax(pos, eval, depth - 1, ply + 1, -beta, -alpha, true);
        } else {
            // Late Move Reductions (LMR) for quiet, non-checking moves
            int reduction = 0;
            if (config_.use_lmr && depth >= 3 && i >= 3
                && !in_check && !gives_check
                && !m.is_capture() && !m.is_promote()) {
                reduction = lmr_table_[std::min(depth, 63)][std::min<int>(static_cast<int>(i), 63)];
                if (is_pv) {
                    reduction = std::max(0, reduction - 1);
                }
                if (ply < MAX_PLY && (m == killers_[ply][0] || m == killers_[ply][1])) {
                    reduction = std::max(0, reduction - 1);
                }
                reduction = std::min(reduction, depth - 2);
            }

            // Reduced zero-window search
            score = -negamax(pos, eval, depth - 1 - reduction, ply + 1, -alpha - 1, -alpha, true);

            // Re-search at full depth with zero window if LMR failed high
            if (!aborted_ && reduction > 0 && score > alpha) {
                score = -negamax(pos, eval, depth - 1, ply + 1, -alpha - 1, -alpha, true);
            }

            // Re-search with full window on PV node fail-high
            if (!aborted_ && is_pv && score > alpha && score < beta) {
                score = -negamax(pos, eval, depth - 1, ply + 1, -beta, -alpha, true);
            }
        }

        eval.on_undo_move(pos, m);
        pos.undo_move(m);

        if (aborted_) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;

                // Update triangular PV
                pv_table_[ply][0] = m;
                const int child_len = pv_len_[ply + 1];
                for (int j = 0; j < child_len && j + 1 < MAX_PLY; ++j) {
                    pv_table_[ply][j + 1] = pv_table_[ply + 1][j];
                }
                pv_len_[ply] = std::min(child_len + 1, MAX_PLY - 1);

                if (alpha >= beta) {
                    update_quiet_heuristics(us, m, depth, ply);
                    break; // Beta cutoff
                }
            }
        }
    }

    // 6. Store result in Transposition Table
    if (config_.use_tt && !aborted_) {
        TTBound bound = BOUND_EXACT;
        if (best_score <= orig_alpha) {
            bound = BOUND_UPPER;
        } else if (best_score >= beta) {
            bound = BOUND_LOWER;
        }
        tt_.store(pos_key, best_move, score_to_tt(best_score, ply), depth, bound);
    }

    return best_score;
}

SearchResult AlphaBetaSearcher::search(Position& pos,
                                       IEvaluator& eval,
                                       const SearchLimits& limits,
                                       const SearchConfig& config,
                                       const std::atomic<bool>& stop_flag,
                                       const InfoCallback& on_info) {
    config_ = config;
    if (config_.hash_mb != configured_hash_mb_) {
        tt_.resize(static_cast<size_t>(config_.hash_mb));
        configured_hash_mb_ = config_.hash_mb;
    }
    if (config_.use_tt) {
        tt_.new_search();
    }

    // Decay history table & reset killers for the new search
    for (auto& k : killers_) k = {Move::none(), Move::none()};
    for (auto& c : history_) {
        for (auto& f : c) {
            for (int32_t& v : f) v >>= 1;
        }
    }

    start_time_ = Clock::now();
    hard_time_limit_ms_ = compute_time_budget_ms(limits, pos.side_to_move());
    node_limit_ = limits.nodes;
    nodes_ = 0;
    seldepth_ = 0;
    stop_flag_ = &stop_flag;
    aborted_ = false;

    SearchResult result;

    MoveList root_moves;
    generate_legal(pos, root_moves);
    if (root_moves.empty()) {
        result.best_move = Move::none();
        result.score = -SCORE_MATE;
        result.time_ms = elapsed_ms();
        return result;
    }

    result.best_move = root_moves[0];
    result.pv = {root_moves[0]};

    // Instant root 1-ply mate shortcut (unless infinite analysis)
    if (config_.use_mate1ply && !limits.infinite && !pos.in_check()) {
        const Move mate1 = find_mate_in_1(pos);
        if (!mate1.is_none()) {
            result.best_move = mate1;
            result.score = SCORE_MATE - 1;
            result.depth = 1;
            result.nodes = 1;
            result.pv = {mate1};
            result.time_ms = elapsed_ms();
            if (on_info) {
                SearchInfo info;
                info.depth = 1;
                info.seldepth = 1;
                info.score = result.score;
                info.nodes = 1;
                info.time_ms = result.time_ms;
                info.nps = 1000;
                info.hashfull = config_.use_tt ? tt_.hashfull() : 0;
                info.pv = result.pv;
                on_info(info);
            }
            return result;
        }
    }

    eval.on_set_position(pos);

    const int target_depth = (limits.depth > 0)
                                 ? std::min(limits.depth, MAX_PLY - 1)
                                 : std::min(config_.max_depth, MAX_PLY - 1);

    Move prev_best = Move::none();
    Score prev_score = 0;

    for (int d = 1; d <= target_depth; ++d) {
        seldepth_ = 0;
        Score score = 0;

        // Aspiration windows from depth >= 4
        if (d >= 4 && !is_mate_score(prev_score)) {
            Score delta = 45;
            Score alpha = std::max(-SCORE_INFINITE, prev_score - delta);
            Score beta = std::min(SCORE_INFINITE, prev_score + delta);

            while (true) {
                score = negamax(pos, eval, d, 0, alpha, beta, true, prev_best);
                if (aborted_) break;

                if (score <= alpha) {
                    alpha = std::max(-SCORE_INFINITE, alpha - delta);
                    delta *= 2;
                } else if (score >= beta) {
                    beta = std::min(SCORE_INFINITE, beta + delta);
                    delta *= 2;
                } else {
                    break;
                }
                if (delta > 2000) {
                    alpha = -SCORE_INFINITE;
                    beta = SCORE_INFINITE;
                }
            }
        } else {
            score = negamax(pos, eval, d, 0, -SCORE_INFINITE, SCORE_INFINITE, true, prev_best);
        }

        if (aborted_) {
            break;
        }

        if (pv_len_[0] > 0) {
            result.best_move = pv_table_[0][0];
            result.ponder_move = (pv_len_[0] > 1) ? pv_table_[0][1] : Move::none();
            result.pv.assign(pv_table_[0].begin(), pv_table_[0].begin() + pv_len_[0]);
            prev_best = result.best_move;
        }
        prev_score = score;
        result.score = score;
        result.depth = d;
        result.nodes = nodes_;
        result.time_ms = elapsed_ms();

        if (on_info) {
            SearchInfo info;
            info.depth = d;
            info.seldepth = seldepth_;
            info.score = score;
            info.nodes = nodes_;
            info.time_ms = result.time_ms;
            info.nps = (result.time_ms > 0)
                           ? (nodes_ * 1000ULL / static_cast<uint64_t>(result.time_ms))
                           : (nodes_ * 1000ULL);
            info.hashfull = config_.use_tt ? tt_.hashfull() : 0;
            info.pv = result.pv;
            on_info(info);
        }

        if (!limits.infinite && is_mate_score(score)) {
            break;
        }

        // Soft time cutoff: don't start a deeper iteration if > 50% of budget is already used
        if (hard_time_limit_ms_ > 0 && elapsed_ms() * 2 >= hard_time_limit_ms_) {
            break;
        }
    }

    result.nodes = nodes_;
    result.time_ms = elapsed_ms();
    return result;
}

} // namespace shogi
