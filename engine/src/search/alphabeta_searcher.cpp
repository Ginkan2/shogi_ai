#include "shogi/search/alphabeta_searcher.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/eval/material.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <thread>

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
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d >= 3 && m >= 3) {
                lmr_table_[d][m] = std::max(1, static_cast<int>(0.65 + std::log(d) * std::log(m) / 2.35));
            } else {
                lmr_table_[d][m] = 0;
            }
        }
    }
    workers_.push_back(std::make_unique<WorkerState>());
    clear();
}

void AlphaBetaSearcher::clear() {
    tt_.clear();
    for (auto& w : workers_) {
        w->reset_for_new_game();
    }
}

void AlphaBetaSearcher::prepare(const SearchConfig& config) {
    const int hash_mb = std::clamp(config.hash_mb, 1, 4096);
    if (hash_mb != configured_hash_mb_) {
        tt_.resize(static_cast<size_t>(hash_mb));
        configured_hash_mb_ = hash_mb;
    }
    const int num_threads = std::clamp(config.threads, 1, 32);
    while (static_cast<int>(workers_.size()) < num_threads) {
        workers_.push_back(std::make_unique<WorkerState>());
    }
}

int AlphaBetaSearcher::score_capture_move(const WorkerState& w, Color us, Move m) const {
    const PieceType cap_pt = m.is_capture() ? type_of(m.captured_piece()) : NO_PIECE_TYPE;
    const PieceType att_pt = type_of(m.moved_piece());
    const Score victim = m.is_capture() ? MaterialEvaluator::piece_value(cap_pt) : 0;
    const Score attacker = MaterialEvaluator::piece_value(att_pt);
    int s = victim * 10 - attacker + (m.is_promote() ? 5000 : 0);
    if (config_.use_search_v3) {
        s += static_cast<int>(w.cap_hist_[us][att_pt][m.to()][cap_pt]) / 16;
    }
    return s;
}

int AlphaBetaSearcher::score_quiet_move(const WorkerState& w, Color us, Move m,
                                        Move countermove, Move prev_move, int ply) const {
    if (ply < MAX_PLY) {
        if (m == w.killers_[ply][0]) return 800000;
        if (m == w.killers_[ply][1]) return 790000;
    }
    if ((config_.use_search_v2 || config_.use_search_v3) && !countermove.is_none() && m == countermove) {
        return 780000;
    }
    int s = w.history_[us][history_from_index(m)][m.to()];
    if (config_.use_search_v3 && !prev_move.is_none() && w.cont_hist_) {
        const size_t idx = cont_hist_index(type_of(prev_move.moved_piece()), prev_move.to(),
                                           type_of(m.moved_piece()), m.to());
        s += static_cast<int>(w.cont_hist_[idx]);
    }
    return s;
}

int AlphaBetaSearcher::score_move(const WorkerState& w, const Position& pos, Color us,
                                  Move m, Move tt_move, Move countermove, Move prev_move, int ply) const {
    if (!tt_move.is_none() && m == tt_move) {
        return 2000000;
    }
    if (m.is_capture()) {
        const int cap_score = score_capture_move(w, us, m);
        if (!config_.use_see || m.is_promote() || pos.see_ge(m, 0)) {
            return 1000000 + cap_score;
        }
        return -100000 + cap_score;
    }
    if (m.is_promote()) {
        return 900000 + (config_.use_search_v3 ? score_capture_move(w, us, m) : 0);
    }
    return score_quiet_move(w, us, m, countermove, prev_move, ply);
}

void AlphaBetaSearcher::update_quiet_heuristics(WorkerState& w, Color us, Move m, Move prev_move,
                                                const Move* quiets_tried, int quiets_count,
                                                int depth, int ply) {
    if (m.is_capture() || m.is_promote()) return;

    if (ply < MAX_PLY && w.killers_[ply][0] != m) {
        w.killers_[ply][1] = w.killers_[ply][0];
        w.killers_[ply][0] = m;
    }

    if ((config_.use_search_v2 || config_.use_search_v3) && !prev_move.is_none()) {
        w.countermoves_[prev_move.moved_piece()][prev_move.to()] = m;
    }

    const bool use_cont = (config_.use_search_v3 && !prev_move.is_none() && w.cont_hist_ != nullptr);
    const PieceType prev_pt = use_cont ? type_of(prev_move.moved_piece()) : NO_PIECE_TYPE;
    const Square prev_to = use_cont ? prev_move.to() : SQ_NONE;

    auto apply_hist = [&](Move qm, int32_t delta) {
        const size_t fi = history_from_index(qm);
        const Square to = qm.to();
        int32_t& h = w.history_[us][fi][to];
        h += delta - (h * std::abs(delta)) / 32768;
        if (use_cont) {
            const size_t idx = cont_hist_index(prev_pt, prev_to, type_of(qm.moved_piece()), to);
            int32_t ch = w.cont_hist_[idx];
            ch += delta - (ch * std::abs(delta)) / 16384;
            w.cont_hist_[idx] = static_cast<int16_t>(std::clamp<int32_t>(ch, -16384, 16384));
        }
    };

    const int32_t bonus = std::min(depth * depth * 16, 4096);
    apply_hist(m, bonus);

    // History malus: penalize quiet moves tried earlier in this node that failed to cause a cutoff
    if ((config_.use_search_v2 || config_.use_search_v3) && quiets_tried != nullptr) {
        const int32_t malus = -bonus;
        for (int k = 0; k < quiets_count; ++k) {
            if (quiets_tried[k] != m) {
                apply_hist(quiets_tried[k], malus);
            }
        }
    }
}

void AlphaBetaSearcher::update_capture_heuristics(WorkerState& w, Color us, Move m,
                                                  const Move* caps_tried, int caps_count,
                                                  int depth) {
    if (!config_.use_search_v3 || (!m.is_capture() && !m.is_promote())) return;

    auto apply_cap = [&](Move cm, int32_t delta) {
        const PieceType att_pt = type_of(cm.moved_piece());
        const PieceType cap_pt = cm.is_capture() ? type_of(cm.captured_piece()) : NO_PIECE_TYPE;
        int32_t ch = w.cap_hist_[us][att_pt][cm.to()][cap_pt];
        ch += delta - (ch * std::abs(delta)) / 16384;
        w.cap_hist_[us][att_pt][cm.to()][cap_pt] = static_cast<int16_t>(std::clamp<int32_t>(ch, -16384, 16384));
    };

    const int32_t bonus = std::min(depth * depth * 16, 4096);
    apply_cap(m, bonus);
    if (caps_tried != nullptr) {
        const int32_t malus = -bonus;
        for (int k = 0; k < caps_count; ++k) {
            if (caps_tried[k] != m) {
                apply_cap(caps_tried[k], malus);
            }
        }
    }
}

int64_t AlphaBetaSearcher::elapsed_ms() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start_time_).count();
}

AlphaBetaSearcher::TimeBudget AlphaBetaSearcher::compute_time_budget_ms(const SearchLimits& limits, Color us) const {
    if (limits.infinite) return {0, 0};
    if (limits.movetime_ms > 0) {
        return {std::max<int64_t>(1, limits.movetime_ms / 2), limits.movetime_ms};
    }

    const int64_t rem = std::max<int64_t>(0, limits.time_ms[us]);
    const int64_t inc = std::max<int64_t>(0, limits.inc_ms[us]);
    const int64_t byo = std::max<int64_t>(0, limits.byoyomi_ms);

    if (limits.has_clock || rem > 0 || inc > 0 || byo > 0) {
        if (rem == 0 && inc == 0 && byo == 0) {
            return {5, 5};
        }

        const int64_t base_safety = std::max<int64_t>(
            20, static_cast<int64_t>(config_.network_delay_ms) + static_cast<int64_t>(config_.byoyomi_margin_ms));

        if (byo > 0) {
            const int64_t total_avail = rem + byo;
            const int64_t safety = (total_avail <= base_safety * 2)
                                       ? std::min<int64_t>(base_safety, total_avail / 3)
                                       : base_safety;
            const int64_t max_hard = std::max<int64_t>(5, total_avail - safety);
            if (rem == 0) {
                const int64_t hard = max_hard;
                const int64_t soft = std::max<int64_t>(5, (hard * 72) / 100);
                return {soft, hard};
            }
            const int64_t byo_safety = (byo <= base_safety * 2) ? std::min<int64_t>(base_safety, byo / 3) : base_safety;
            const int64_t byo_safe = std::max<int64_t>(5, byo - byo_safety);
            const int64_t target_soft = rem / 35 + (byo_safe * 65) / 100;
            const int64_t soft = std::clamp<int64_t>(target_soft, 5, std::max<int64_t>(5, (max_hard * 75) / 100));
            const int64_t hard = std::clamp<int64_t>(std::max<int64_t>(soft * 2, byo_safe), soft, max_hard);
            return {soft, hard};
        }

        if (inc > 0) {
            // Fischer increment is added AFTER the move, so we must strictly finish inside `rem`.
            if (rem == 0) {
                return {5, 5};
            }
            if (rem <= base_safety + 100) {
                const int64_t t = std::max<int64_t>(5, rem / 4);
                return {t, t};
            }
            const int64_t max_hard = std::max<int64_t>(5, rem - base_safety);
            const int64_t target_soft = rem / 35 + (inc * 70) / 100;
            const int64_t soft = std::clamp<int64_t>(target_soft, 5, std::max<int64_t>(5, (max_hard * 65) / 100));
            const int64_t hard = std::clamp<int64_t>(soft * 2, soft, std::max<int64_t>(soft, (max_hard * 85) / 100));
            return {soft, hard};
        }

        // Sudden death (kiremake): rem > 0, byo == 0, inc == 0
        if (rem <= base_safety + 200) {
            const int64_t t = std::max<int64_t>(5, rem / 10);
            return {t, t};
        }
        const int64_t max_hard = std::max<int64_t>(5, rem - base_safety);
        const int64_t soft = std::clamp<int64_t>(rem / 45, 5, std::max<int64_t>(5, max_hard / 4));
        const int64_t hard = std::clamp<int64_t>(rem / 18, soft, std::max<int64_t>(soft, max_hard / 2));
        return {soft, hard};
    }

    if (limits.depth == 0 && limits.nodes == 0) {
        return {500, 1000};
    }
    return {0, 0};
}

void AlphaBetaSearcher::flush_nodes(WorkerState& w) {
    if (w.unflushed_nodes > 0) {
        shared_nodes_.fetch_add(w.unflushed_nodes, std::memory_order_relaxed);
        w.unflushed_nodes = 0;
    }
}

bool AlphaBetaSearcher::should_stop(WorkerState& w, bool is_main) {
    if (w.aborted) return true;
    if (local_stop_.load(std::memory_order_relaxed)) {
        w.aborted = true;
        return true;
    }
    if (external_stop_ && external_stop_->load(std::memory_order_relaxed)) {
        local_stop_.store(true, std::memory_order_relaxed);
        w.aborted = true;
        return true;
    }

    if ((w.nodes & 511ULL) == 0) {
        flush_nodes(w);
        if (node_limit_ > 0 && shared_nodes_.load(std::memory_order_relaxed) >= node_limit_) {
            local_stop_.store(true, std::memory_order_relaxed);
            w.aborted = true;
            return true;
        }
        if (is_main) {
            if (is_pondering_ && ponder_hit_ && ponder_hit_->load(std::memory_order_acquire)) {
                is_pondering_ = false;
                start_time_ = Clock::now();
            }
            if (!is_pondering_ && hard_time_limit_ms_ > 0 && elapsed_ms() >= hard_time_limit_ms_) {
                local_stop_.store(true, std::memory_order_relaxed);
                w.aborted = true;
                return true;
            }
        }
    }
    return false;
}

Score AlphaBetaSearcher::qsearch(WorkerState& w, Position& pos, IEvaluator& eval,
                                 int ply, Score alpha, Score beta, int qply) {
    if (ply > w.seldepth) {
        w.seldepth = ply;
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
        ++w.nodes;
        ++w.unflushed_nodes;
        return eval.evaluate(pos);
    }

    if (should_stop(w, &w == workers_[0].get())) {
        return 0;
    }

    const bool is_pv = (beta - alpha > 1);
    const bool in_check = pos.in_check();
    const bool use_q_tt = (config_.use_search_v3 && config_.use_tt);
    const Score orig_alpha = alpha;
    const Key pos_key = use_q_tt ? pos.key() : 0;
    Move tt_move = Move::none();

    if (use_q_tt) {
        TTEntry tte;
        if (tt_.probe(pos_key, tte)) {
            tt_move = tte.move();
            if (!is_pv) {
                const Score tt_score = score_from_tt(tte.score, ply);
                const TTBound bound = tte.bound();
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

    ++w.nodes;
    ++w.unflushed_nodes;

    // Instant 1-ply mate check at qsearch entry (catches horizon drop-mates allowed at depth=1!)
    if (config_.use_search_v3 && config_.use_mate1ply && !in_check && qply == 0) {
        const Move mate1 = find_mate_in_1(pos);
        if (!mate1.is_none()) {
            const Score ms = SCORE_MATE - ply - 1;
            if (use_q_tt) {
                tt_.store(pos_key, mate1, score_to_tt(ms, ply), 0, BOUND_EXACT);
            }
            return ms;
        }
    }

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
        scores[i] = score_move(w, pos, us, moves[i], tt_move, Move::none(), Move::none(), ply);
    }

    Move best_move = Move::none();
    StateInfo st;
    for (size_t i = 0; i < moves.size(); ++i) {
        pick_best(moves, scores, i);
        const Move m = moves[i];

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

        const Score score = -qsearch(w, pos, eval, ply + 1, -beta, -alpha, qply + 1);

        eval.on_undo_move(pos, m);
        pos.undo_move(m);

        if (w.aborted) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    break;
                }
            }
        }
    }

    if (use_q_tt && !w.aborted) {
        TTBound bound = BOUND_UPPER;
        if (best_score >= beta) {
            bound = BOUND_LOWER;
        } else if (best_score > orig_alpha) {
            bound = BOUND_EXACT;
        }
        tt_.store(pos_key, best_move, score_to_tt(best_score, ply), 0, bound);
    }

    return best_score;
}

Score AlphaBetaSearcher::negamax(WorkerState& w, Position& pos, IEvaluator& eval, int depth, int ply,
                                 Score alpha, Score beta, bool allow_null, Move root_pv_hint,
                                 Move excluded_move) {
    w.pv_len_[ply] = 0;

    if (ply > w.seldepth) {
        w.seldepth = ply;
    }

    const bool is_root = (ply == 0);
    const bool is_pv = (beta - alpha > 1);
    const bool in_singular = !excluded_move.is_none();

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
        ++w.nodes;
        ++w.unflushed_nodes;
        return eval.evaluate(pos);
    }

    if (should_stop(w, &w == workers_[0].get())) {
        return 0;
    }

    const bool in_check = pos.in_check();
    if (in_check && depth <= 0 && ply < MAX_PLY - 2) {
        depth = 1;
    }

    // 2. Leaf node -> Quiescence Search or static evaluation
    if (depth <= 0) {
        if (config_.use_quiescence) {
            return qsearch(w, pos, eval, ply, alpha, beta);
        }
        ++w.nodes;
        ++w.unflushed_nodes;
        return eval.evaluate(pos);
    }

    // Mate distance pruning
    if (!is_root) {
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta = std::min(beta, SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // 3. Lockless 4-way Transposition Table probe
    const Key pos_key = pos.key();
    Move tt_move = root_pv_hint;
    bool tt_hit = false;
    TTEntry tte{};
    Score tt_score = 0;
    if (config_.use_tt && !in_singular) {
        if (tt_.probe(pos_key, tte)) {
            tt_hit = true;
            tt_score = score_from_tt(tte.score, ply);
            if (tt_move.is_none()) {
                tt_move = tte.move();
            }
            if (!is_pv && tte.depth >= depth) {
                const TTBound bound = tte.bound();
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

    ++w.nodes;
    ++w.unflushed_nodes;

    // 4. Fast 1-ply mate check
    if (config_.use_mate1ply && !is_root && !in_check && !in_singular && depth <= 3) {
        const Move mate_move = find_mate_in_1(pos);
        if (!mate_move.is_none()) {
            const Score mate_score = SCORE_MATE - ply - 1;
            w.pv_table_[ply][0] = mate_move;
            w.pv_len_[ply] = 1;
            if (config_.use_tt) {
                tt_.store(pos_key, mate_move, score_to_tt(mate_score, ply), depth, BOUND_EXACT);
            }
            return mate_score;
        }
    }

    // 4-ext. Optional shallow 3-ply mate check
    if (config_.use_mate3ply && !is_root && !in_check && !in_singular && (depth == 2 || depth == 3)) {
        const Move mate3 = find_mate_in_3(pos, false);
        if (!mate3.is_none()) {
            const Score mate_score = SCORE_MATE - ply - 3;
            w.pv_table_[ply][0] = mate3;
            w.pv_len_[ply] = 1;
            if (config_.use_tt) {
                tt_.store(pos_key, mate3, score_to_tt(mate_score, ply), depth, BOUND_LOWER);
            }
            return mate_score;
        }
    }

    // Internal Iterative Reductions (IIR): reduce depth when no TT move guides ordering
    if (config_.use_search_v2 && !in_check && !in_singular && depth >= 5 && tt_move.is_none()) {
        --depth;
    }

    Score static_eval = -SCORE_INFINITE;
    bool improving = false;
    const bool can_prune = (!is_pv && !in_check && !is_root && !in_singular);

    if (can_prune) {
        static_eval = eval.evaluate(pos);
        w.eval_stack_[ply] = static_eval;
        if ((config_.use_search_v2 || config_.use_search_v3) && ply >= 2 && w.eval_stack_[ply - 2] != SCORE_INFINITE) {
            improving = (static_eval > w.eval_stack_[ply - 2]);
        }

        // 4a. Reverse Futility Pruning (Shogi-safe margins; tighter when not improving)
        if (config_.use_futility && depth <= 5 && beta < SCORE_MATE_IN_MAX_PLY) {
            const Score rfp_margin = (config_.use_search_v2 || config_.use_search_v3)
                                         ? (120 * depth - (improving ? 0 : 25))
                                         : (120 * depth);
            if (static_eval - rfp_margin >= beta) {
                return static_eval - rfp_margin;
            }
        }

        // 4b. Razoring
        if (config_.use_futility && config_.use_quiescence && depth <= 2
            && alpha > -SCORE_MATE_IN_MAX_PLY && static_eval + 260 * depth <= alpha) {
            const Score q = qsearch(w, pos, eval, ply, alpha, beta, 0);
            if (w.aborted) return 0;
            if (q <= alpha) {
                return q;
            }
        }

        // 4c. Null Move Pruning (skip when TT upper-bound already indicates fail-low)
        const bool tt_says_fail_low = (config_.use_search_v3 && tt_hit && tte.bound() == BOUND_UPPER && tt_score < beta);
        if (config_.use_null_move && allow_null && !tt_says_fail_low && depth >= 3
            && beta < SCORE_MATE_IN_MAX_PLY && static_eval >= beta) {
            const int R = (config_.use_search_v2 || config_.use_search_v3)
                              ? (2 + depth / 5 + std::min<int>((static_eval - beta) / 350, 2))
                              : (2 + depth / 6);
            StateInfo null_st;
            w.move_stack_[ply] = Move::none();
            pos.do_null_move(null_st);
            const Score null_score = -negamax(w, pos, eval, depth - 1 - R, ply + 1,
                                              -beta, -beta + 1, false);
            pos.undo_null_move();

            if (w.aborted) return 0;
            if (null_score >= beta && !is_mate_score(null_score)) {
                return beta;
            }
        }

        // 4d. ProbCut (SearchV3): shallow tactical cutoff on winning captures
        if (config_.use_search_v3 && config_.use_quiescence && depth >= 5
            && std::abs(beta) < SCORE_MATE_IN_MAX_PLY) {
            const Score prob_beta = std::min<Score>(SCORE_MATE_IN_MAX_PLY - 1, beta + 200);
            if (!(tt_hit && tte.depth >= depth - 3 && tte.bound() == BOUND_UPPER && tt_score < prob_beta)) {
                const Score see_thresh = std::max<Score>(0, prob_beta - static_eval);
                MoveList pc_caps;
                generate_captures(pos, pc_caps);
                if (!pc_caps.empty()) {
                    const Color us_pc = pos.side_to_move();
                    std::array<int, MAX_MOVES> pc_scores;
                    for (size_t i = 0; i < pc_caps.size(); ++i) {
                        pc_scores[i] = score_capture_move(w, us_pc, pc_caps[i]);
                    }
                    StateInfo pc_st;
                    for (size_t i = 0; i < pc_caps.size(); ++i) {
                        pick_best(pc_caps, pc_scores, i);
                        const Move m = pc_caps[i];
                        if (!pos.see_ge(m, see_thresh)) continue;

                        pos.do_move(m, pc_st);
                        w.move_stack_[ply] = m;
                        eval.on_do_move(pos, m);

                        Score sc = -qsearch(w, pos, eval, ply + 1, -prob_beta, -prob_beta + 1, 0);
                        if (!w.aborted && sc >= prob_beta) {
                            sc = -negamax(w, pos, eval, depth - 4, ply + 1, -prob_beta, -prob_beta + 1, true);
                        }

                        eval.on_undo_move(pos, m);
                        pos.undo_move(m);
                        if (w.aborted) return 0;

                        if (sc >= prob_beta) {
                            if (config_.use_tt) {
                                tt_.store(pos_key, m, score_to_tt(sc, ply), depth - 3, BOUND_LOWER);
                            }
                            return sc;
                        }
                    }
                }
            }
        }
    } else {
        w.eval_stack_[ply] = SCORE_INFINITE;
    }

    const Color us = pos.side_to_move();
    const Move prev_move = (ply > 0) ? w.move_stack_[ply - 1] : Move::none();
    const Move countermove = ((config_.use_search_v2 || config_.use_search_v3) && !prev_move.is_none())
                                 ? w.countermoves_[prev_move.moved_piece()][prev_move.to()]
                                 : Move::none();

    const Score orig_alpha = alpha;
    Score best_score = -SCORE_INFINITE;
    Move best_move = Move::none();
    StateInfo st;
    int quiet_searched = 0;
    Move quiets_tried[64];
    int quiets_tried_cnt = 0;
    Move caps_tried[32];
    int caps_tried_cnt = 0;
    int moves_searched = 0;
    int evasion_ext = 0;
    int tt_singular_ext = 0;

    // Shared move-search body used by both Staged MoveGen (SearchV3) and legacy single-pass path
    auto search_move = [&](Move m, bool is_bad_capture) -> bool {
        const bool is_quiet = !m.is_capture() && !m.is_promote();

        if (can_prune && config_.use_see && moves_searched > 0 && depth <= 4
            && m.is_capture() && !m.is_promote() && best_score > -SCORE_MATE_IN_MAX_PLY) {
            if (!pos.see_ge(m, -120 * depth)) {
                return false;
            }
        }

        pos.do_move(m, st);
        const bool gives_check = pos.in_check();

        if (can_prune && config_.use_futility && moves_searched > 0 && is_quiet && !gives_check
            && depth <= 3 && best_score > -SCORE_MATE_IN_MAX_PLY) {
            const bool is_major_drop = m.is_drop()
                                       && (m.drop_piece_type() == ROOK || m.drop_piece_type() == BISHOP);
            const int lmp_limit = (config_.use_search_v3 && !improving)
                                      ? (4 + depth * depth * 2)
                                      : (6 + depth * depth * 3);
            const Score fut_margin = 140 * depth;
            if ((!is_major_drop && quiet_searched >= lmp_limit) || static_eval + fut_margin <= alpha) {
                pos.undo_move(m);
                return false;
            }
        }

        if (is_quiet) {
            ++quiet_searched;
            if (quiets_tried_cnt < 64) {
                quiets_tried[quiets_tried_cnt++] = m;
            }
        } else if (caps_tried_cnt < 32) {
            caps_tried[caps_tried_cnt++] = m;
        }

        w.move_stack_[ply] = m;
        eval.on_do_move(pos, m);

        int check_ext = 0;
        if (config_.use_search_v3 && gives_check && !in_singular && !is_bad_capture
            && (!m.is_drop() || depth <= 5) && ply < 2 * w.root_depth && ply < MAX_PLY - 4) {
            check_ext = 1;
        }
        const int move_ext = std::min(1, evasion_ext + check_ext + ((m == tt_move) ? tt_singular_ext : 0));
        const int new_depth = depth - 1 + move_ext;
        Score score = 0;

        if (moves_searched == 0 || !config_.use_pvs) {
            score = -negamax(w, pos, eval, new_depth, ply + 1, -beta, -alpha, true);
        } else {
            int reduction = 0;
            if (config_.use_lmr && depth >= 3 && moves_searched >= 3
                && !in_check && !gives_check && move_ext == 0
                && is_quiet) {
                reduction = lmr_table_[std::min(depth, 63)][std::min<int>(moves_searched, 63)];
                if (is_pv) {
                    reduction = std::max(0, reduction - 1);
                }
                if (config_.use_search_v2 || config_.use_search_v3) {
                    if (!improving && depth >= 4) {
                        ++reduction;
                    }
                    int32_t h_sum = w.history_[us][history_from_index(m)][m.to()];
                    if (config_.use_search_v3 && !prev_move.is_none() && w.cont_hist_) {
                        h_sum += w.cont_hist_[cont_hist_index(type_of(prev_move.moved_piece()), prev_move.to(),
                                                              type_of(m.moved_piece()), m.to())];
                    }
                    reduction -= h_sum / (config_.use_search_v3 ? 10240 : 8192);
                }
                if (ply < MAX_PLY && (m == w.killers_[ply][0] || m == w.killers_[ply][1]
                                      || ((config_.use_search_v2 || config_.use_search_v3) && m == countermove))) {
                    reduction = std::max(0, reduction - 1);
                }
                reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
            }

            score = -negamax(w, pos, eval, new_depth - reduction, ply + 1, -alpha - 1, -alpha, true);

            if (!w.aborted && reduction > 0 && score > alpha) {
                score = -negamax(w, pos, eval, new_depth, ply + 1, -alpha - 1, -alpha, true);
            }

            if (!w.aborted && is_pv && score > alpha && score < beta) {
                score = -negamax(w, pos, eval, new_depth, ply + 1, -beta, -alpha, true);
            }
        }

        eval.on_undo_move(pos, m);
        pos.undo_move(m);
        ++moves_searched;

        if (w.aborted) return true;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;

                if (!in_singular) {
                    w.pv_table_[ply][0] = m;
                    const int child_len = w.pv_len_[ply + 1];
                    for (int j = 0; j < child_len && j + 1 < MAX_PLY; ++j) {
                        w.pv_table_[ply][j + 1] = w.pv_table_[ply + 1][j];
                    }
                    w.pv_len_[ply] = std::min(child_len + 1, MAX_PLY - 1);
                }

                if (alpha >= beta) {
                    if (!in_singular) {
                        if (is_quiet) {
                            update_quiet_heuristics(w, us, m, prev_move, quiets_tried, quiets_tried_cnt, depth, ply);
                        } else {
                            update_capture_heuristics(w, us, m, caps_tried, caps_tried_cnt, depth);
                        }
                    }
                    return true; // Beta cutoff!
                }
            }
        }
        return false;
    };

    // 5. Move generation & search
    if (config_.use_search_v3 && !in_check && !in_singular) {
        // Staged MoveGen: Stage 0 (TT) -> Stage 1 (Good Captures/Promos) -> Stage 2 (Quiets/Drops) -> Stage 3 (Bad Captures)
        Move searched_tt = Move::none();
        bool cutoff = false;

        // Stage 0: Try TT move immediately without generating any other legal moves!
        if (!tt_move.is_none() && is_legal_move(pos, tt_move)) {
            searched_tt = tt_move;
            const bool tt_bad_cap = (tt_move.is_capture() && !tt_move.is_promote() && config_.use_see
                                     && !pos.see_ge(tt_move, 0));
            cutoff = search_move(tt_move, tt_bad_cap);
            if (w.aborted) return 0;
        }

        MoveList bad_caps;
        if (!cutoff) {
            // Stage 1: Generate & search winning/equal captures and promotions
            MoveList caps;
            generate_captures(pos, caps);
            MoveList good_caps;
            std::array<int, MAX_MOVES> good_scores;
            for (size_t i = 0; i < caps.size(); ++i) {
                const Move m = caps[i];
                if (m == searched_tt) continue;
                const int sc = score_capture_move(w, us, m);
                if (!m.is_capture() || m.is_promote() || !config_.use_see || pos.see_ge(m, 0)) {
                    good_scores[good_caps.size()] = sc;
                    good_caps.push(m);
                } else {
                    bad_caps.push(m);
                }
            }
            for (size_t i = 0; i < good_caps.size(); ++i) {
                pick_best(good_caps, good_scores, i);
                cutoff = search_move(good_caps[i], false);
                if (w.aborted) return 0;
                if (cutoff) break;
            }
        }

        if (!cutoff) {
            // Stage 2: Generate & search quiet moves and drops
            MoveList quiets;
            generate_quiets(pos, quiets);
            std::array<int, MAX_MOVES> q_scores;
            for (size_t i = 0; i < quiets.size(); ++i) {
                q_scores[i] = score_quiet_move(w, us, quiets[i], countermove, prev_move, ply);
            }
            for (size_t i = 0; i < quiets.size(); ++i) {
                pick_best(quiets, q_scores, i);
                const Move m = quiets[i];
                if (m == searched_tt) continue;
                cutoff = search_move(m, false);
                if (w.aborted) return 0;
                if (cutoff) break;
            }
        }

        if (!cutoff && !bad_caps.empty()) {
            // Stage 3: Deferred losing captures
            std::array<int, MAX_MOVES> b_scores;
            for (size_t i = 0; i < bad_caps.size(); ++i) {
                b_scores[i] = score_capture_move(w, us, bad_caps[i]);
            }
            for (size_t i = 0; i < bad_caps.size(); ++i) {
                pick_best(bad_caps, b_scores, i);
                cutoff = search_move(bad_caps[i], true);
                if (w.aborted) return 0;
                if (cutoff) break;
            }
        }

        if (moves_searched == 0) {
            return -SCORE_MATE + ply;
        }
    } else {
        // Check evasions, singular search, or legacy SearchV3=false path
        MoveList moves;
        generate_legal(pos, moves);

        if (moves.empty()) {
            return in_singular ? alpha : (-SCORE_MATE + ply);
        }

        if ((config_.use_search_v2 || config_.use_search_v3) && in_check && !in_singular
            && moves.size() == 1 && ply < 2 * w.root_depth && ply < MAX_PLY - 4) {
            evasion_ext = 1;
        }

        if (config_.use_search_v2 && !is_root && !in_singular && evasion_ext == 0
            && moves.size() > 1 && depth >= 8 && tt_hit && !tt_move.is_none()
            && tte.depth >= depth - 3 && tte.bound() != BOUND_UPPER
            && !is_mate_score(tt_score) && ply < 2 * w.root_depth && ply < MAX_PLY - 4) {
            const Score singular_beta = std::max<Score>(-SCORE_MATE_IN_MAX_PLY + 1, tt_score - 3 * depth);
            const int se_depth = (depth - 1) / 2;
            const Score se_score = negamax(w, pos, eval, se_depth, ply,
                                           singular_beta - 1, singular_beta, false, Move::none(), tt_move);
            if (w.aborted) return 0;
            if (se_score < singular_beta) {
                tt_singular_ext = 1;
            }
        }

        std::array<int, MAX_MOVES> scores;
        for (size_t i = 0; i < moves.size(); ++i) {
            scores[i] = score_move(w, pos, us, moves[i], tt_move, countermove, prev_move, ply);
        }

        for (size_t i = 0; i < moves.size(); ++i) {
            pick_best(moves, scores, i);
            const Move m = moves[i];
            if (m == excluded_move) {
                continue;
            }
            const bool is_bad_cap = (m.is_capture() && !m.is_promote() && scores[i] < 0);
            const bool cutoff = search_move(m, is_bad_cap);
            if (w.aborted) return 0;
            if (cutoff) break;
        }
    }

    // 6. Store in lockless 4-way TT
    if (config_.use_tt && !in_singular && !w.aborted) {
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
    // Record start_time_ FIRST so any allocation or setup overhead is strictly accounted for
    start_time_ = Clock::now();
    config_ = config;
    prepare(config_);

    const TimeBudget budget = compute_time_budget_ms(limits, pos.side_to_move());
    soft_time_limit_ms_ = budget.soft_ms;
    hard_time_limit_ms_ = budget.hard_ms;
    ponder_hit_ = limits.ponder_hit;
    is_pondering_ = limits.ponder && !(ponder_hit_ && ponder_hit_->load(std::memory_order_acquire));
    node_limit_ = limits.nodes;
    external_stop_ = &stop_flag;
    local_stop_.store(false, std::memory_order_relaxed);
    shared_nodes_.store(0, std::memory_order_relaxed);

    // Avoid helper thread spawn/clone/join overhead when time budget is very small
    int num_threads = std::clamp(config_.threads, 1, 32);
    if (!limits.infinite && !is_pondering_ && hard_time_limit_ms_ > 0 && hard_time_limit_ms_ < 80) {
        num_threads = 1;
    }

    if (config_.use_tt) {
        tt_.new_search();
    }
    for (int t = 0; t < num_threads; ++t) {
        workers_[t]->prepare_for_search();
    }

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

    // Instant root 1-ply mate shortcut
    if (config_.use_mate1ply && !limits.infinite && !is_pondering_ && !pos.in_check()) {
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

    // Root df-pn forced mate shortcut (zero NPS overhead on normal search; exits in <1us if no checks)
    const bool allow_dfpn_time = (hard_time_limit_ms_ == 0 || hard_time_limit_ms_ >= 50);
    if (config_.use_mate_solver && config_.mate_solver_nodes > 0 && !limits.infinite && !is_pondering_ && allow_dfpn_time) {
        uint64_t dfpn_nodes = static_cast<uint64_t>(config_.mate_solver_nodes);
        if (config_.use_search_v3 && hard_time_limit_ms_ >= 500) {
            dfpn_nodes = std::max<uint64_t>(dfpn_nodes, 30000ULL);
        }
        if (limits.nodes > 0) {
            dfpn_nodes = std::min<uint64_t>(dfpn_nodes, limits.nodes / 8);
        }
        const int64_t dfpn_time_ms = (hard_time_limit_ms_ > 0)
                                         ? std::clamp<int64_t>(hard_time_limit_ms_ / 10, 2,
                                                               (hard_time_limit_ms_ >= 500 ? 40 : 20))
                                         : 20;
        if (dfpn_nodes >= 64) {
            const MateResult mr = mate_solver_.solve(pos, dfpn_nodes, dfpn_time_ms, stop_flag, 25);
            if (mr.status == MateStatus::PROVEN && !mr.pv.empty()) {
                const int plies = static_cast<int>(mr.pv.size());
                result.best_move = mr.pv[0];
                result.ponder_move = (mr.pv.size() > 1) ? mr.pv[1] : Move::none();
                result.score = SCORE_MATE - plies;
                result.depth = plies;
                result.nodes = mr.nodes;
                result.pv = mr.pv;
                result.time_ms = elapsed_ms();
                if (on_info) {
                    SearchInfo info;
                    info.depth = plies;
                    info.seldepth = plies;
                    info.score = result.score;
                    info.nodes = mr.nodes;
                    info.time_ms = result.time_ms;
                    info.nps = (result.time_ms > 0)
                                   ? (mr.nodes * 1000ULL / static_cast<uint64_t>(result.time_ms))
                                   : (mr.nodes * 1000ULL);
                    info.hashfull = config_.use_tt ? tt_.hashfull() : 0;
                    info.pv = result.pv;
                    on_info(info);
                }
                return result;
            }
        }
    }

    const int target_depth = (limits.depth > 0)
                                 ? std::min(limits.depth, MAX_PLY - 1)
                                 : std::min(config_.max_depth, MAX_PLY - 1);

    // Prepare isolated per-thread Position, history, and Evaluator clones BEFORE mutating `pos`
    std::vector<std::deque<StateInfo>> helper_histories(static_cast<size_t>(num_threads));
    std::vector<Position> helper_positions(static_cast<size_t>(num_threads));
    std::vector<std::unique_ptr<IEvaluator>> helper_evals(static_cast<size_t>(num_threads));
    for (int tid = 1; tid < num_threads; ++tid) {
        helper_positions[tid] = pos.clone_with_history(helper_histories[tid]);
        helper_evals[tid] = eval.clone();
    }

    // Launch Lazy SMP helper threads (tid = 1 .. num_threads - 1)
    std::vector<std::thread> helper_threads;
    if (num_threads > 1) {
        helper_threads.reserve(static_cast<size_t>(num_threads - 1));
        for (int tid = 1; tid < num_threads; ++tid) {
            helper_threads.emplace_back([this, tid, &helper_positions, &helper_evals, target_depth]() {
                Position& local_pos = helper_positions[tid];
                IEvaluator& local_eval = *helper_evals[tid];
                local_eval.on_set_position(local_pos);

                WorkerState& w = *workers_[tid];
                Move prev_best = Move::none();
                Score prev_score = 0;

                // Staggered depth diversification across helper threads
                const int start_d = 1 + (tid % 2);
                for (int d = start_d; d <= target_depth; ++d) {
                    if (local_stop_.load(std::memory_order_relaxed)) break;
                    if (d > 3 && ((d + tid) % 3 == 0)) continue;

                    w.seldepth = 0;
                    w.root_depth = d;
                    Score score = 0;
                    if (d >= 4 && !is_mate_score(prev_score)) {
                        Score delta = 45 + (tid % 4) * 15;
                        Score alpha = std::max(-SCORE_INFINITE, prev_score - delta);
                        Score beta = std::min(SCORE_INFINITE, prev_score + delta);
                        while (!w.aborted) {
                            score = negamax(w, local_pos, local_eval, d, 0, alpha, beta, true, prev_best);
                            if (w.aborted) break;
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
                        score = negamax(w, local_pos, local_eval, d, 0,
                                        -SCORE_INFINITE, SCORE_INFINITE, true, prev_best);
                    }

                    if (w.aborted) break;
                    if (w.pv_len_[0] > 0) {
                        prev_best = w.pv_table_[0][0];
                        w.completed_depth = d;
                        w.completed_score = score;
                        w.completed_move = w.pv_table_[0][0];
                        w.completed_ponder = (w.pv_len_[0] > 1) ? w.pv_table_[0][1] : Move::none();
                        w.completed_pv.assign(w.pv_table_[0].begin(), w.pv_table_[0].begin() + w.pv_len_[0]);
                    }
                    prev_score = score;
                }
                flush_nodes(w);
            });
        }
    }

    // Main thread (tid = 0) iterative deepening
    WorkerState& main_w = *workers_[0];
    eval.on_set_position(pos);

    Move prev_best = Move::none();
    Score prev_score = 0;
    bool prev_score_valid = false;
    int stable_iters = 0;
    Move last_iter_best = Move::none();
    const bool smart_clock = (limits.has_clock && limits.movetime_ms == 0 && !limits.infinite);

    for (int d = 1; d <= target_depth; ++d) {
        main_w.seldepth = 0;
        main_w.root_depth = d;
        Score score = 0;

        if (d >= 4 && !is_mate_score(prev_score)) {
            Score delta = 45;
            Score alpha = std::max(-SCORE_INFINITE, prev_score - delta);
            Score beta = std::min(SCORE_INFINITE, prev_score + delta);

            while (true) {
                score = negamax(main_w, pos, eval, d, 0, alpha, beta, true, prev_best);
                if (main_w.aborted) break;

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
            score = negamax(main_w, pos, eval, d, 0, -SCORE_INFINITE, SCORE_INFINITE, true, prev_best);
        }

        if (main_w.aborted) {
            break;
        }

        flush_nodes(main_w);
        const uint64_t total_n = shared_nodes_.load(std::memory_order_relaxed);

        const Score last_score = prev_score;
        if (main_w.pv_len_[0] > 0) {
            result.best_move = main_w.pv_table_[0][0];
            result.ponder_move = (main_w.pv_len_[0] > 1) ? main_w.pv_table_[0][1] : Move::none();
            result.pv.assign(main_w.pv_table_[0].begin(), main_w.pv_table_[0].begin() + main_w.pv_len_[0]);
            prev_best = result.best_move;
            if (result.best_move == last_iter_best) {
                ++stable_iters;
            } else {
                stable_iters = 1;
                last_iter_best = result.best_move;
            }
        }
        prev_score = score;
        result.score = score;
        result.depth = d;
        result.nodes = total_n;
        result.time_ms = elapsed_ms();

        if (on_info) {
            SearchInfo info;
            info.depth = d;
            info.seldepth = main_w.seldepth;
            info.score = score;
            info.nodes = total_n;
            info.time_ms = result.time_ms;
            info.nps = (result.time_ms > 0)
                           ? (total_n * 1000ULL / static_cast<uint64_t>(result.time_ms))
                           : (total_n * 1000ULL);
            info.hashfull = config_.use_tt ? tt_.hashfull() : 0;
            info.pv = result.pv;
            on_info(info);
        }

        if (is_pondering_ && ponder_hit_ && ponder_hit_->load(std::memory_order_acquire)) {
            is_pondering_ = false;
            start_time_ = Clock::now();
        }

        if (!limits.infinite && is_mate_score(score)) {
            break;
        }

        if (!is_pondering_ && soft_time_limit_ms_ > 0) {
            int64_t eff_soft = soft_time_limit_ms_;
            if (smart_clock && d >= 6) {
                if (prev_score_valid && !is_mate_score(last_score) && score <= last_score - 50) {
                    eff_soft = std::min(hard_time_limit_ms_, (soft_time_limit_ms_ * 160) / 100);
                } else if (stable_iters >= 4) {
                    eff_soft = (soft_time_limit_ms_ * 70) / 100;
                }
            }
            if (elapsed_ms() >= eff_soft) {
                break;
            }
        }
        prev_score_valid = true;
    }

    // Signal all Lazy SMP helper threads to stop and join cleanly
    local_stop_.store(true, std::memory_order_relaxed);
    for (auto& th : helper_threads) {
        if (th.joinable()) th.join();
    }

    flush_nodes(main_w);

    // Best-thread selection: adopt a helper's result if it found a winning mate or searched strictly deeper
    for (int tid = 1; tid < num_threads; ++tid) {
        const WorkerState& hw = *workers_[tid];
        if (hw.completed_move.is_none() || hw.completed_depth <= 0) continue;
        const bool helper_mate_win = (hw.completed_score >= SCORE_MATE_IN_MAX_PLY);
        const bool cur_mate_win = (result.score >= SCORE_MATE_IN_MAX_PLY);
        if ((helper_mate_win && (!cur_mate_win || hw.completed_score > result.score))
            || (!cur_mate_win && hw.completed_depth > result.depth)) {
            result.best_move = hw.completed_move;
            result.ponder_move = hw.completed_ponder;
            result.score = hw.completed_score;
            result.depth = hw.completed_depth;
            result.pv = hw.completed_pv;
        }
    }

    result.nodes = shared_nodes_.load(std::memory_order_relaxed);
    result.time_ms = elapsed_ms();
    return result;
}

std::vector<RootMoveScore> AlphaBetaSearcher::score_root_candidates(Position& pos,
                                                                    IEvaluator& eval,
                                                                    int depth,
                                                                    Score margin_cp,
                                                                    const SearchConfig& config,
                                                                    Move pv_hint) {
    MoveList moves;
    generate_legal(pos, moves);
    std::vector<RootMoveScore> candidates;
    if (moves.empty()) return candidates;

    config_ = config;
    config_.threads = 1;
    if (config_.hash_mb != configured_hash_mb_) {
        configured_hash_mb_ = std::max(1, config_.hash_mb);
        tt_.resize(static_cast<size_t>(configured_hash_mb_));
    }

    start_time_ = Clock::now();
    hard_time_limit_ms_ = 0;
    node_limit_ = 0;
    external_stop_ = nullptr;
    local_stop_.store(false, std::memory_order_relaxed);
    shared_nodes_.store(0, std::memory_order_relaxed);

    if (workers_.empty()) {
        workers_.push_back(std::make_unique<WorkerState>());
    }
    WorkerState& w = *workers_[0];
    w.prepare_for_search();
    w.root_depth = std::max(1, depth);

    if (config_.use_tt) {
        tt_.new_search();
    }
    eval.on_set_position(pos);

    Move tt_move = pv_hint;
    if (tt_move.is_none() && config_.use_tt) {
        TTEntry tte;
        if (tt_.probe(pos.key(), tte)) {
            tt_move = tte.move();
        }
    }

    const Color us = pos.side_to_move();
    std::array<int, MAX_MOVES> scores;
    for (size_t i = 0; i < moves.size(); ++i) {
        scores[i] = score_move(w, pos, us, moves[i], tt_move, Move::none(), Move::none(), 0);
    }

    const int search_depth = std::max(1, depth);
    Score best_score = -SCORE_INFINITE;
    StateInfo st;
    std::vector<RootMoveScore> raw;
    raw.reserve(moves.size());

    for (size_t i = 0; i < moves.size(); ++i) {
        pick_best(moves, scores, i);
        const Move m = moves[i];

        pos.do_move(m, st);
        w.move_stack_[0] = m;
        eval.on_do_move(pos, m);

        Score sc = 0;
        if (best_score == -SCORE_INFINITE) {
            sc = -negamax(w, pos, eval, search_depth - 1, 1, -SCORE_INFINITE, SCORE_INFINITE, true);
        } else {
            // Moves strictly below (best_score - margin_cp) fail high in child immediately
            const Score floor_sc = std::max<Score>(-SCORE_MATE + 16, best_score - margin_cp);
            sc = -negamax(w, pos, eval, search_depth - 1, 1, -SCORE_INFINITE, -floor_sc + 1, true);
        }

        eval.on_undo_move(pos, m);
        pos.undo_move(m);

        if (sc > best_score) {
            best_score = sc;
        }
        if (sc >= best_score - margin_cp) {
            raw.push_back(RootMoveScore{m, sc});
        }
    }

    const Score final_floor = std::max<Score>(-SCORE_MATE + 16, best_score - margin_cp);
    for (const auto& item : raw) {
        if (item.score >= final_floor) {
            candidates.push_back(item);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const RootMoveScore& a, const RootMoveScore& b) {
        return a.score > b.score;
    });
    return candidates;
}

} // namespace shogi
