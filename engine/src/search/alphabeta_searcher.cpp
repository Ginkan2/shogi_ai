#include "shogi/search/alphabeta_searcher.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/eval/material.hpp"

#include <algorithm>
#include <array>

namespace shogi {

namespace {

// Basic MVV-LVA + promotion move scoring for ordering
int score_move(Move m, Move pv_hint) {
    if (!pv_hint.is_none() && m == pv_hint) {
        return 1000000;
    }
    int s = 0;
    if (m.is_capture()) {
        const Score victim = MaterialEvaluator::piece_value(type_of(m.captured_piece()));
        const Score attacker = MaterialEvaluator::piece_value(type_of(m.moved_piece()));
        s += 100000 + victim * 10 - attacker;
    }
    if (m.is_promote()) {
        s += 50000;
    }
    return s;
}

// Pick the highest-scoring move at index >= idx and swap it to idx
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
            budget = rem / 30 + inc;
            if (byo > 0) {
                budget = std::max(budget, byo - 50);
            }
            budget = std::min(budget, std::max<int64_t>(10, rem + byo - 50));
        } else {
            // Pure byoyomi / increment mode
            budget = std::max<int64_t>(10, (byo > 0 ? byo : inc) - 50);
        }
        return std::max<int64_t>(10, budget);
    }

    // If neither depth, nodes, nor time limits were given, use a 1-second safety default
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

Score AlphaBetaSearcher::negamax(Position& pos, IEvaluator& eval, int depth, int ply,
                                 Score alpha, Score beta, Move prev_pv_move) {
    pv_len_[ply] = 0;

    if (ply > seldepth_) {
        seldepth_ = ply;
    }

    // Check repetition at non-root nodes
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

    if (depth <= 0) {
        ++nodes_;
        return eval.evaluate(pos);
    }

    MoveList moves;
    generate_legal(pos, moves);

    if (moves.empty()) {
        // Checkmate (no legal moves)
        ++nodes_;
        return -SCORE_MATE + ply;
    }

    ++nodes_;

    // Score moves for ordering
    std::array<int, MAX_MOVES> scores;
    for (size_t i = 0; i < moves.size(); ++i) {
        scores[i] = score_move(moves[i], prev_pv_move);
    }

    Score best_score = -SCORE_INFINITE;
    StateInfo st;

    for (size_t i = 0; i < moves.size(); ++i) {
        pick_best(moves, scores, i);
        const Move m = moves[i];

        pos.do_move(m, st);
        eval.on_do_move(pos, m);

        const Score score = -negamax(pos, eval, depth - 1, ply + 1, -beta, -alpha, Move::none());

        eval.on_undo_move(pos, m);
        pos.undo_move(m);

        if (aborted_) {
            return 0;
        }

        if (score > best_score) {
            best_score = score;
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
                    break; // Beta cutoff
                }
            }
        }
    }

    return best_score;
}

SearchResult AlphaBetaSearcher::search(Position& pos,
                                       IEvaluator& eval,
                                       const SearchLimits& limits,
                                       const SearchConfig& config,
                                       const std::atomic<bool>& stop_flag,
                                       const InfoCallback& on_info) {
    start_time_ = Clock::now();
    hard_time_limit_ms_ = compute_time_budget_ms(limits, pos.side_to_move());
    node_limit_ = limits.nodes;
    nodes_ = 0;
    seldepth_ = 0;
    stop_flag_ = &stop_flag;
    aborted_ = false;

    SearchResult result;

    // Generate root legal moves first to handle immediate mate / single-move fallback
    MoveList root_moves;
    generate_legal(pos, root_moves);
    if (root_moves.empty()) {
        result.best_move = Move::none();
        result.score = -SCORE_MATE;
        result.time_ms = elapsed_ms();
        return result;
    }

    // Safe fallback in case depth 1 is interrupted immediately
    result.best_move = root_moves[0];
    result.pv = {root_moves[0]};

    eval.on_set_position(pos);

    const int target_depth = (limits.depth > 0)
                                 ? std::min(limits.depth, MAX_PLY - 1)
                                 : std::min(config.max_depth, MAX_PLY - 1);

    Move prev_best = Move::none();

    for (int d = 1; d <= target_depth; ++d) {
        seldepth_ = 0;
        const Score score = negamax(pos, eval, d, 0, -SCORE_INFINITE, SCORE_INFINITE, prev_best);

        if (aborted_) {
            break;
        }

        if (pv_len_[0] > 0) {
            result.best_move = pv_table_[0][0];
            result.ponder_move = (pv_len_[0] > 1) ? pv_table_[0][1] : Move::none();
            result.pv.assign(pv_table_[0].begin(), pv_table_[0].begin() + pv_len_[0]);
            prev_best = result.best_move;
        }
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
            info.pv = result.pv;
            on_info(info);
        }

        // Stop early if forced mate is found (unless infinite analysis)
        if (!limits.infinite && is_mate_score(score)) {
            break;
        }

        // Soft time check: if we already spent > 50% of budget, don't start next deeper iteration
        if (hard_time_limit_ms_ > 0 && elapsed_ms() * 2 >= hard_time_limit_ms_) {
            break;
        }
    }

    result.nodes = nodes_;
    result.time_ms = elapsed_ms();
    return result;
}

} // namespace shogi
