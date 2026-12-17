#include "shogi/search/mcts_searcher.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/eval/material.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace shogi {

namespace {

constexpr double C_PUCT = 1.4;
constexpr double EVAL_SCALE = 600.0;

inline double score_to_value(Score s) {
    return std::tanh(static_cast<double>(s) / EVAL_SCALE);
}

inline Score value_to_score(double v) {
    const double clamped = std::clamp(v, -0.9995, 0.9995);
    return static_cast<Score>(std::lround(std::atanh(clamped) * EVAL_SCALE));
}

float move_prior_logit(Move m) {
    float logit = 0.0f;
    if (m.is_capture()) {
        const Score victim = MaterialEvaluator::piece_value(type_of(m.captured_piece()));
        logit += 1.5f + static_cast<float>(victim) / 600.0f;
    }
    if (m.is_promote()) {
        logit += 1.0f;
    }
    if (m.is_drop()) {
        logit += 0.3f;
    }
    return logit;
}

int64_t compute_mcts_time_ms(const SearchLimits& limits, Color us) {
    if (limits.infinite) return 0;
    if (limits.movetime_ms > 0) return limits.movetime_ms;
    const int64_t rem = limits.time_ms[us];
    const int64_t inc = limits.inc_ms[us];
    const int64_t byo = limits.byoyomi_ms;
    if (rem > 0 || inc > 0 || byo > 0) {
        if (rem > 0) {
            int64_t b = rem / 28 + inc;
            if (byo > 0) b = std::max(b, byo - 50);
            return std::max<int64_t>(10, std::min(b, rem + byo - 50));
        }
        return std::max<int64_t>(10, (byo > 0 ? byo : inc) - 50);
    }
    if (limits.nodes == 0 && limits.depth == 0) {
        return 1000;
    }
    return 0;
}

} // namespace

double MctsSearcher::expand_and_evaluate(int32_t node_idx, Position& pos, IEvaluator& eval, bool is_root) {
    if (!is_root) {
        const RepetitionState rep = pos.is_repetition();
        if (rep != RepetitionState::NONE) {
            nodes_[node_idx].expanded = true;
            nodes_[node_idx].is_terminal = true;
            if (rep == RepetitionState::DRAW) nodes_[node_idx].terminal_value = 0.0;
            else if (rep == RepetitionState::WIN) nodes_[node_idx].terminal_value = 1.0;
            else nodes_[node_idx].terminal_value = -1.0;
            return nodes_[node_idx].terminal_value;
        }
    }

    MoveList moves;
    generate_legal(pos, moves);

    if (moves.empty()) {
        nodes_[node_idx].expanded = true;
        nodes_[node_idx].is_terminal = true;
        nodes_[node_idx].terminal_value = -1.0;
        return -1.0;
    }

    // Compute softmax priors
    std::vector<float> logits(moves.size());
    float max_logit = -1e9f;
    for (size_t i = 0; i < moves.size(); ++i) {
        logits[i] = move_prior_logit(moves[i]);
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    float sum_exp = 0.0f;
    for (float& l : logits) {
        l = std::exp(l - max_logit);
        sum_exp += l;
    }

    const int32_t first_child = static_cast<int32_t>(nodes_.size());
    const int32_t num_children = static_cast<int32_t>(moves.size());
    nodes_[node_idx].first_child = first_child;
    nodes_[node_idx].num_children = num_children;
    nodes_[node_idx].expanded = true;

    nodes_.reserve(nodes_.size() + moves.size());
    for (size_t i = 0; i < moves.size(); ++i) {
        Node child;
        child.move = moves[i];
        child.prior = logits[i] / sum_exp;
        nodes_.push_back(child);
    }

    return score_to_value(eval.evaluate(pos));
}

int32_t MctsSearcher::select_child(int32_t node_idx) const {
    const Node& parent = nodes_[node_idx];
    const double sqrt_parent = std::sqrt(static_cast<double>(std::max(1, parent.visits)));

    int32_t best_child = parent.first_child;
    double best_puct = -1e18;

    for (int32_t i = 0; i < parent.num_children; ++i) {
        const int32_t ci = parent.first_child + i;
        const Node& child = nodes_[ci];
        // Child value is from child's side-to-move perspective -> negate for parent
        const double q = (child.visits > 0) ? (-child.value_sum / static_cast<double>(child.visits)) : 0.0;
        const double u = C_PUCT * static_cast<double>(child.prior) * sqrt_parent
                       / (1.0 + static_cast<double>(child.visits));
        const double puct = q + u;
        if (puct > best_puct) {
            best_puct = puct;
            best_child = ci;
        }
    }
    return best_child;
}

SearchResult MctsSearcher::search(Position& pos,
                                  IEvaluator& eval,
                                  const SearchLimits& limits,
                                  const SearchConfig& /*config*/,
                                  const std::atomic<bool>& stop_flag,
                                  const InfoCallback& on_info) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    nodes_.clear();
    nodes_.reserve(65536);
    nodes_.push_back(Node{}); // Root index 0

    eval.on_set_position(pos);
    const double root_val = expand_and_evaluate(0, pos, eval, true);
    nodes_[0].visits = 1;
    nodes_[0].value_sum = root_val;

    SearchResult result;
    if (nodes_[0].is_terminal || nodes_[0].num_children == 0) {
        result.best_move = Move::none();
        result.score = -SCORE_MATE;
        return result;
    }

    const int64_t time_budget_ms = compute_mcts_time_ms(limits, pos.side_to_move());
    uint64_t sim_limit = limits.nodes;
    if (sim_limit == 0 && limits.depth > 0) {
        // Map depth limit cleanly to simulation budget for consistent CLI usage
        sim_limit = static_cast<uint64_t>(200) << std::min(limits.depth, 14);
    }

    std::vector<int32_t> path;
    std::vector<Move> played_moves;
    std::vector<StateInfo> states(MAX_PLY);

    uint64_t sims = 0;
    int max_depth_seen = 1;

    while (!stop_flag.load(std::memory_order_relaxed)) {
        if (sim_limit > 0 && sims >= sim_limit) break;
        if (time_budget_ms > 0 && (sims & 127ULL) == 0) {
            const int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        Clock::now() - t0)
                                        .count();
            if (elapsed >= time_budget_ms) break;
        }

        path.clear();
        played_moves.clear();
        int32_t cur = 0;
        path.push_back(cur);

        // 1. Selection
        int ply = 0;
        while (nodes_[cur].expanded && !nodes_[cur].is_terminal && ply < MAX_PLY - 1) {
            cur = select_child(cur);
            const Move m = nodes_[cur].move;
            pos.do_move(m, states[ply]);
            eval.on_do_move(pos, m);
            played_moves.push_back(m);
            path.push_back(cur);
            ++ply;
        }
        if (ply > max_depth_seen) max_depth_seen = ply;

        // 2. Expansion & Evaluation
        double value = 0.0;
        if (nodes_[cur].is_terminal) {
            value = nodes_[cur].terminal_value;
        } else if (ply >= MAX_PLY - 1) {
            value = score_to_value(eval.evaluate(pos));
        } else {
            value = expand_and_evaluate(cur, pos, eval, false);
        }

        // 3. Undo moves back to root
        for (int i = static_cast<int>(played_moves.size()) - 1; i >= 0; --i) {
            eval.on_undo_move(pos, played_moves[i]);
            pos.undo_move(played_moves[i]);
        }

        // 4. Backpropagation
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            Node& n = nodes_[path[i]];
            n.visits += 1;
            n.value_sum += value;
            value = -value;
        }
        ++sims;
    }

    // Pick best move by highest visit count
    int32_t best_child = nodes_[0].first_child;
    int32_t best_visits = -1;
    for (int32_t i = 0; i < nodes_[0].num_children; ++i) {
        const int32_t ci = nodes_[0].first_child + i;
        if (nodes_[ci].visits > best_visits) {
            best_visits = nodes_[ci].visits;
            best_child = ci;
        }
    }

    result.best_move = nodes_[best_child].move;
    const double best_q = (nodes_[best_child].visits > 0)
                              ? (-nodes_[best_child].value_sum / static_cast<double>(nodes_[best_child].visits))
                              : 0.0;
    result.score = value_to_score(best_q);
    result.nodes = sims;
    result.depth = max_depth_seen;
    result.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();

    // Extract PV by following most-visited children
    int32_t pv_node = best_child;
    while (pv_node >= 0 && result.pv.size() < 16) {
        result.pv.push_back(nodes_[pv_node].move);
        if (!nodes_[pv_node].expanded || nodes_[pv_node].num_children == 0) break;
        int32_t next_c = -1;
        int32_t next_v = 0;
        for (int32_t i = 0; i < nodes_[pv_node].num_children; ++i) {
            const int32_t ci = nodes_[pv_node].first_child + i;
            if (nodes_[ci].visits > next_v) {
                next_v = nodes_[ci].visits;
                next_c = ci;
            }
        }
        pv_node = next_c;
    }
    if (result.pv.size() >= 2) {
        result.ponder_move = result.pv[1];
    }

    if (on_info) {
        SearchInfo info;
        info.depth = result.depth;
        info.seldepth = result.depth;
        info.score = result.score;
        info.nodes = result.nodes;
        info.time_ms = result.time_ms;
        info.nps = (result.time_ms > 0)
                       ? (result.nodes * 1000ULL / static_cast<uint64_t>(result.time_ms))
                       : (result.nodes * 1000ULL);
        info.pv = result.pv;
        on_info(info);
    }

    return result;
}

} // namespace shogi
