#include "shogi/search/mcts_searcher.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/eval/material.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace shogi {

namespace {

constexpr double C_PUCT = 1.4;
constexpr double EVAL_SCALE = 600.0;
constexpr int64_t MOVETIME_MARGIN_MS = 5;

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
    if (limits.movetime_ms > 0) {
        return (limits.movetime_ms > 20)
                   ? (limits.movetime_ms - MOVETIME_MARGIN_MS)
                   : limits.movetime_ms;
    }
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
        return 1000 - MOVETIME_MARGIN_MS;
    }
    return 0;
}

} // namespace

void MctsSearcher::clear() {
    blocks_.clear();
    node_count_ = 0;
}

bool MctsSearcher::ensure_capacity(uint32_t needed_total) {
    if (needed_total > max_nodes_) {
        return false;
    }
    const size_t needed_blocks = static_cast<size_t>((needed_total + BLOCK_SIZE - 1U) >> BLOCK_BITS);
    while (blocks_.size() < needed_blocks) {
        blocks_.push_back(std::make_unique<Node[]>(BLOCK_SIZE));
    }
    return true;
}

uint32_t MctsSearcher::allocate_nodes(uint32_t count) {
    const uint32_t start = node_count_;
    node_count_ += count;
    return start;
}

double MctsSearcher::expand_and_evaluate(uint32_t node_idx, Position& pos, IEvaluator& eval, bool is_root) {
    if (!is_root) {
        const RepetitionState rep = pos.is_repetition();
        if (rep != RepetitionState::NONE) {
            Node& n = node_at(node_idx);
            if (rep == RepetitionState::DRAW) n.set_terminal(0.0);
            else if (rep == RepetitionState::WIN) n.set_terminal(1.0);
            else n.set_terminal(-1.0);
            return n.terminal_value();
        }
    }

    MoveList moves;
    generate_legal(pos, moves);

    if (moves.empty()) {
        Node& n = node_at(node_idx);
        n.set_terminal(-1.0);
        return -1.0;
    }

    const uint32_t num_children = static_cast<uint32_t>(moves.size());
    const double leaf_val = score_to_value(eval.evaluate(pos));

    // If arena memory cap is reached, skip expanding new children and just backpropagate value
    if (!ensure_capacity(node_count_ + num_children)) {
        return leaf_val;
    }

    // Stack-allocated logits (zero heap allocation per expansion)
    std::array<float, MAX_MOVES> logits;
    float max_logit = -1e9f;
    for (uint32_t i = 0; i < num_children; ++i) {
        logits[i] = move_prior_logit(moves[i]);
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    float sum_exp = 0.0f;
    for (uint32_t i = 0; i < num_children; ++i) {
        logits[i] = std::exp(logits[i] - max_logit);
        sum_exp += logits[i];
    }
    const float inv_sum = 1.0f / sum_exp;

    const uint32_t first_child = allocate_nodes(num_children);
    Node& parent = node_at(node_idx);
    parent.first_child = first_child;
    parent.num_children = static_cast<uint16_t>(num_children);
    parent.set_expanded();

    for (uint32_t i = 0; i < num_children; ++i) {
        Node& child = node_at(first_child + i);
        child = Node{};
        child.move = moves[i];
        child.prior = logits[i] * inv_sum;
    }

    return leaf_val;
}

uint32_t MctsSearcher::select_child(uint32_t node_idx) const {
    const Node& parent = node_at(node_idx);
    const double sqrt_parent = std::sqrt(static_cast<double>(std::max<uint32_t>(1U, parent.visits)));

    uint32_t best_child = parent.first_child;
    double best_puct = -1e18;

    for (uint32_t i = 0; i < parent.num_children; ++i) {
        const uint32_t ci = parent.first_child + i;
        const Node& child = node_at(ci);
        const double q = (child.visits > 0)
                             ? (-static_cast<double>(child.value_sum) / static_cast<double>(child.visits))
                             : 0.0;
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
                                  const SearchConfig& config,
                                  const std::atomic<bool>& stop_flag,
                                  const InfoCallback& on_info) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    // Reuse existing arena blocks across searches; cap memory cleanly (min 512 MB or Hash MB)
    const uint64_t cap_mb = static_cast<uint64_t>(std::max(512, config.hash_mb));
    max_nodes_ = static_cast<uint32_t>(std::min<uint64_t>(
        (cap_mb * 1024ULL * 1024ULL) / sizeof(Node),
        0x7FFFFFFFULL));
    node_count_ = 0;

    ensure_capacity(1);
    const uint32_t root_idx = allocate_nodes(1);
    node_at(root_idx) = Node{};

    eval.on_set_position(pos);
    const double root_val = expand_and_evaluate(root_idx, pos, eval, true);
    node_at(root_idx).visits = 1;
    node_at(root_idx).value_sum = static_cast<float>(root_val);

    SearchResult result;
    if (node_at(root_idx).is_terminal() || node_at(root_idx).num_children == 0) {
        result.best_move = Move::none();
        result.score = -SCORE_MATE;
        return result;
    }

    const int64_t time_budget_ms = compute_mcts_time_ms(limits, pos.side_to_move());
    uint64_t sim_limit = limits.nodes;
    if (sim_limit == 0 && limits.depth > 0) {
        sim_limit = static_cast<uint64_t>(200) << std::min(limits.depth, 14);
    }

    std::array<uint32_t, MAX_PLY> path{};
    std::array<Move, MAX_PLY> played_moves{};
    std::array<StateInfo, MAX_PLY> states{};

    uint64_t sims = 0;
    int max_depth_seen = 1;

    while (!stop_flag.load(std::memory_order_relaxed)) {
        if (sim_limit > 0 && sims >= sim_limit) break;
        if (time_budget_ms > 0 && (sims & 63ULL) == 0) {
            const int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        Clock::now() - t0)
                                        .count();
            if (elapsed >= time_budget_ms) break;
        }

        uint32_t cur = root_idx;
        int ply = 0;
        path[0] = cur;

        // 1. Selection
        while (node_at(cur).expanded() && !node_at(cur).is_terminal() && ply < MAX_PLY - 1) {
            cur = select_child(cur);
            const Move m = node_at(cur).move;
            pos.do_move(m, states[ply]);
            eval.on_do_move(pos, m);
            played_moves[ply] = m;
            ++ply;
            path[ply] = cur;
        }
        if (ply > max_depth_seen) max_depth_seen = ply;

        // 2. Expansion & Evaluation
        double value = 0.0;
        if (node_at(cur).is_terminal()) {
            value = node_at(cur).terminal_value();
        } else if (ply >= MAX_PLY - 1) {
            value = score_to_value(eval.evaluate(pos));
        } else {
            value = expand_and_evaluate(cur, pos, eval, false);
        }

        // 3. Undo moves back to root
        for (int i = ply - 1; i >= 0; --i) {
            eval.on_undo_move(pos, played_moves[i]);
            pos.undo_move(played_moves[i]);
        }

        // 4. Backpropagation
        for (int i = ply; i >= 0; --i) {
            Node& n = node_at(path[i]);
            n.visits += 1;
            n.value_sum += static_cast<float>(value);
            value = -value;
        }
        ++sims;
    }

    // Pick best move by highest visit count
    const Node& root = node_at(root_idx);
    uint32_t best_child = root.first_child;
    uint32_t best_visits = 0;
    for (uint32_t i = 0; i < root.num_children; ++i) {
        const uint32_t ci = root.first_child + i;
        if (node_at(ci).visits > best_visits || i == 0) {
            best_visits = node_at(ci).visits;
            best_child = ci;
        }
    }

    const Node& best_node = node_at(best_child);
    result.best_move = best_node.move;
    const double best_q = (best_node.visits > 0)
                              ? (-static_cast<double>(best_node.value_sum) / static_cast<double>(best_node.visits))
                              : 0.0;
    result.score = value_to_score(best_q);
    result.nodes = sims;
    result.depth = max_depth_seen;
    result.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();

    // Extract PV by following most-visited children
    uint32_t pv_node = best_child;
    while (result.pv.size() < 16) {
        const Node& pn = node_at(pv_node);
        result.pv.push_back(pn.move);
        if (!pn.expanded() || pn.num_children == 0) break;
        uint32_t next_c = 0;
        uint32_t next_v = 0;
        for (uint32_t i = 0; i < pn.num_children; ++i) {
            const uint32_t ci = pn.first_child + i;
            if (node_at(ci).visits > next_v) {
                next_v = node_at(ci).visits;
                next_c = ci;
            }
        }
        if (next_v == 0) break;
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
