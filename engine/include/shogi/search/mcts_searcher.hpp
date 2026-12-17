#pragma once

#include "shogi/search/searcher.hpp"

#include <cstdint>
#include <vector>

namespace shogi {

// PUCT-based Monte Carlo Tree Search using any pluggable IEvaluator as value function
// and tactical softmax heuristics as prior policy.
class MctsSearcher final : public ISearcher {
public:
    std::string_view name() const override { return "mcts"; }
    void clear() override { nodes_.clear(); }

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

private:
    struct Node {
        Move move = Move::none();
        float prior = 0.0f;
        int32_t visits = 0;
        double value_sum = 0.0; // From THIS node's side-to-move perspective
        int32_t first_child = -1;
        int32_t num_children = 0;
        bool expanded = false;
        bool is_terminal = false;
        double terminal_value = 0.0;
    };

    double expand_and_evaluate(int32_t node_idx, Position& pos, IEvaluator& eval, bool is_root);
    int32_t select_child(int32_t node_idx) const;

    std::vector<Node> nodes_;
};

} // namespace shogi
