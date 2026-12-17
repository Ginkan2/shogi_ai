#pragma once

#include "shogi/search/searcher.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace shogi {

// PUCT-based Monte Carlo Tree Search using a chunked block-allocated arena
// (zero vector reallocation pauses) and compact 24-byte nodes.
class MctsSearcher final : public ISearcher {
public:
    std::string_view name() const override { return "mcts"; }
    void clear() override;

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

private:
    static constexpr uint8_t FLAG_EXPANDED = 1U << 0;
    static constexpr uint8_t FLAG_TERMINAL = 1U << 1;
    // Bits 2..3 encode terminal value: 0 = draw (0.0), 1 = win (+1.0), 2 = loss (-1.0)
    static constexpr uint8_t TERM_SHIFT = 2U;

    struct Node {
        Move move = Move::none();
        float prior = 0.0f;
        float value_sum = 0.0f; // From THIS node's side-to-move perspective
        uint32_t visits = 0;
        uint32_t first_child = 0;
        uint16_t num_children = 0;
        uint8_t flags = 0;
        uint8_t pad = 0;

        bool expanded() const { return (flags & FLAG_EXPANDED) != 0; }
        bool is_terminal() const { return (flags & FLAG_TERMINAL) != 0; }

        void set_expanded() { flags |= FLAG_EXPANDED; }
        void set_terminal(double val) {
            uint8_t code = 0;
            if (val > 0.5) code = 1;
            else if (val < -0.5) code = 2;
            flags = static_cast<uint8_t>((flags & 0x03U) | FLAG_EXPANDED | FLAG_TERMINAL | (code << TERM_SHIFT));
        }

        double terminal_value() const {
            const uint8_t code = static_cast<uint8_t>(flags >> TERM_SHIFT);
            if (code == 1) return 1.0;
            if (code == 2) return -1.0;
            return 0.0;
        }
    };

    static_assert(sizeof(Node) == 24, "MCTS Node must remain compact (24 bytes)");

    // Chunked arena: allocates 65,536-node blocks (~1.5 MB each) on demand.
    // Eliminates O(N^2) reserve bugs and multi-hundred-MB vector doubling stalls.
    static constexpr uint32_t BLOCK_BITS = 16;
    static constexpr uint32_t BLOCK_SIZE = 1U << BLOCK_BITS;
    static constexpr uint32_t BLOCK_MASK = BLOCK_SIZE - 1U;

    Node& node_at(uint32_t idx) {
        return blocks_[idx >> BLOCK_BITS][idx & BLOCK_MASK];
    }
    const Node& node_at(uint32_t idx) const {
        return blocks_[idx >> BLOCK_BITS][idx & BLOCK_MASK];
    }

    bool ensure_capacity(uint32_t needed_total);
    uint32_t allocate_nodes(uint32_t count);

    double expand_and_evaluate(uint32_t node_idx, Position& pos, IEvaluator& eval, bool is_root);
    uint32_t select_child(uint32_t node_idx) const;

    std::vector<std::unique_ptr<Node[]>> blocks_;
    uint32_t node_count_ = 0;
    uint32_t max_nodes_ = 0;
};

} // namespace shogi
