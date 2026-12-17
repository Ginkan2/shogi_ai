#pragma once

#include "shogi/search/searcher.hpp"

#include <array>
#include <chrono>

namespace shogi {

// Iterative-deepening NegaMax Alpha-Beta searcher with PV tracking and MVV-LVA ordering.
// Designed to be extended in Phase 3 with TT, Quiescence, Null Move, and LMR.
class AlphaBetaSearcher final : public ISearcher {
public:
    std::string_view name() const override { return "alphabeta"; }

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

private:
    using Clock = std::chrono::steady_clock;

    Score negamax(Position& pos, IEvaluator& eval, int depth, int ply,
                  Score alpha, Score beta, Move prev_pv_move);

    bool should_stop();
    int64_t elapsed_ms() const;
    int64_t compute_time_budget_ms(const SearchLimits& limits, Color us) const;

    // Triangular PV table
    std::array<std::array<Move, MAX_PLY>, MAX_PLY> pv_table_{};
    std::array<int, MAX_PLY> pv_len_{};

    Clock::time_point start_time_;
    int64_t hard_time_limit_ms_ = 0;
    uint64_t node_limit_ = 0;
    uint64_t nodes_ = 0;
    int seldepth_ = 0;
    const std::atomic<bool>* stop_flag_ = nullptr;
    bool aborted_ = false;
};

} // namespace shogi
