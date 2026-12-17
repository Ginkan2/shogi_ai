#pragma once

#include "shogi/search/searcher.hpp"
#include "shogi/search/tt.hpp"

#include <array>
#include <chrono>

namespace shogi {

// Full-featured iterative-deepening Alpha-Beta searcher with individually toggleable
// Transposition Table, Quiescence Search, PVS, Null Move Pruning, LMR,
// Aspiration Windows, Killer Moves, and History Heuristic.
class AlphaBetaSearcher final : public ISearcher {
public:
    AlphaBetaSearcher();

    std::string_view name() const override { return "alphabeta"; }
    void clear() override;

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

private:
    using Clock = std::chrono::steady_clock;

    Score negamax(Position& pos, IEvaluator& eval, int depth, int ply,
                  Score alpha, Score beta, bool allow_null, Move root_pv_hint = Move::none());

    Score qsearch(Position& pos, IEvaluator& eval, int ply, Score alpha, Score beta);

    int score_move(const Position& pos, Color us, Move m, Move tt_move, int ply) const;
    void update_quiet_heuristics(Color us, Move m, int depth, int ply);

    bool should_stop();
    int64_t elapsed_ms() const;
    int64_t compute_time_budget_ms(const SearchLimits& limits, Color us) const;

    // Transposition Table
    TranspositionTable tt_;
    int configured_hash_mb_ = 64;

    // Triangular PV table
    std::array<std::array<Move, MAX_PLY>, MAX_PLY> pv_table_{};
    std::array<int, MAX_PLY> pv_len_{};

    // Killer moves (2 slots per ply) & History heuristic (from 0..80 or drop 81..87 -> to 0..80)
    static constexpr size_t HIST_FROM_NB = SQ_NB + 7;
    std::array<std::array<Move, 2>, MAX_PLY> killers_{};
    std::array<std::array<std::array<int32_t, SQ_NB>, HIST_FROM_NB>, COLOR_NB> history_{};

    // Precomputed LMR reduction table [depth][move_index]
    std::array<std::array<int, 64>, 64> lmr_table_{};

    SearchConfig config_{};
    Clock::time_point start_time_;
    int64_t hard_time_limit_ms_ = 0;
    uint64_t node_limit_ = 0;
    uint64_t nodes_ = 0;
    int seldepth_ = 0;
    const std::atomic<bool>* stop_flag_ = nullptr;
    bool aborted_ = false;
};

} // namespace shogi
