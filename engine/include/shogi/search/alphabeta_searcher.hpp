#pragma once

#include "shogi/search/mate_solver.hpp"
#include "shogi/search/searcher.hpp"
#include "shogi/search/tt.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

namespace shogi {

struct RootMoveScore {
    Move move = Move::none();
    Score score = -SCORE_INFINITE;
};

// Full-featured iterative-deepening Lazy SMP Alpha-Beta searcher with lockless 4-way TT,
// Quiescence Search, PVS, Null Move Pruning, SEE, 1-ply mate, RFP, Razoring, Futility,
// LMP, LMR, Aspiration Windows, Killer Moves, and History Heuristic.
class AlphaBetaSearcher final : public ISearcher {
public:
    AlphaBetaSearcher();

    std::string_view name() const override { return "alphabeta"; }
    void clear() override;
    void prepare(const SearchConfig& config) override;

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

    // Score all legal root moves at shallow `depth` and return those within `margin_cp` of best.
    // Moves below (best_score - margin_cp) fail low early via alpha cutoff for fast natural opening sampling.
    std::vector<RootMoveScore> score_root_candidates(Position& pos,
                                                     IEvaluator& eval,
                                                     int depth,
                                                     Score margin_cp,
                                                     const SearchConfig& config,
                                                     Move pv_hint = Move::none());

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t HIST_FROM_NB = SQ_NB + 7;
    static constexpr size_t CONT_HIST_SIZE = static_cast<size_t>(PIECE_TYPE_NB) * SQ_NB * PIECE_TYPE_NB * SQ_NB;

    static inline size_t cont_hist_index(PieceType prev_pt, Square prev_to, PieceType cur_pt, Square cur_to) {
        return (((static_cast<size_t>(prev_pt) * SQ_NB + static_cast<size_t>(prev_to)) * PIECE_TYPE_NB
                 + static_cast<size_t>(cur_pt))
                    * SQ_NB
                + static_cast<size_t>(cur_to));
    }

    // Per-thread search state for zero-contention Lazy SMP
    struct WorkerState {
        std::array<std::array<Move, MAX_PLY>, MAX_PLY> pv_table_{};
        std::array<int, MAX_PLY> pv_len_{};
        std::array<std::array<Move, 2>, MAX_PLY> killers_{};
        std::array<std::array<std::array<int32_t, SQ_NB>, HIST_FROM_NB>, COLOR_NB> history_{};
        std::array<std::array<Move, SQ_NB>, PIECE_NB> countermoves_{};
        std::array<std::array<std::array<std::array<int16_t, PIECE_TYPE_NB>, SQ_NB>, PIECE_TYPE_NB>, COLOR_NB> cap_hist_{};
        std::unique_ptr<int16_t[]> cont_hist_;
        std::array<Score, MAX_PLY> eval_stack_{};
        std::array<Move, MAX_PLY> move_stack_{};

        WorkerState() : cont_hist_(std::make_unique<int16_t[]>(CONT_HIST_SIZE)) {
            reset_for_new_game();
        }

        uint64_t nodes = 0;
        uint64_t unflushed_nodes = 0;
        int seldepth = 0;
        int root_depth = 1;
        bool aborted = false;

        // Last fully completed root iteration result (for Lazy SMP best-thread selection)
        int completed_depth = 0;
        Score completed_score = 0;
        Move completed_move = Move::none();
        Move completed_ponder = Move::none();
        std::vector<Move> completed_pv;

        void reset_for_new_game() {
            for (auto& k : killers_) k = {Move::none(), Move::none()};
            for (auto& c : history_) {
                for (auto& f : c) f.fill(0);
            }
            for (auto& p : countermoves_) p.fill(Move::none());
            for (auto& c : cap_hist_) {
                for (auto& pt : c) {
                    for (auto& sq : pt) sq.fill(0);
                }
            }
            if (cont_hist_) {
                std::fill_n(cont_hist_.get(), CONT_HIST_SIZE, int16_t{0});
            }
            eval_stack_.fill(SCORE_INFINITE);
            move_stack_.fill(Move::none());
        }

        void prepare_for_search() {
            for (auto& k : killers_) k = {Move::none(), Move::none()};
            for (auto& c : history_) {
                for (auto& f : c) {
                    for (int32_t& v : f) v >>= 1;
                }
            }
            eval_stack_.fill(SCORE_INFINITE);
            move_stack_.fill(Move::none());
            nodes = 0;
            unflushed_nodes = 0;
            seldepth = 0;
            root_depth = 1;
            aborted = false;
            completed_depth = 0;
            completed_score = 0;
            completed_move = Move::none();
            completed_ponder = Move::none();
            completed_pv.clear();
        }
    };

    Score negamax(WorkerState& w, Position& pos, IEvaluator& eval, int depth, int ply,
                  Score alpha, Score beta, bool allow_null, Move root_pv_hint = Move::none(),
                  Move excluded_move = Move::none());

    Score qsearch(WorkerState& w, Position& pos, IEvaluator& eval, int ply, Score alpha, Score beta, int qply = 0);

    int score_move(const WorkerState& w, const Position& pos, Color us, Move m, Move tt_move,
                   Move countermove, Move prev_move, int ply) const;
    int score_quiet_move(const WorkerState& w, Color us, Move m, Move countermove, Move prev_move, int ply) const;
    int score_capture_move(const WorkerState& w, Color us, Move m) const;
    void update_quiet_heuristics(WorkerState& w, Color us, Move m, Move prev_move,
                                 const Move* quiets_tried, int quiets_count, int depth, int ply);
    void update_capture_heuristics(WorkerState& w, Color us, Move m,
                                   const Move* caps_tried, int caps_count, int depth);

    void flush_nodes(WorkerState& w);
    bool should_stop(WorkerState& w, bool is_main);
    int64_t elapsed_ms() const;
    struct TimeBudget {
        int64_t soft_ms = 0;
        int64_t hard_ms = 0;
    };
    TimeBudget compute_time_budget_ms(const SearchLimits& limits, Color us) const;

    // Shared lockless 4-way Transposition Table
    TranspositionTable tt_;
    int configured_hash_mb_ = 64;

    // Root df-pn mate solver (2 MB, O(1) generation clear)
    DfpnSolver mate_solver_{16};

    // Persistent worker states (keeps history across moves for all threads)
    std::vector<std::unique_ptr<WorkerState>> workers_;

    // Precomputed LMR reduction table [depth][move_index]
    std::array<std::array<int, 64>, 64> lmr_table_{};

    // Shared read-only search parameters & atomic coordination
    SearchConfig config_{};
    Clock::time_point start_time_;
    int64_t soft_time_limit_ms_ = 0;
    int64_t hard_time_limit_ms_ = 0;
    bool is_pondering_ = false;
    const std::atomic<bool>* ponder_hit_ = nullptr;
    uint64_t node_limit_ = 0;
    const std::atomic<bool>* external_stop_ = nullptr;
    std::atomic<bool> local_stop_{false};
    std::atomic<uint64_t> shared_nodes_{0};
};

} // namespace shogi
