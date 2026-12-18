#pragma once

#include "shogi/core/position.hpp"
#include "shogi/core/types.hpp"
#include "shogi/eval/evaluator.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace shogi {

inline constexpr Score SCORE_INFINITE = 32000;
inline constexpr Score SCORE_MATE = 30000;
inline constexpr Score SCORE_MATE_IN_MAX_PLY = 29000;
inline constexpr Score SCORE_DRAW = 0;
inline constexpr int MAX_PLY = 128;

inline constexpr bool is_mate_score(Score s) {
    return s >= SCORE_MATE_IN_MAX_PLY || s <= -SCORE_MATE_IN_MAX_PLY;
}

// Convert mate score to plies to mate (+N if winning in N plies, -N if losing in N plies)
inline constexpr int mate_distance_plies(Score s) {
    return (s > 0) ? (SCORE_MATE - s) : -(SCORE_MATE + s);
}

struct SearchLimits {
    int depth = 0;                 // 0 = unlimited
    uint64_t nodes = 0;            // 0 = unlimited
    int64_t movetime_ms = 0;       // 0 = unset
    int64_t time_ms[COLOR_NB] = {0, 0};
    int64_t inc_ms[COLOR_NB] = {0, 0};
    int64_t byoyomi_ms = 0;
    bool has_clock = false;        // true if btime/wtime/binc/winc/byoyomi was supplied
    bool infinite = false;
    bool ponder = false;           // true on `go ponder`; switches to timed search on `ponder_hit`
    const std::atomic<bool>* ponder_hit = nullptr;
};

// Configurable knobs for ablation experiments across search algorithms
struct SearchConfig {
    int max_depth = 64;
    int hash_mb = 64;
    int threads = 1;
    int network_delay_ms = 120;    // GUI / pipe / thread-join safety delay
    int byoyomi_margin_ms = 200;   // Extra safety margin for byoyomi / low clock
    bool use_tt = true;
    bool use_quiescence = true;
    bool use_pvs = true;
    bool use_null_move = true;
    bool use_lmr = true;
    bool use_see = true;
    bool use_mate1ply = true;
    bool use_mate3ply = false;
    bool use_mate_solver = true;
    int mate_solver_nodes = 15000;
    bool use_futility = true;
    bool use_search_v2 = false; // Experimental; opt-in via UseSearchV2 until statistically proven
    bool use_search_v3 = true;  // Staged MoveGen, qsearch TT+mate1, Cont/Cap History, ProbCut, CheckExt
    uint64_t rng_seed = 0; // 0 = non-deterministic seed
};

struct SearchInfo {
    int depth = 0;
    int seldepth = 0;
    Score score = 0;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
    uint64_t nps = 0;
    int hashfull = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move best_move = Move::none();
    Move ponder_move = Move::none();
    Score score = 0;
    int depth = 0;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
    std::vector<Move> pv;
};

using InfoCallback = std::function<void(const SearchInfo&)>;

// Abstract interface for pluggable search algorithms (Random, AlphaBeta, MCTS, etc.)
class ISearcher {
public:
    virtual ~ISearcher() = default;

    virtual std::string_view name() const = 0;
    virtual void clear() {}
    virtual void prepare(const SearchConfig&) {}

    virtual SearchResult search(Position& pos,
                                IEvaluator& eval,
                                const SearchLimits& limits,
                                const SearchConfig& config,
                                const std::atomic<bool>& stop_flag,
                                const InfoCallback& on_info) = 0;
};

std::unique_ptr<ISearcher> create_searcher(std::string_view name);
std::vector<std::string> available_searchers();

} // namespace shogi
