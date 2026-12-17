#include "shogi/search/random_searcher.hpp"
#include "shogi/core/movegen.hpp"

#include <chrono>

namespace shogi {

RandomSearcher::RandomSearcher() {
    std::random_device rd;
    rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
}

SearchResult RandomSearcher::search(Position& pos,
                                    IEvaluator& /*eval*/,
                                    const SearchLimits& /*limits*/,
                                    const SearchConfig& config,
                                    const std::atomic<bool>& /*stop_flag*/,
                                    const InfoCallback& on_info) {
    if (config.rng_seed != 0 && config.rng_seed != seeded_with_) {
        rng_.seed(config.rng_seed);
        seeded_with_ = config.rng_seed;
    }

    const auto t0 = std::chrono::steady_clock::now();
    MoveList moves;
    generate_legal(pos, moves);

    SearchResult res;
    res.nodes = 1;
    res.depth = 1;

    if (!moves.empty()) {
        std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
        res.best_move = moves[dist(rng_)];
        res.pv.push_back(res.best_move);
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    if (on_info && !res.best_move.is_none()) {
        SearchInfo info;
        info.depth = 1;
        info.seldepth = 1;
        info.score = 0;
        info.nodes = 1;
        info.time_ms = res.time_ms;
        info.nps = res.time_ms > 0 ? (1000 / static_cast<uint64_t>(res.time_ms)) : 1000;
        info.pv = res.pv;
        on_info(info);
    }

    return res;
}

} // namespace shogi
