#pragma once

#include "shogi/search/searcher.hpp"

#include <random>

namespace shogi {

// Uniformly selects a random legal move. Useful as a baseline and protocol test engine.
class RandomSearcher final : public ISearcher {
public:
    RandomSearcher();

    std::string_view name() const override { return "random"; }

    SearchResult search(Position& pos,
                        IEvaluator& eval,
                        const SearchLimits& limits,
                        const SearchConfig& config,
                        const std::atomic<bool>& stop_flag,
                        const InfoCallback& on_info) override;

private:
    std::mt19937_64 rng_;
    uint64_t seeded_with_ = 0;
};

} // namespace shogi
