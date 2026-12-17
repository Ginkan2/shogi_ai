#include "shogi/search/tt.hpp"

#include <algorithm>
#include <cstring>

namespace shogi {

namespace {

// Cyclic 6-bit generation distance (0..63)
inline int gen_distance(uint8_t cur_gen, uint8_t entry_gen) {
    return static_cast<int>((cur_gen - entry_gen) & 0x3FU);
}

} // namespace

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 4096);
    const size_t bytes = mb * 1024ULL * 1024ULL;
    const size_t max_clusters = bytes / sizeof(TTCluster);

    size_t n = 1;
    while ((n << 1) <= max_clusters) {
        n <<= 1;
    }

    clusters_.assign(n, TTCluster{});
    mask_ = n - 1;
    generation_ = 1;
}

void TranspositionTable::clear() {
    std::fill(clusters_.begin(), clusters_.end(), TTCluster{});
    generation_ = 1;
}

void TranspositionTable::new_search() {
    generation_ = static_cast<uint8_t>((generation_ + 1) & 0x3FU);
    if (generation_ == 0) generation_ = 1;
}

const TTEntry* TranspositionTable::probe(Key key) const {
    if (clusters_.empty()) return nullptr;
    const TTCluster& cluster = clusters_[key & mask_];
    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        const TTEntry& e = cluster.entries[i];
        if (e.key == key && e.bound() != BOUND_NONE) {
            return &e;
        }
    }
    return nullptr;
}

void TranspositionTable::store(Key key, Move best_move, Score score, int depth, TTBound bound) {
    if (clusters_.empty()) return;
    TTCluster& cluster = clusters_[key & mask_];

    TTEntry* replace = &cluster.entries[0];
    int worst_priority = 1000000;

    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        TTEntry& e = cluster.entries[i];

        // 1. Exact key match -> update in place (preserve existing move if new move is none)
        if (e.key == key && e.bound() != BOUND_NONE) {
            if (best_move.is_none()) {
                best_move = e.move();
            }
            // Don't overwrite a much deeper same-generation exact/valid entry with a shallow non-exact entry
            if (bound != BOUND_EXACT && e.generation() == generation_ && depth < e.depth - 3) {
                if (!best_move.is_none() && e.move_raw == 0) {
                    e.move_raw = best_move.raw();
                }
                return;
            }
            replace = &e;
            break;
        }

        // 2. Empty slot -> take immediately
        if (e.bound() == BOUND_NONE) {
            replace = &e;
            break;
        }

        // 3. Replacement priority: lower depth and older generation are evicted first
        const int age = gen_distance(generation_, e.generation());
        const int priority = static_cast<int>(e.depth) - 8 * age + (e.bound() == BOUND_EXACT ? 2 : 0);
        if (priority < worst_priority) {
            worst_priority = priority;
            replace = &e;
        }
    }

    replace->key = key;
    replace->move_raw = best_move.raw();
    replace->score = static_cast<int16_t>(score);
    replace->depth = static_cast<int8_t>(std::clamp(depth, -128, 127));
    replace->bound_gen = static_cast<uint8_t>((generation_ << 2) | static_cast<uint8_t>(bound));
}

int TranspositionTable::hashfull() const {
    if (clusters_.empty()) return 0;
    const size_t sample_clusters = std::min<size_t>(250, clusters_.size());
    size_t used = 0;
    for (size_t i = 0; i < sample_clusters; ++i) {
        for (size_t w = 0; w < TTCluster::WAYS; ++w) {
            const TTEntry& e = clusters_[i].entries[w];
            if (e.bound() != BOUND_NONE && e.generation() == generation_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample_clusters * TTCluster::WAYS));
}

} // namespace shogi
