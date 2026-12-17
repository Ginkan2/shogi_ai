#include "shogi/search/tt.hpp"

#include <algorithm>

namespace shogi {

namespace {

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

    clusters_ = std::vector<TTCluster>(n);
    mask_ = n - 1;
    generation_ = 1;
}

void TranspositionTable::clear() {
    for (auto& cluster : clusters_) {
        for (size_t i = 0; i < TTCluster::WAYS; ++i) {
            cluster.entries[i].key_xor.store(0, std::memory_order_relaxed);
            cluster.entries[i].data.store(0, std::memory_order_relaxed);
        }
    }
    generation_ = 1;
}

void TranspositionTable::new_search() {
    generation_ = static_cast<uint8_t>((generation_ + 1) & 0x3FU);
    if (generation_ == 0) generation_ = 1;
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    if (clusters_.empty()) return false;
    const TTCluster& cluster = clusters_[key & mask_];
    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        const uint64_t d = cluster.entries[i].data.load(std::memory_order_relaxed);
        const uint64_t kx = cluster.entries[i].key_xor.load(std::memory_order_relaxed);
        if ((kx ^ d) == key) {
            const TTEntry snap = AtomicTTEntry::unpack(key, d);
            if (snap.bound() != BOUND_NONE) {
                out = snap;
                return true;
            }
        }
    }
    return false;
}

void TranspositionTable::store(Key key, Move best_move, Score score, int depth, TTBound bound) {
    if (clusters_.empty()) return;
    TTCluster& cluster = clusters_[key & mask_];

    size_t replace_idx = 0;
    int worst_priority = 1000000;

    for (size_t i = 0; i < TTCluster::WAYS; ++i) {
        const uint64_t d = cluster.entries[i].data.load(std::memory_order_relaxed);
        const uint64_t kx = cluster.entries[i].key_xor.load(std::memory_order_relaxed);
        const Key e_key = kx ^ d;
        const TTEntry snap = AtomicTTEntry::unpack(e_key, d);

        // 1. Exact key match -> update in place
        if (e_key == key && snap.bound() != BOUND_NONE) {
            if (best_move.is_none()) {
                best_move = snap.move();
            }
            if (bound != BOUND_EXACT && snap.generation() == generation_ && depth < snap.depth - 3) {
                if (!best_move.is_none() && snap.move_raw == 0) {
                    const uint64_t nd = AtomicTTEntry::pack_data(
                        best_move.raw(), snap.score, snap.depth, snap.bound_gen);
                    cluster.entries[i].key_xor.store(key ^ nd, std::memory_order_relaxed);
                    cluster.entries[i].data.store(nd, std::memory_order_relaxed);
                }
                return;
            }
            replace_idx = i;
            break;
        }

        // 2. Empty slot -> take immediately
        if (snap.bound() == BOUND_NONE) {
            replace_idx = i;
            break;
        }

        // 3. Age + depth-preferred victim selection
        const int age = gen_distance(generation_, snap.generation());
        const int priority = static_cast<int>(snap.depth) - 8 * age
                           + (snap.bound() == BOUND_EXACT ? 2 : 0);
        if (priority < worst_priority) {
            worst_priority = priority;
            replace_idx = i;
        }
    }

    const uint8_t bg = static_cast<uint8_t>((generation_ << 2) | static_cast<uint8_t>(bound));
    const int8_t d8 = static_cast<int8_t>(std::clamp(depth, -128, 127));
    const uint64_t packed = AtomicTTEntry::pack_data(best_move.raw(), static_cast<int16_t>(score), d8, bg);

    cluster.entries[replace_idx].key_xor.store(key ^ packed, std::memory_order_relaxed);
    cluster.entries[replace_idx].data.store(packed, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    if (clusters_.empty()) return 0;
    const size_t sample_clusters = std::min<size_t>(250, clusters_.size());
    size_t used = 0;
    for (size_t i = 0; i < sample_clusters; ++i) {
        for (size_t w = 0; w < TTCluster::WAYS; ++w) {
            const uint64_t d = clusters_[i].entries[w].data.load(std::memory_order_relaxed);
            const uint8_t bg = static_cast<uint8_t>((d >> 56) & 0xFFULL);
            const TTBound b = static_cast<TTBound>(bg & 0x03U);
            const uint8_t gen = static_cast<uint8_t>(bg >> 2);
            if (b != BOUND_NONE && gen == generation_) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample_clusters * TTCluster::WAYS));
}

} // namespace shogi
