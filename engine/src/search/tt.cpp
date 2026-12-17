#include "shogi/search/tt.hpp"

#include <algorithm>
#include <cstring>

namespace shogi {

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

void TranspositionTable::resize(size_t mb) {
    mb = std::clamp<size_t>(mb, 1, 4096);
    const size_t bytes = mb * 1024ULL * 1024ULL;
    const size_t max_entries = bytes / sizeof(TTEntry);

    // Round down to power of two for fast bitmask indexing
    size_t n = 1;
    while ((n << 1) <= max_entries) {
        n <<= 1;
    }

    entries_.assign(n, TTEntry{});
    mask_ = n - 1;
    generation_ = 1;
}

void TranspositionTable::clear() {
    std::fill(entries_.begin(), entries_.end(), TTEntry{});
    generation_ = 1;
}

void TranspositionTable::new_search() {
    generation_ = static_cast<uint8_t>((generation_ + 1) & 0x3FU);
    if (generation_ == 0) generation_ = 1;
}

const TTEntry* TranspositionTable::probe(Key key) const {
    if (entries_.empty()) return nullptr;
    const TTEntry& entry = entries_[key & mask_];
    if (entry.key == key && entry.bound() != BOUND_NONE) {
        return &entry;
    }
    return nullptr;
}

void TranspositionTable::store(Key key, Move best_move, Score score, int depth, TTBound bound) {
    if (entries_.empty()) return;
    TTEntry& slot = entries_[key & mask_];

    // Replace if empty, old generation, exact bound, same key, or deeper/equal search
    const bool replace = (slot.bound() == BOUND_NONE)
                      || (slot.key == key)
                      || (slot.generation() != generation_)
                      || (bound == BOUND_EXACT)
                      || (depth >= slot.depth);

    if (!replace) return;

    // Preserve existing TT move if storing an upper-bound (fail-low) without a new best move
    if (slot.key == key && best_move.is_none()) {
        best_move = slot.move();
    }

    slot.key = key;
    slot.move_raw = best_move.raw();
    slot.score = static_cast<int16_t>(score);
    slot.depth = static_cast<int8_t>(std::clamp(depth, -128, 127));
    slot.bound_gen = static_cast<uint8_t>((generation_ << 2) | static_cast<uint8_t>(bound));
}

int TranspositionTable::hashfull() const {
    if (entries_.empty()) return 0;
    const size_t sample = std::min<size_t>(1000, entries_.size());
    int used = 0;
    for (size_t i = 0; i < sample; ++i) {
        if (entries_[i].bound() != BOUND_NONE && entries_[i].generation() == generation_) {
            ++used;
        }
    }
    return static_cast<int>((used * 1000ULL) / sample);
}

} // namespace shogi
