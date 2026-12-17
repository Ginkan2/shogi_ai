#pragma once

#include "shogi/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

enum TTBound : uint8_t {
    BOUND_NONE = 0,
    BOUND_UPPER = 1, // Fail-low (alpha)
    BOUND_LOWER = 2, // Fail-high (beta)
    BOUND_EXACT = 3  // Exact PV score
};

// Compact 16-byte transposition table entry (4 entries per 64B cache line)
struct TTEntry {
    Key key = 0;
    uint32_t move_raw = 0;
    int16_t score = 0;
    int8_t depth = 0;
    uint8_t bound_gen = 0; // bits 0..1 = TTBound, bits 2..7 = generation

    TTBound bound() const { return static_cast<TTBound>(bound_gen & 0x03U); }
    uint8_t generation() const { return static_cast<uint8_t>(bound_gen >> 2); }
    Move move() const { return Move(move_raw); }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry should be 16 bytes");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64);

    void resize(size_t mb);
    void clear();
    void new_search();

    // Probe TT for `key`. Returns pointer to matching entry or nullptr on miss.
    const TTEntry* probe(Key key) const;

    // Store entry with depth-preferred + age-aware replacement policy.
    void store(Key key, Move best_move, Score score, int depth, TTBound bound);

    // Estimate occupancy permille (0..1000) for USI `info hashfull`.
    int hashfull() const;

    size_t size() const { return entries_.size(); }

private:
    std::vector<TTEntry> entries_;
    size_t mask_ = 0;
    uint8_t generation_ = 1;
};

} // namespace shogi
