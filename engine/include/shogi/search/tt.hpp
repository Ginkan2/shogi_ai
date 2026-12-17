#pragma once

#include "shogi/core/types.hpp"

#include <atomic>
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

// Snapshot returned by value from lockless probe (safe against concurrent overwrites)
struct TTEntry {
    Key key = 0;
    uint32_t move_raw = 0;
    int16_t score = 0;
    int8_t depth = 0;
    uint8_t bound_gen = 0;

    TTBound bound() const { return static_cast<TTBound>(bound_gen & 0x03U); }
    uint8_t generation() const { return static_cast<uint8_t>(bound_gen >> 2); }
    Move move() const { return Move(move_raw); }
};

// Lockless 16-byte atomic TT slot using XOR verification (key_xor = key ^ data)
struct AtomicTTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> data{0};

    static uint64_t pack_data(uint32_t move_raw, int16_t score, int8_t depth, uint8_t bound_gen) {
        return static_cast<uint64_t>(move_raw)
             | (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 32)
             | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48)
             | (static_cast<uint64_t>(bound_gen) << 56);
    }

    static TTEntry unpack(Key key, uint64_t d) {
        TTEntry e;
        e.key = key;
        e.move_raw = static_cast<uint32_t>(d & 0xFFFFFFFFULL);
        e.score = static_cast<int16_t>((d >> 32) & 0xFFFFULL);
        e.depth = static_cast<int8_t>((d >> 48) & 0xFFULL);
        e.bound_gen = static_cast<uint8_t>((d >> 56) & 0xFFULL);
        return e;
    }
};

static_assert(sizeof(AtomicTTEntry) == 16, "AtomicTTEntry must be 16 bytes");

// 4-way set-associative cluster fitting into a single 64-byte CPU cache line
struct alignas(64) TTCluster {
    static constexpr size_t WAYS = 4;
    AtomicTTEntry entries[WAYS];
};

static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes (1 cache line)");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 64);

    void resize(size_t mb);
    void clear();
    void new_search();

    // Thread-safe lockless probe. Copies consistent snapshot into `out` and returns true on hit.
    bool probe(Key key, TTEntry& out) const;

    // Thread-safe lockless store with age + depth-preferred replacement.
    void store(Key key, Move best_move, Score score, int depth, TTBound bound);

    // Estimate occupancy permille (0..1000) for USI `info hashfull`.
    int hashfull() const;

    size_t entry_count() const { return clusters_.size() * TTCluster::WAYS; }

private:
    std::vector<TTCluster> clusters_;
    size_t mask_ = 0;
    uint8_t generation_ = 1;
};

} // namespace shogi
