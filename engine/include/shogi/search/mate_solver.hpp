#pragma once

#include "shogi/core/position.hpp"
#include "shogi/core/types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

// Fast exact 1-or-3-ply checkmate detector (zero false positives).
// When `exact_ply3` is false, ply-3 uses fast contact find_mate_in_1 (ideal inside alpha-beta).
// When `exact_ply3` is true, ply-3 also verifies non-contact/discovered 1-ply mates.
Move find_mate_in_3(Position& pos, bool exact_ply3 = false);

enum class MateStatus {
    PROVEN,
    DISPROVEN,
    UNKNOWN
};

struct MateResult {
    MateStatus status = MateStatus::UNKNOWN;
    std::vector<Move> pv;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
};

// Depth-First Proof-Number (df-pn) checkmate solver for Shogi.
// Features:
//   - 2-way 128-bit key (board_key + hand_key) hash table with O(1) generation clear
//   - Fast 1-ply mate acceleration at OR-nodes
//   - Path-aware cycle & perpetual-check (連続王手の千日手) handling with GHI protection
//   - Zero false positives: any PROVEN result is a forced legal checkmate
class DfpnSolver {
public:
    static constexpr uint32_t DFPN_INF = 100000000U;
    static constexpr int MAX_DFPN_PLY = 64;

    explicit DfpnSolver(size_t tt_entries_pow2 = 16);

    void resize_tt(size_t tt_entries_pow2);
    void clear();

    // Solve for forced checkmate from `pos` (attacker = pos.side_to_move()).
    // Restores `pos` to its exact original state upon return.
    MateResult solve(Position& pos,
                     uint64_t max_nodes,
                     int64_t max_time_ms,
                     const std::atomic<bool>& stop_flag,
                     int max_ply = 31);

private:
    using Clock = std::chrono::steady_clock;

    struct DfpnEntry {
        uint64_t board_key = 0;
        uint64_t hand_key = 0;
        uint32_t pn = 1;
        uint32_t dn = 1;
        uint32_t move_raw = 0;
        uint16_t gen = 0;
        uint8_t  is_or = 0;
        uint8_t  pad = 0;
    };
    static_assert(sizeof(DfpnEntry) == 32, "DfpnEntry must be 32 bytes");

    struct MidResult {
        uint32_t pn = 1;
        uint32_t dn = 1;
        bool had_cycle = false;
    };

    static inline uint32_t add_sat(uint32_t a, uint32_t b) {
        const uint32_t s = a + b;
        return (s >= DFPN_INF || s < a) ? DFPN_INF : s;
    }

    bool tt_probe(uint64_t bkey, uint64_t hkey, uint8_t is_or, DfpnEntry& out) const;
    void tt_store(uint64_t bkey, uint64_t hkey, uint8_t is_or,
                  uint32_t pn, uint32_t dn, Move best_move);

    bool should_abort();
    MidResult mid(Position& pos, int ply, uint32_t th_pn, uint32_t th_dn, bool is_or);
    void extract_pv(Position& pos, std::vector<Move>& pv, int max_ply);

    std::vector<DfpnEntry> table_;
    size_t tt_mask_ = 0;
    uint16_t gen_ = 1;

    std::array<uint64_t, MAX_DFPN_PLY> path_keys_{};
    Move root_best_move_ = Move::none();

    uint64_t nodes_ = 0;
    uint64_t max_nodes_ = 0;
    int64_t max_time_ms_ = 0;
    int max_ply_ = 31;
    Clock::time_point start_time_;
    const std::atomic<bool>* stop_flag_ = nullptr;
    bool aborted_ = false;
    bool hit_depth_limit_ = false;
};

} // namespace shogi
