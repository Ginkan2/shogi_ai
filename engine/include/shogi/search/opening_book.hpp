#pragma once

#include "shogi/core/position.hpp"
#include "shogi/core/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shogi {

struct BookEntry {
    std::string usi_move;
    uint32_t weight = 1;
    uint32_t count = 1;
    int16_t score_cp = 0;
};

struct BookProbeResult {
    Move move = Move::none();
    int16_t score_cp = 0;
    uint32_t weight = 0;
    uint32_t count = 0;
};

// Lightweight SFEN-keyed opening book (SHOGIBOOK1 text format, ignores move counter for transpositions).
class OpeningBook {
public:
    bool load(const std::string& path);
    void clear();

    bool empty() const { return entries_.empty(); }
    size_t position_count() const { return entries_.size(); }
    size_t move_count() const { return total_moves_; }

    // Probe canonical 3-field SFEN (board, stm, hands). Verifies legality against `pos`.
    BookProbeResult probe(const Position& pos,
                          bool deterministic = true,
                          uint64_t rng_seed = 0) const;

    static std::string canonical_sfen_key(const Position& pos);

private:
    std::unordered_map<std::string, std::vector<BookEntry>> entries_;
    size_t total_moves_ = 0;
};

} // namespace shogi
