#include "shogi/core/zobrist.hpp"

#include <mutex>

namespace shogi {
namespace zobrist {

Key BOARD_KEY[PIECE_NB][SQ_NB];
Key HAND_KEY[COLOR_NB][PIECE_HAND_NB][19];

namespace {

// Deterministic SplitMix64 PRNG for reproducible Zobrist keys across platforms
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}
    uint64_t next() {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
private:
    uint64_t state_;
};

void init_impl() {
    SplitMix64 rng(0x5A061A120261218ULL);

    for (int pc = 0; pc < PIECE_NB; ++pc) {
        for (int sq = 0; sq < SQ_NB; ++sq) {
            BOARD_KEY[pc][sq] = (pc == NO_PIECE) ? 0ULL : (rng.next() & ~SIDE_KEY);
        }
    }

    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = 0; pt < PIECE_HAND_NB; ++pt) {
            HAND_KEY[c][pt][0] = 0ULL;
            for (int n = 1; n < 19; ++n) {
                HAND_KEY[c][pt][n] = (pt == NO_PIECE_TYPE) ? 0ULL : (rng.next() & ~SIDE_KEY);
            }
        }
    }
}

} // namespace

void init() {
    static std::once_flag flag;
    std::call_once(flag, init_impl);
}

} // namespace zobrist
} // namespace shogi
