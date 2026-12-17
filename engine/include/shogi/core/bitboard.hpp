#pragma once

#include "shogi/core/types.hpp"

#include <bit>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __BMI2__
#include <immintrin.h>
#endif

namespace shogi {

// 128-bit Bitboard representing the 81 squares of a Shogi board.
// Layout:
//   p[0]: FILE_1 .. FILE_7 (squares 0..62, bits 0..62; bit 63 is always 0)
//   p[1]: FILE_8 .. FILE_9 (squares 63..80, bits 0..17; bits 18..63 are always 0)
struct alignas(16) Bitboard {
    static constexpr uint64_t ALL_MASK_P0 = (1ULL << 63) - 1ULL;
    static constexpr uint64_t ALL_MASK_P1 = (1ULL << 18) - 1ULL;

    uint64_t p[2];

    constexpr Bitboard() : p{0, 0} {}
    constexpr Bitboard(uint64_t p0, uint64_t p1) : p{p0, p1} {}

    static constexpr Bitboard all() { return Bitboard(ALL_MASK_P0, ALL_MASK_P1); }
    static constexpr Bitboard empty() { return Bitboard(0, 0); }

    constexpr bool any() const { return (p[0] | p[1]) != 0; }
    constexpr bool none() const { return (p[0] | p[1]) == 0; }
    constexpr explicit operator bool() const { return any(); }

    constexpr int popcount() const {
        return std::popcount(p[0]) + std::popcount(p[1]);
    }

    constexpr bool more_than_one() const {
        return (p[0] && p[1]) || (p[0] & (p[0] - 1)) || (p[1] & (p[1] - 1));
    }

    // Extract and clear the least significant set square. Precondition: any() == true.
    constexpr Square pop_lsb() {
        if (p[0]) {
            const int idx = std::countr_zero(p[0]);
            p[0] &= p[0] - 1;
            return static_cast<Square>(idx);
        }
        const int idx = std::countr_zero(p[1]);
        p[1] &= p[1] - 1;
        return static_cast<Square>(idx + 63);
    }

    constexpr Square lsb() const {
        if (p[0]) {
            return static_cast<Square>(std::countr_zero(p[0]));
        }
        return static_cast<Square>(std::countr_zero(p[1]) + 63);
    }

    constexpr bool test(Square sq) const {
        const uint8_t s = static_cast<uint8_t>(sq);
        return s < 63 ? ((p[0] >> s) & 1ULL) != 0 : ((p[1] >> (s - 63)) & 1ULL) != 0;
    }

    constexpr void set(Square sq) {
        const uint8_t s = static_cast<uint8_t>(sq);
        if (s < 63) p[0] |= (1ULL << s);
        else p[1] |= (1ULL << (s - 63));
    }

    constexpr void reset(Square sq) {
        const uint8_t s = static_cast<uint8_t>(sq);
        if (s < 63) p[0] &= ~(1ULL << s);
        else p[1] &= ~(1ULL << (s - 63));
    }

    constexpr void flip(Square sq) {
        const uint8_t s = static_cast<uint8_t>(sq);
        if (s < 63) p[0] ^= (1ULL << s);
        else p[1] ^= (1ULL << (s - 63));
    }

    constexpr Bitboard operator~() const {
        return Bitboard((~p[0]) & ALL_MASK_P0, (~p[1]) & ALL_MASK_P1);
    }

    constexpr Bitboard operator&(const Bitboard& rhs) const {
        return Bitboard(p[0] & rhs.p[0], p[1] & rhs.p[1]);
    }
    constexpr Bitboard operator|(const Bitboard& rhs) const {
        return Bitboard(p[0] | rhs.p[0], p[1] | rhs.p[1]);
    }
    constexpr Bitboard operator^(const Bitboard& rhs) const {
        return Bitboard(p[0] ^ rhs.p[0], p[1] ^ rhs.p[1]);
    }

    constexpr Bitboard& operator&=(const Bitboard& rhs) {
        p[0] &= rhs.p[0];
        p[1] &= rhs.p[1];
        return *this;
    }
    constexpr Bitboard& operator|=(const Bitboard& rhs) {
        p[0] |= rhs.p[0];
        p[1] |= rhs.p[1];
        return *this;
    }
    constexpr Bitboard& operator^=(const Bitboard& rhs) {
        p[0] ^= rhs.p[0];
        p[1] ^= rhs.p[1];
        return *this;
    }

    constexpr bool operator==(const Bitboard& rhs) const {
        return p[0] == rhs.p[0] && p[1] == rhs.p[1];
    }
    constexpr bool operator!=(const Bitboard& rhs) const {
        return !(*this == rhs);
    }

    std::string to_string() const;
};

inline uint64_t pext64(uint64_t val, uint64_t mask) {
#ifdef __BMI2__
    return _pext_u64(val, mask);
#else
    uint64_t res = 0;
    uint64_t bb = 1;
    while (mask) {
        const uint64_t lsb = mask & (~mask + 1ULL);
        if (val & lsb) {
            res |= bb;
        }
        mask ^= lsb;
        bb <<= 1;
    }
    return res;
#endif
}

namespace bb {

// Precomputed constant bitboards
extern Bitboard SQUARE_BB[SQ_NB];
extern Bitboard FILE_BB[FILE_NB];
extern Bitboard RANK_BB[RANK_NB];
extern Bitboard PROMOTION_ZONE_BB[COLOR_NB];
extern Bitboard BETWEEN_BB[SQ_NB][SQ_NB];
extern Bitboard LINE_BB[SQ_NB][SQ_NB];

// Step piece attack tables
extern Bitboard PAWN_ATTACKS[COLOR_NB][SQ_NB];
extern Bitboard KNIGHT_ATTACKS[COLOR_NB][SQ_NB];
extern Bitboard SILVER_ATTACKS[COLOR_NB][SQ_NB];
extern Bitboard GOLD_ATTACKS[COLOR_NB][SQ_NB];
extern Bitboard KING_ATTACKS[SQ_NB];

// Sliding attack lookup tables
extern Bitboard FILE_ATTACKS[SQ_NB][128];
extern Bitboard LANCE_FORWARD_MASK[COLOR_NB][SQ_NB];

extern Bitboard RANK_MASK[RANK_NB];
extern uint64_t RANK_MERGED_MASK[RANK_NB];
extern Bitboard RANK_ATTACKS[SQ_NB][128];

extern Bitboard BISHOP_MASK[SQ_NB];
extern uint64_t BISHOP_MERGED_MASK[SQ_NB];
extern uint32_t BISHOP_OFFSET[SQ_NB];
extern std::vector<Bitboard> BISHOP_ATTACKS;

// Must be called once before using attack tables (safe to call multiple times)
void init();

inline Bitboard square_bb(Square sq) { return SQUARE_BB[sq]; }
inline Bitboard file_bb(File f) { return FILE_BB[f]; }
inline Bitboard rank_bb(Rank r) { return RANK_BB[r]; }
inline Bitboard promotion_zone_bb(Color c) { return PROMOTION_ZONE_BB[c]; }
inline Bitboard between_bb(Square s1, Square s2) { return BETWEEN_BB[s1][s2]; }
inline Bitboard line_bb(Square s1, Square s2) { return LINE_BB[s1][s2]; }

inline Bitboard pawn_attacks(Color c, Square sq) { return PAWN_ATTACKS[c][sq]; }
inline Bitboard knight_attacks(Color c, Square sq) { return KNIGHT_ATTACKS[c][sq]; }
inline Bitboard silver_attacks(Color c, Square sq) { return SILVER_ATTACKS[c][sq]; }
inline Bitboard gold_attacks(Color c, Square sq) { return GOLD_ATTACKS[c][sq]; }
inline Bitboard king_attacks(Square sq) { return KING_ATTACKS[sq]; }

inline Bitboard file_attacks(Square sq, const Bitboard& occ) {
    const File f = file_of(sq);
    uint64_t idx;
    if (f <= FILE_7) {
        idx = (occ.p[0] >> (static_cast<uint8_t>(f) * 9U + 1U)) & 0x7FULL;
    } else {
        idx = (occ.p[1] >> (static_cast<uint8_t>(f - FILE_8) * 9U + 1U)) & 0x7FULL;
    }
    return FILE_ATTACKS[sq][idx];
}

inline Bitboard rank_attacks(Square sq, const Bitboard& occ) {
    const Rank r = rank_of(sq);
    const Bitboard& mask = RANK_MASK[r];
    const uint64_t o = (occ.p[0] & mask.p[0]) | (occ.p[1] & mask.p[1]);
    const uint64_t idx = pext64(o, RANK_MERGED_MASK[r]);
    return RANK_ATTACKS[sq][idx];
}

inline Bitboard lance_attacks(Color c, Square sq, const Bitboard& occ) {
    return file_attacks(sq, occ) & LANCE_FORWARD_MASK[c][sq];
}

inline Bitboard rook_attacks(Square sq, const Bitboard& occ) {
    return file_attacks(sq, occ) | rank_attacks(sq, occ);
}

inline Bitboard bishop_attacks(Square sq, const Bitboard& occ) {
    const Bitboard& mask = BISHOP_MASK[sq];
    const uint64_t o = (occ.p[0] & mask.p[0]) | (occ.p[1] & mask.p[1]);
    const uint64_t idx = pext64(o, BISHOP_MERGED_MASK[sq]);
    return BISHOP_ATTACKS[BISHOP_OFFSET[sq] + idx];
}

inline Bitboard horse_attacks(Square sq, const Bitboard& occ) {
    return bishop_attacks(sq, occ) | KING_ATTACKS[sq];
}

inline Bitboard dragon_attacks(Square sq, const Bitboard& occ) {
    return rook_attacks(sq, occ) | KING_ATTACKS[sq];
}

// Generic piece attacks
inline Bitboard piece_attacks(Color c, PieceType pt, Square sq, const Bitboard& occ) {
    switch (pt) {
        case PAWN:       return pawn_attacks(c, sq);
        case LANCE:      return lance_attacks(c, sq, occ);
        case KNIGHT:     return knight_attacks(c, sq);
        case SILVER:     return silver_attacks(c, sq);
        case BISHOP:     return bishop_attacks(sq, occ);
        case ROOK:       return rook_attacks(sq, occ);
        case GOLD:
        case PRO_PAWN:
        case PRO_LANCE:
        case PRO_KNIGHT:
        case PRO_SILVER: return gold_attacks(c, sq);
        case KING:       return king_attacks(sq);
        case HORSE:      return horse_attacks(sq, occ);
        case DRAGON:     return dragon_attacks(sq, occ);
        default:         return Bitboard::empty();
    }
}

// Check if three squares are aligned on a file, rank, or diagonal
inline bool aligned(Square s1, Square s2, Square s3) {
    return LINE_BB[s1][s2].test(s3);
}

} // namespace bb
} // namespace shogi
