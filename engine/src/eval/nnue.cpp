#include "shogi/eval/nnue.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/core/zobrist.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__AVX2__) || defined(__AVXVNNI__)
#include <immintrin.h>
#endif

namespace shogi {

namespace {

constexpr char NNUE_MAGIC_V3[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '3'};
constexpr char NNUE_MAGIC_V4[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '4'};
constexpr char NNUE_MAGIC_V5[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '5'};
constexpr char NNUE_MAGIC_V6[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '6'};

constexpr int HAND_OFFSET[PIECE_HAND_NB] = {0, 0, 18, 22, 26, 30, 32, 34};
constexpr int HAND_MAX[PIECE_HAND_NB]    = {0, 18, 4, 4, 4, 2, 2, 4};

// Maps PieceType (1..14) -> merged HalfKP non-king slot [0..8], or -1 for KING (SHOGINN4).
constexpr int HKP_PIECE_SLOT[PIECE_TYPE_NB] = {
    -1, // NO_PIECE_TYPE
     0, // PAWN
     1, // LANCE
     2, // KNIGHT
     3, // SILVER
     5, // BISHOP
     6, // ROOK
     4, // GOLD
    -1, // KING (handled separately: own king = bucket, enemy king = plane 18)
     4, // PRO_PAWN
     4, // PRO_LANCE
     4, // PRO_KNIGHT
     4, // PRO_SILVER
     7, // HORSE
     8, // DRAGON
};

// Maps PieceType (1..14) -> endgame-sharpened slot [0..10], or -1 for KING (SHOGINN5).
// Separates Gold (4), Tokin/+P (5), and promoted minor pieces +L/+N/+S (6) because
// capturing a Gold hands the opponent a Gold while capturing a Tokin hands only a Pawn!
constexpr int V5_PIECE_SLOT[PIECE_TYPE_NB] = {
    -1, // NO_PIECE_TYPE
     0, // PAWN
     1, // LANCE
     2, // KNIGHT
     3, // SILVER
     7, // BISHOP
     8, // ROOK
     4, // GOLD
    -1, // KING (handled separately: own king = bucket, enemy king = plane 22)
     5, // PRO_PAWN (Tokin)
     6, // PRO_LANCE
     6, // PRO_KNIGHT
     6, // PRO_SILVER
     9, // HORSE
    10, // DRAGON
};

inline Square orient_square(Color perspective, Square sq) {
    return (perspective == BLACK) ? sq : static_cast<Square>(SQ_NB - 1 - static_cast<int>(sq));
}

inline Key piece_only_key(const Position& pos) {
    return pos.key() & ~zobrist::SIDE_KEY;
}

template <int N>
inline void matvec4_u8_i8(const uint8_t* a,
                          const int8_t* w0, const int8_t* w1,
                          const int8_t* w2, const int8_t* w3,
                          int32_t out[4]) {
    static_assert(N % 32 == 0, "N must be a multiple of 32");
#if defined(__AVXVNNI__)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    for (int i = 0; i < N; i += 32) {
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        acc0 = _mm256_dpbusd_epi32(acc0, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i)));
        acc1 = _mm256_dpbusd_epi32(acc1, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i)));
        acc2 = _mm256_dpbusd_epi32(acc2, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i)));
        acc3 = _mm256_dpbusd_epi32(acc3, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i)));
    }
    __m256i s01 = _mm256_hadd_epi32(acc0, acc1);
    __m256i s23 = _mm256_hadd_epi32(acc2, acc3);
    __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    __m128i lo = _mm256_castsi256_si128(s0123);
    __m128i hi = _mm256_extracti128_si256(s0123, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), sum);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    for (int i = 0; i < N; i += 32) {
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(
            _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i))), ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(
            _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i))), ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(
            _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i))), ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(
            _mm256_maddubs_epi16(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i))), ones));
    }
    __m256i s01 = _mm256_hadd_epi32(acc0, acc1);
    __m256i s23 = _mm256_hadd_epi32(acc2, acc3);
    __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    __m128i lo = _mm256_castsi256_si128(s0123);
    __m128i hi = _mm256_extracti128_si256(s0123, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), sum);
#else
    const int8_t* ws[4] = {w0, w1, w2, w3};
    for (int r = 0; r < 4; ++r) {
        int32_t sum = 0;
        for (int i = 0; i < N; ++i) sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(ws[r][i]);
        out[r] = sum;
    }
#endif
}

inline void copy_sub1_add1(int16_t* dst, const int16_t* src,
                           const int16_t* w_sub, const int16_t* w_add, int width) {
#ifdef __AVX2__
    for (int i = 0; i < width; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add + i + 16)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    }
#else
    for (int i = 0; i < width; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - w_sub[i] + w_add[i]);
    }
#endif
}

inline void copy_sub2_add2(int16_t* dst, const int16_t* src,
                           const int16_t* ws0, const int16_t* ws1,
                           const int16_t* wa0, const int16_t* wa1, int width) {
#ifdef __AVX2__
    for (int i = 0; i < width; i += 32) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws0 + i + 16)));
        v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + i)));
        v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ws1 + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa0 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa0 + i + 16)));
        v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa1 + i)));
        v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wa1 + i + 16)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), v1);
    }
#else
    for (int i = 0; i < width; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - ws0[i] - ws1[i] + wa0[i] + wa1[i]);
    }
#endif
}

inline int v5_phase_bucket_from_progress(int progress) {
    // 4 well-populated quantile-balanced Shogi phases:
    //   0: Opening (0..2), 1: Early Midgame (3..5), 2: Midgame Combat (6..9), 3: Endgame (10+)
    if (progress <= 2) return 0;
    if (progress <= 5) return 1;
    if (progress <= 9) return 2;
    return 3;
}

int compute_phase_progress(const Position& pos) {
    int progress = 0;
    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            progress += static_cast<int>(h.count(static_cast<PieceType>(pt_i)));
        }
        const Bitboard promoted = pos.pieces(c, PRO_PAWN) | pos.pieces(c, PRO_LANCE)
                                | pos.pieces(c, PRO_KNIGHT) | pos.pieces(c, PRO_SILVER)
                                | pos.pieces(c, HORSE) | pos.pieces(c, DRAGON);
        progress += promoted.popcount();
    }
    return progress;
}

Score compute_material_black(const Position& pos) {
    static const MaterialEvaluator base_material;
    const Score stm_mat = base_material.evaluate(pos);
    return (pos.side_to_move() == BLACK) ? stm_mat : -stm_mat;
}

} // namespace

NnueNetwork::NnueNetwork(uint32_t ver) {
    init_zero(ver);
}

void NnueNetwork::init_zero(uint32_t ver) {
    version = (ver == 3) ? 3 : ((ver == 4) ? 4 : ((ver == 5) ? 5 : 6));
    if (version == 3) {
        h1 = V3_H1;
        num_buckets = V3_BUCKETS;
        base_dim = V3_BASE_DIM;
        num_out_buckets = 1;
    } else if (version == 4) {
        h1 = V4_H1;
        num_buckets = V4_BUCKETS;
        base_dim = V4_BASE_DIM;
        num_out_buckets = 1;
    } else if (version == 5) {
        h1 = V5_H1;
        num_buckets = V5_BUCKETS;
        base_dim = V5_BASE_DIM;
        num_out_buckets = V5_OUT_BUCKETS;
    } else {
        h1 = V6_H1;
        num_buckets = V6_BUCKETS;
        base_dim = V6_BASE_DIM;
        num_out_buckets = V6_OUT_BUCKETS;
    }

    ft_weights.assign(static_cast<size_t>(num_buckets) * base_dim * h1, 0);
    ft_bias.fill(0);
    heads.assign(static_cast<size_t>(num_out_buckets), OutputHead{});
    loaded = false;
}

// ============================================================================
// SHOGINN5 (Endgame-Sharpened HalfKP + 8 Phase Heads) Feature Indexing
// ============================================================================

int NnueNetwork::v5_phase_bucket(const Position& pos) {
    return v5_phase_bucket_from_progress(compute_phase_progress(pos));
}

int NnueNetwork::v5_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq) {
    const int sq_idx = static_cast<int>(orient_square(perspective, sq));
    if (pt == KING) {
        if (piece_color == perspective) return -1; // Own king is encoded in the 81-square bucket
        return 22 * SQ_NB + sq_idx;                // Enemy king plane (1782..1862)
    }
    const int rel_color = (piece_color == perspective) ? 0 : 1;
    const int slot = V5_PIECE_SLOT[pt];
    return (rel_color * 11 + slot) * SQ_NB + sq_idx;
}

int NnueNetwork::v5_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based) {
    const int rel_color = (hand_color == perspective) ? 0 : 1;
    const int clamped = std::clamp(count_1based, 1, HAND_MAX[pt]);
    return V5_BOARD_FEATS + rel_color * HAND_FEATS_PER_SIDE + HAND_OFFSET[pt] + (clamped - 1);
}

int NnueNetwork::extract_v5_base_features(const Position& pos, Color perspective, int* out_buf) {
    int n = 0;
    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            if (pt == KING && c == perspective) continue;
            Bitboard bb = pos.pieces(c, pt);
            while (bb.any()) {
                out_buf[n++] = v5_board_feature(perspective, c, pt, bb.pop_lsb());
            }
        }
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            const int cnt = std::min<int>(static_cast<int>(h.count(pt)), HAND_MAX[pt]);
            for (int k = 1; k <= cnt; ++k) {
                out_buf[n++] = v5_hand_feature(perspective, c, pt, k);
            }
        }
    }
    return n;
}

int NnueNetwork::extract_v5_features(const Position& pos, Color perspective, int* out_buf) {
    const int n = extract_v5_base_features(pos, perspective, out_buf);
    const int offset = hkp_king_bucket(perspective, pos.king_square(perspective)) * V5_BASE_DIM;
    for (int i = 0; i < n; ++i) {
        out_buf[i] += offset;
    }
    return n;
}

// ============================================================================
// SHOGINN4 (HalfKP + Enemy King) Feature Indexing
// ============================================================================

int NnueNetwork::hkp_king_bucket(Color perspective, Square king_sq) {
    if (king_sq == SQ_NONE) return static_cast<int>(SQ_59);
    return static_cast<int>(orient_square(perspective, king_sq));
}

int NnueNetwork::hkp_region_bucket(int king_bucket_0_80) {
    const Square osq = static_cast<Square>(std::clamp(king_bucket_0_80, 0, SQ_NB - 1));
    const int bf = static_cast<int>(file_of(osq)) / 3;
    const int br = static_cast<int>(rank_of(osq)) / 3;
    return br * 3 + bf; // 0..8
}

int NnueNetwork::hkp_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq) {
    const int sq_idx = static_cast<int>(orient_square(perspective, sq));
    if (pt == KING) {
        if (piece_color == perspective) return -1; // Own king is encoded in the 81-square bucket
        return 18 * SQ_NB + sq_idx;                // Enemy king plane (1458..1538)
    }
    const int rel_color = (piece_color == perspective) ? 0 : 1;
    const int slot = HKP_PIECE_SLOT[pt];
    return (rel_color * 9 + slot) * SQ_NB + sq_idx;
}

int NnueNetwork::hkp_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based) {
    const int rel_color = (hand_color == perspective) ? 0 : 1;
    const int clamped = std::clamp(count_1based, 1, HAND_MAX[pt]);
    return V4_BOARD_FEATS + rel_color * HAND_FEATS_PER_SIDE + HAND_OFFSET[pt] + (clamped - 1);
}

int NnueNetwork::extract_hkp_base_features(const Position& pos, Color perspective, int* out_buf) {
    int n = 0;
    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            if (pt == KING && c == perspective) continue;
            Bitboard bb = pos.pieces(c, pt);
            while (bb.any()) {
                out_buf[n++] = hkp_board_feature(perspective, c, pt, bb.pop_lsb());
            }
        }
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            const int cnt = std::min<int>(static_cast<int>(h.count(pt)), HAND_MAX[pt]);
            for (int k = 1; k <= cnt; ++k) {
                out_buf[n++] = hkp_hand_feature(perspective, c, pt, k);
            }
        }
    }
    return n;
}

int NnueNetwork::extract_hkp_features(const Position& pos, Color perspective, int* out_buf) {
    const int n = extract_hkp_base_features(pos, perspective, out_buf);
    const int offset = hkp_king_bucket(perspective, pos.king_square(perspective)) * V4_BASE_DIM;
    for (int i = 0; i < n; ++i) {
        out_buf[i] += offset;
    }
    return n;
}

// ============================================================================
// SHOGINN3 (Legacy 3x3 King-Bucketed) Feature Indexing
// ============================================================================

int NnueNetwork::v3_king_bucket(Color perspective, Square king_sq) {
    if (king_sq == SQ_NONE) return 7;
    const Square osq = orient_square(perspective, king_sq);
    const int bf = static_cast<int>(file_of(osq)) / 3;
    const int br = static_cast<int>(rank_of(osq)) / 3;
    return br * 3 + bf;
}

int NnueNetwork::v3_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq) {
    const int rel_color = (piece_color == perspective) ? 0 : 1;
    const int pt_idx = static_cast<int>(pt) - 1;
    const int sq_idx = static_cast<int>(orient_square(perspective, sq));
    return (rel_color * 14 + pt_idx) * SQ_NB + sq_idx;
}

int NnueNetwork::v3_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based) {
    const int rel_color = (hand_color == perspective) ? 0 : 1;
    const int clamped = std::clamp(count_1based, 1, HAND_MAX[pt]);
    return V3_BOARD_FEATS + rel_color * HAND_FEATS_PER_SIDE + HAND_OFFSET[pt] + (clamped - 1);
}

int NnueNetwork::extract_v3_features(const Position& pos, Color perspective, int* out_buf) {
    int n = 0;
    const int offset = v3_king_bucket(perspective, pos.king_square(perspective)) * V3_BASE_DIM;
    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            Bitboard bb = pos.pieces(c, pt);
            while (bb.any()) {
                out_buf[n++] = offset + v3_board_feature(perspective, c, pt, bb.pop_lsb());
            }
        }
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            const int cnt = std::min<int>(static_cast<int>(h.count(pt)), HAND_MAX[pt]);
            for (int k = 1; k <= cnt; ++k) {
                out_buf[n++] = offset + v3_hand_feature(perspective, c, pt, k);
            }
        }
    }
    return n;
}

// ============================================================================
// Binary Serialization (SHOGINN3 + SHOGINN4 + SHOGINN5)
// ============================================================================

bool NnueNetwork::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs || heads.empty()) return false;

    if (version == 3) {
        const uint32_t ver = 3;
        const uint32_t buckets = V3_BUCKETS;
        const uint32_t bdim = V3_BASE_DIM;
        const uint32_t w_h1 = V3_H1;
        const uint32_t w_h2 = H2;
        const OutputHead& hd = heads[0];

        ofs.write(NNUE_MAGIC_V3, sizeof(NNUE_MAGIC_V3));
        ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
        ofs.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
        ofs.write(reinterpret_cast<const char*>(&bdim), sizeof(bdim));
        ofs.write(reinterpret_cast<const char*>(&w_h1), sizeof(w_h1));
        ofs.write(reinterpret_cast<const char*>(&w_h2), sizeof(w_h2));

        ofs.write(reinterpret_cast<const char*>(ft_weights.data()),
                  static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(ft_bias.data()),
                  static_cast<std::streamsize>(V3_H1 * sizeof(int16_t)));
        for (int i = 0; i < H2; ++i) {
            ofs.write(reinterpret_cast<const char*>(hd.l1_weights[i].data()),
                      static_cast<std::streamsize>(2 * V3_H1 * sizeof(int8_t)));
        }
        ofs.write(reinterpret_cast<const char*>(hd.l1_bias.data()),
                  static_cast<std::streamsize>(H2 * sizeof(int32_t)));
        ofs.write(reinterpret_cast<const char*>(hd.l2_weights.data()),
                  static_cast<std::streamsize>(H2 * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(&hd.l2_bias), sizeof(hd.l2_bias));
        return ofs.good();
    }

    if (version == 4) {
        // SHOGINN4 (HalfKP 256x2 -> 32 -> 32 -> 1)
        const uint32_t ver = 4;
        const uint32_t buckets = V4_BUCKETS;
        const uint32_t bdim = V4_BASE_DIM;
        const uint32_t w_h1 = V4_H1;
        const uint32_t w_h2 = H2;
        const uint32_t w_h3 = H3;
        const OutputHead& hd = heads[0];

        ofs.write(NNUE_MAGIC_V4, sizeof(NNUE_MAGIC_V4));
        ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
        ofs.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
        ofs.write(reinterpret_cast<const char*>(&bdim), sizeof(bdim));
        ofs.write(reinterpret_cast<const char*>(&w_h1), sizeof(w_h1));
        ofs.write(reinterpret_cast<const char*>(&w_h2), sizeof(w_h2));
        ofs.write(reinterpret_cast<const char*>(&w_h3), sizeof(w_h3));

        ofs.write(reinterpret_cast<const char*>(ft_weights.data()),
                  static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(ft_bias.data()),
                  static_cast<std::streamsize>(V4_H1 * sizeof(int16_t)));
        for (int i = 0; i < H2; ++i) {
            ofs.write(reinterpret_cast<const char*>(hd.l1_weights[i].data()),
                      static_cast<std::streamsize>(2 * V4_H1 * sizeof(int8_t)));
        }
        ofs.write(reinterpret_cast<const char*>(hd.l1_bias.data()),
                  static_cast<std::streamsize>(H2 * sizeof(int32_t)));
        for (int i = 0; i < H3; ++i) {
            ofs.write(reinterpret_cast<const char*>(hd.l2_weights_hidden[i].data()),
                      static_cast<std::streamsize>(H2 * sizeof(int8_t)));
        }
        ofs.write(reinterpret_cast<const char*>(hd.l2_bias_hidden.data()),
                  static_cast<std::streamsize>(H3 * sizeof(int32_t)));
        ofs.write(reinterpret_cast<const char*>(hd.l2_weights.data()),
                  static_cast<std::streamsize>(H3 * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(&hd.l2_bias), sizeof(hd.l2_bias));
        return ofs.good();
    }

    // SHOGINN5 (256x2 CReLU) / SHOGINN6 (384x2 SCReLU) + 4 phase output heads
    const uint32_t ver = (version == 5) ? 5 : 6;
    const uint32_t out_b = (ver == 5) ? V5_OUT_BUCKETS : V6_OUT_BUCKETS;
    const uint32_t w_h1 = (ver == 5) ? V5_H1 : V6_H1;
    if (heads.size() != out_b) return false;
    const uint32_t buckets = V5_BUCKETS;
    const uint32_t bdim = V5_BASE_DIM;
    const uint32_t w_h2 = H2;
    const uint32_t w_h3 = H3;

    ofs.write((ver == 5) ? NNUE_MAGIC_V5 : NNUE_MAGIC_V6, 8);
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
    ofs.write(reinterpret_cast<const char*>(&bdim), sizeof(bdim));
    ofs.write(reinterpret_cast<const char*>(&w_h1), sizeof(w_h1));
    ofs.write(reinterpret_cast<const char*>(&w_h2), sizeof(w_h2));
    ofs.write(reinterpret_cast<const char*>(&w_h3), sizeof(w_h3));
    ofs.write(reinterpret_cast<const char*>(&out_b), sizeof(out_b));

    ofs.write(reinterpret_cast<const char*>(ft_weights.data()),
              static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
    ofs.write(reinterpret_cast<const char*>(ft_bias.data()),
              static_cast<std::streamsize>(w_h1 * sizeof(int16_t)));
    for (uint32_t b = 0; b < out_b; ++b) {
        const OutputHead& hd = heads[static_cast<size_t>(b)];
        for (int i = 0; i < H2; ++i) {
            ofs.write(reinterpret_cast<const char*>(hd.l1_weights[i].data()),
                      static_cast<std::streamsize>(2 * w_h1 * sizeof(int8_t)));
        }
        ofs.write(reinterpret_cast<const char*>(hd.l1_bias.data()),
                  static_cast<std::streamsize>(H2 * sizeof(int32_t)));
        for (int i = 0; i < H3; ++i) {
            ofs.write(reinterpret_cast<const char*>(hd.l2_weights_hidden[i].data()),
                      static_cast<std::streamsize>(H2 * sizeof(int8_t)));
        }
        ofs.write(reinterpret_cast<const char*>(hd.l2_bias_hidden.data()),
                  static_cast<std::streamsize>(H3 * sizeof(int32_t)));
        ofs.write(reinterpret_cast<const char*>(hd.l2_weights.data()),
                  static_cast<std::streamsize>(H3 * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(&hd.l2_bias), sizeof(hd.l2_bias));
    }
    return ofs.good();
}

bool NnueNetwork::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8];
    ifs.read(magic, sizeof(magic));
    if (!ifs) return false;

    if (std::memcmp(magic, NNUE_MAGIC_V3, sizeof(magic)) == 0) {
        uint32_t ver = 0, buckets = 0, bdim = 0, r_h1 = 0, r_h2 = 0;
        ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        ifs.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        ifs.read(reinterpret_cast<char*>(&bdim), sizeof(bdim));
        ifs.read(reinterpret_cast<char*>(&r_h1), sizeof(r_h1));
        ifs.read(reinterpret_cast<char*>(&r_h2), sizeof(r_h2));

        if (!ifs || ver != 3 || buckets != V3_BUCKETS || bdim != V3_BASE_DIM
            || r_h1 != V3_H1 || r_h2 != H2) {
            return false;
        }

        init_zero(3);
        OutputHead& hd = heads[0];
        ifs.read(reinterpret_cast<char*>(ft_weights.data()),
                 static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(ft_bias.data()),
                 static_cast<std::streamsize>(V3_H1 * sizeof(int16_t)));
        for (int i = 0; i < H2; ++i) {
            ifs.read(reinterpret_cast<char*>(hd.l1_weights[i].data()),
                     static_cast<std::streamsize>(2 * V3_H1 * sizeof(int8_t)));
        }
        ifs.read(reinterpret_cast<char*>(hd.l1_bias.data()),
                 static_cast<std::streamsize>(H2 * sizeof(int32_t)));
        ifs.read(reinterpret_cast<char*>(hd.l2_weights.data()),
                 static_cast<std::streamsize>(H2 * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(&hd.l2_bias), sizeof(hd.l2_bias));

        if (!ifs) {
            init_zero(5);
            return false;
        }
        loaded = true;
        return true;
    }

    if (std::memcmp(magic, NNUE_MAGIC_V4, sizeof(magic)) == 0) {
        uint32_t ver = 0, buckets = 0, bdim = 0, r_h1 = 0, r_h2 = 0, r_h3 = 0;
        ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        ifs.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        ifs.read(reinterpret_cast<char*>(&bdim), sizeof(bdim));
        ifs.read(reinterpret_cast<char*>(&r_h1), sizeof(r_h1));
        ifs.read(reinterpret_cast<char*>(&r_h2), sizeof(r_h2));
        ifs.read(reinterpret_cast<char*>(&r_h3), sizeof(r_h3));

        if (!ifs || ver != 4 || buckets != V4_BUCKETS || bdim != V4_BASE_DIM
            || r_h1 != V4_H1 || r_h2 != H2 || r_h3 != H3) {
            return false;
        }

        init_zero(4);
        OutputHead& hd = heads[0];
        ifs.read(reinterpret_cast<char*>(ft_weights.data()),
                 static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(ft_bias.data()),
                 static_cast<std::streamsize>(V4_H1 * sizeof(int16_t)));
        for (int i = 0; i < H2; ++i) {
            ifs.read(reinterpret_cast<char*>(hd.l1_weights[i].data()),
                     static_cast<std::streamsize>(2 * V4_H1 * sizeof(int8_t)));
        }
        ifs.read(reinterpret_cast<char*>(hd.l1_bias.data()),
                 static_cast<std::streamsize>(H2 * sizeof(int32_t)));
        for (int i = 0; i < H3; ++i) {
            ifs.read(reinterpret_cast<char*>(hd.l2_weights_hidden[i].data()),
                     static_cast<std::streamsize>(H2 * sizeof(int8_t)));
        }
        ifs.read(reinterpret_cast<char*>(hd.l2_bias_hidden.data()),
                 static_cast<std::streamsize>(H3 * sizeof(int32_t)));
        ifs.read(reinterpret_cast<char*>(hd.l2_weights.data()),
                 static_cast<std::streamsize>(H3 * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(&hd.l2_bias), sizeof(hd.l2_bias));

        if (!ifs) {
            init_zero(5);
            return false;
        }
        loaded = true;
        return true;
    }

    if (std::memcmp(magic, NNUE_MAGIC_V5, sizeof(magic)) == 0
        || std::memcmp(magic, NNUE_MAGIC_V6, sizeof(magic)) == 0) {
        const uint32_t expect_ver = (std::memcmp(magic, NNUE_MAGIC_V6, sizeof(magic)) == 0) ? 6U : 5U;
        const uint32_t expect_h1 = (expect_ver == 6U) ? V6_H1 : V5_H1;
        const uint32_t expect_ob = (expect_ver == 6U) ? V6_OUT_BUCKETS : V5_OUT_BUCKETS;
        uint32_t ver = 0, buckets = 0, bdim = 0, r_h1 = 0, r_h2 = 0, r_h3 = 0, out_b = 0;
        ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
        ifs.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
        ifs.read(reinterpret_cast<char*>(&bdim), sizeof(bdim));
        ifs.read(reinterpret_cast<char*>(&r_h1), sizeof(r_h1));
        ifs.read(reinterpret_cast<char*>(&r_h2), sizeof(r_h2));
        ifs.read(reinterpret_cast<char*>(&r_h3), sizeof(r_h3));
        ifs.read(reinterpret_cast<char*>(&out_b), sizeof(out_b));

        if (!ifs || ver != expect_ver || buckets != V5_BUCKETS || bdim != V5_BASE_DIM
            || r_h1 != expect_h1 || r_h2 != H2 || r_h3 != H3 || out_b != expect_ob) {
            return false;
        }

        init_zero(expect_ver);
        ifs.read(reinterpret_cast<char*>(ft_weights.data()),
                 static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
        ifs.read(reinterpret_cast<char*>(ft_bias.data()),
                 static_cast<std::streamsize>(expect_h1 * sizeof(int16_t)));
        for (uint32_t b = 0; b < expect_ob; ++b) {
            OutputHead& hd = heads[static_cast<size_t>(b)];
            for (int i = 0; i < H2; ++i) {
                ifs.read(reinterpret_cast<char*>(hd.l1_weights[i].data()),
                         static_cast<std::streamsize>(2 * expect_h1 * sizeof(int8_t)));
            }
            ifs.read(reinterpret_cast<char*>(hd.l1_bias.data()),
                     static_cast<std::streamsize>(H2 * sizeof(int32_t)));
            for (int i = 0; i < H3; ++i) {
                ifs.read(reinterpret_cast<char*>(hd.l2_weights_hidden[i].data()),
                         static_cast<std::streamsize>(H2 * sizeof(int8_t)));
            }
            ifs.read(reinterpret_cast<char*>(hd.l2_bias_hidden.data()),
                     static_cast<std::streamsize>(H3 * sizeof(int32_t)));
            ifs.read(reinterpret_cast<char*>(hd.l2_weights.data()),
                     static_cast<std::streamsize>(H3 * sizeof(int16_t)));
            ifs.read(reinterpret_cast<char*>(&hd.l2_bias), sizeof(hd.l2_bias));
        }

        if (!ifs) {
            init_zero(6);
            return false;
        }
        loaded = true;
        return true;
    }

    return false;
}

// ============================================================================
// NnueEvaluator (Incremental AVX2 / AVX-VNNI Inference)
// ============================================================================

NnueEvaluator::NnueEvaluator() : net_(std::make_shared<NnueNetwork>(5)), stack_(STACK_SIZE) {}

NnueEvaluator::NnueEvaluator(std::shared_ptr<const NnueNetwork> shared_net)
    : net_(std::move(shared_net)), stack_(STACK_SIZE) {}

std::unique_ptr<IEvaluator> NnueEvaluator::clone() const {
    return std::make_unique<NnueEvaluator>(net_);
}

bool NnueEvaluator::load_weights(const std::string& path) {
    top_ = -1;
    auto fresh = std::make_shared<NnueNetwork>(5);
    const bool ok = fresh->load(path);
    net_ = std::move(fresh);
    return ok;
}

void NnueEvaluator::add_feature(int16_t* acc, int feat_idx) const {
    const int width = net_->h1;
    const int16_t* w = net_->ft_weights.data() + static_cast<size_t>(feat_idx) * width;
#ifdef __AVX2__
    for (int i = 0; i < width; i += 32) {
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a0, b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 16), _mm256_add_epi16(a1, b1));
    }
#else
    for (int i = 0; i < width; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
#endif
}

void NnueEvaluator::refresh_perspective(const Position& pos, Color persp, Accumulator& acc) const {
    int feats[64];
    int n = 0;
    const int width = net_->h1;

    if (net_->version >= 5) {
        acc.bucket[persp] = NnueNetwork::hkp_king_bucket(persp, pos.king_square(persp));
        n = NnueNetwork::extract_v5_features(pos, persp, feats);
    } else if (net_->version == 4) {
        acc.bucket[persp] = NnueNetwork::hkp_king_bucket(persp, pos.king_square(persp));
        n = NnueNetwork::extract_hkp_features(pos, persp, feats);
    } else {
        acc.bucket[persp] = NnueNetwork::v3_king_bucket(persp, pos.king_square(persp));
        n = NnueNetwork::extract_v3_features(pos, persp, feats);
    }

    int16_t* dst = acc.v[persp].data();
#ifdef __AVX2__
    // Register-tiled refresh: keeps 128 int16 lanes resident in 8 YMM registers across all features
    const int16_t* bias = net_->ft_bias.data();
    const int16_t* ft = net_->ft_weights.data();
    for (int off = 0; off < width; off += 128) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + off + 112));
        for (int i = 0; i < n; ++i) {
            const int16_t* w = ft + static_cast<size_t>(feats[i]) * width + off;
            r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 0)));
            r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_add_epi16(r4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_add_epi16(r5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_add_epi16(r6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_add_epi16(r7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + off + 112), r7);
    }
#else
    std::memcpy(dst, net_->ft_bias.data(), static_cast<size_t>(width) * sizeof(int16_t));
    for (int i = 0; i < n; ++i) {
        add_feature(dst, feats[i]);
    }
#endif
    acc.computed[persp] = true;
}

void NnueEvaluator::refresh_accumulator(const Position& pos, Accumulator& acc) const {
    refresh_perspective(pos, BLACK, acc);
    refresh_perspective(pos, WHITE, acc);
    acc.piece_key = piece_only_key(pos);
    acc.material_black = compute_material_black(pos);
    acc.phase_progress = static_cast<int16_t>(compute_phase_progress(pos));
}

void NnueEvaluator::on_set_position(const Position& pos) {
    if (!is_loaded()) {
        top_ = -1;
        return;
    }
    top_ = 0;
    refresh_accumulator(pos, stack_[0]);
}

void NnueEvaluator::on_do_move(const Position& pos, Move m) {
    if (!is_loaded()) return;
    if (top_ < 0 || top_ + 1 >= STACK_SIZE) {
        on_set_position(pos);
        return;
    }

    // Lazy accumulator push: zero AVX work until evaluate() is actually called on this node!
    const Accumulator& prev = stack_[top_];
    Accumulator& cur = stack_[top_ + 1];
    const Color us = ~pos.side_to_move();
    const bool is_hkp = (net_->version >= 4);
    const Score sign = (us == BLACK) ? 1 : -1;

    cur.piece_key = piece_only_key(pos);
    cur.material_black = prev.material_black;
    cur.phase_progress = prev.phase_progress;
    cur.computed[BLACK] = false;
    cur.computed[WHITE] = false;
    cur.dirty_move = m;
    cur.dirty_us = us;
    cur.bucket[BLACK] = is_hkp
                            ? NnueNetwork::hkp_king_bucket(BLACK, pos.king_square(BLACK))
                            : NnueNetwork::v3_king_bucket(BLACK, pos.king_square(BLACK));
    cur.bucket[WHITE] = is_hkp
                            ? NnueNetwork::hkp_king_bucket(WHITE, pos.king_square(WHITE))
                            : NnueNetwork::v3_king_bucket(WHITE, pos.king_square(WHITE));

    if (m.is_drop()) {
        const PieceType pt = m.drop_piece_type();
        cur.dirty_drop_prev_cnt = static_cast<uint8_t>(pos.hand(us).count(pt) + 1);
        cur.dirty_cap_new_cnt = 0;
        cur.material_black += sign * (MaterialEvaluator::piece_value(pt) - MaterialEvaluator::hand_piece_value(pt));
        cur.phase_progress = static_cast<int16_t>(cur.phase_progress - 1);
    } else {
        cur.dirty_drop_prev_cnt = 0;
        if (m.is_promote()) {
            const PieceType moved_pt = type_of(m.moved_piece());
            const PieceType placed_pt = promote_piece_type(moved_pt);
            cur.material_black += sign * (MaterialEvaluator::piece_value(placed_pt) - MaterialEvaluator::piece_value(moved_pt));
            cur.phase_progress = static_cast<int16_t>(cur.phase_progress + 1);
        }
        const Piece cap = m.captured_piece();
        if (cap != NO_PIECE) {
            const PieceType cap_pt = type_of(cap);
            const PieceType raw_cap = unpromote_piece_type(cap_pt);
            cur.dirty_cap_new_cnt = static_cast<uint8_t>(pos.hand(us).count(raw_cap));
            cur.material_black += sign * (MaterialEvaluator::piece_value(cap_pt) + MaterialEvaluator::hand_piece_value(raw_cap));
            if (!is_promoted(cap_pt)) {
                cur.phase_progress = static_cast<int16_t>(cur.phase_progress + 1);
            }
        } else {
            cur.dirty_cap_new_cnt = 0;
        }
    }

    ++top_;
}

void NnueEvaluator::apply_dirty_move(const Accumulator& prev, Accumulator& cur, Color persp) const {
    const int width = net_->h1;
    const uint32_t ver = net_->version;
    const int b = cur.bucket[persp];
    const Move m = cur.dirty_move;
    const Color us = cur.dirty_us;
    const Color them = ~us;
    const int16_t* ft = net_->ft_weights.data();
    const int16_t* src = prev.v[persp].data();
    int16_t* dst = cur.v[persp].data();

    auto row_ptr = [&](int feat_idx) -> const int16_t* {
        return ft + static_cast<size_t>(feat_idx) * width;
    };
    auto board_feat = [&](Color c, PieceType pt, Square sq) -> int {
        if (ver >= 5) {
            const int bf = NnueNetwork::v5_board_feature(persp, c, pt, sq);
            return (bf >= 0) ? NnueNetwork::v5_feature(b, bf) : -1;
        }
        if (ver == 4) {
            const int bf = NnueNetwork::hkp_board_feature(persp, c, pt, sq);
            return (bf >= 0) ? NnueNetwork::hkp_feature(b, bf) : -1;
        }
        return NnueNetwork::v3_feature(b, NnueNetwork::v3_board_feature(persp, c, pt, sq));
    };
    auto hand_feat = [&](Color c, PieceType pt, int cnt) -> int {
        if (ver >= 5) {
            return NnueNetwork::v5_feature(b, NnueNetwork::v5_hand_feature(persp, c, pt, cnt));
        }
        if (ver == 4) {
            return NnueNetwork::hkp_feature(b, NnueNetwork::hkp_hand_feature(persp, c, pt, cnt));
        }
        return NnueNetwork::v3_feature(b, NnueNetwork::v3_hand_feature(persp, c, pt, cnt));
    };

    if (m.is_drop()) {
        const PieceType pt = m.drop_piece_type();
        const int f_add = board_feat(us, pt, m.to());
        if (cur.dirty_drop_prev_cnt <= HAND_MAX[pt]) {
            const int f_sub = hand_feat(us, pt, cur.dirty_drop_prev_cnt);
            copy_sub1_add1(dst, src, row_ptr(f_sub), row_ptr(f_add), width);
        } else {
            std::memcpy(dst, src, static_cast<size_t>(width) * sizeof(int16_t));
            add_feature(dst, f_add);
        }
    } else {
        const PieceType moved_pt = type_of(m.moved_piece());
        const PieceType placed_pt = m.is_promote() ? promote_piece_type(moved_pt) : moved_pt;
        const int f_sub0 = board_feat(us, moved_pt, m.from());
        const int f_add0 = board_feat(us, placed_pt, m.to());

        const Piece cap = m.captured_piece();
        if (cap != NO_PIECE) {
            const PieceType cap_pt = type_of(cap);
            const PieceType raw_cap = unpromote_piece_type(cap_pt);
            const int f_sub1 = board_feat(them, cap_pt, m.to());
            const int f_add1 = (cur.dirty_cap_new_cnt <= HAND_MAX[raw_cap])
                                   ? hand_feat(us, raw_cap, cur.dirty_cap_new_cnt)
                                   : -1;
            if (f_sub0 >= 0 && f_add0 >= 0 && f_sub1 >= 0 && f_add1 >= 0) {
                copy_sub2_add2(dst, src, row_ptr(f_sub0), row_ptr(f_sub1),
                               row_ptr(f_add0), row_ptr(f_add1), width);
            } else {
                std::memcpy(dst, src, static_cast<size_t>(width) * sizeof(int16_t));
                if (f_sub0 >= 0) {
                    const int16_t* w = row_ptr(f_sub0);
                    for (int i = 0; i < width; ++i) dst[i] = static_cast<int16_t>(dst[i] - w[i]);
                }
                if (f_sub1 >= 0) {
                    const int16_t* w = row_ptr(f_sub1);
                    for (int i = 0; i < width; ++i) dst[i] = static_cast<int16_t>(dst[i] - w[i]);
                }
                if (f_add0 >= 0) add_feature(dst, f_add0);
                if (f_add1 >= 0) add_feature(dst, f_add1);
            }
        } else if (f_sub0 >= 0 && f_add0 >= 0) {
            copy_sub1_add1(dst, src, row_ptr(f_sub0), row_ptr(f_add0), width);
        } else {
            std::memcpy(dst, src, static_cast<size_t>(width) * sizeof(int16_t));
        }
    }
    cur.computed[persp] = true;
}

void NnueEvaluator::ensure_computed(const Position& pos) const {
    for (int p_i = 0; p_i < COLOR_NB; ++p_i) {
        const Color persp = static_cast<Color>(p_i);
        if (stack_[top_].computed[p_i]) continue;

        int base = top_;
        bool need_refresh = false;
        while (base > 0 && !stack_[base].computed[p_i]) {
            if (stack_[base].bucket[p_i] != stack_[base - 1].bucket[p_i] || (top_ - base) >= 4) {
                need_refresh = true;
                break;
            }
            --base;
        }
        if (need_refresh || !stack_[base].computed[p_i]) {
            refresh_perspective(pos, persp, stack_[top_]);
        } else {
            for (int k = base + 1; k <= top_; ++k) {
                apply_dirty_move(stack_[k - 1], stack_[k], persp);
            }
        }
    }
}

void NnueEvaluator::on_undo_move(const Position& /*pos*/, Move /*m*/) {
    if (top_ > 0) {
        --top_;
    }
}

Score NnueEvaluator::forward_from_accumulator(const Accumulator& acc, Color stm, int phase_bucket) const {
    const int width = net_->h1;
    const bool use_screlu = (net_->version == 6);
    alignas(32) uint8_t h1_u8[2 * NnueNetwork::H1_MAX];

    const int16_t* us_acc = acc.v[stm].data();
    const int16_t* them_acc = acc.v[~stm].data();

#ifdef __AVX2__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max_qa = _mm256_set1_epi16(NnueNetwork::QA);

    auto pack_half = [&](const int16_t* src, uint8_t* dst) {
        if (use_screlu) {
            // SCReLU: exact integer (v * v + v) >> 7 maps [0..127] -> [0..127] with zero overflow
            for (int i = 0; i < width; i += 32) {
                __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), zero), max_qa);
                __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), zero), max_qa);
                v0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(v0, v0), v0), 7);
                v1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(v1, v1), v1), 7);
                __m256i packed = _mm256_packus_epi16(v0, v1);
                packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
            }
        } else {
            for (int i = 0; i < width; i += 32) {
                __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), zero), max_qa);
                __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), zero), max_qa);
                __m256i packed = _mm256_packus_epi16(v0, v1);
                packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
            }
        }
    };
    pack_half(us_acc, h1_u8);
    pack_half(them_acc, h1_u8 + width);
#else
    for (int i = 0; i < width; ++i) {
        int32_t vu = std::clamp<int16_t>(us_acc[i], 0, NnueNetwork::QA);
        int32_t vt = std::clamp<int16_t>(them_acc[i], 0, NnueNetwork::QA);
        if (use_screlu) {
            vu = (vu * vu + vu) >> 7;
            vt = (vt * vt + vt) >> 7;
        }
        h1_u8[i] = static_cast<uint8_t>(vu);
        h1_u8[width + i] = static_cast<uint8_t>(vt);
    }
#endif

    const int hidx = (net_->version >= 5)
                         ? std::clamp(phase_bucket, 0, NnueNetwork::V6_OUT_BUCKETS - 1)
                         : 0;
    const NnueNetwork::OutputHead& hd = net_->heads[static_cast<size_t>(hidx)];
    int32_t out_sum = hd.l2_bias;

    if (net_->version == 6) {
        // SHOGINN6: 768 (SCReLU) -> 32 -> 32 -> 1 on phase-selected head
        alignas(32) uint8_t h2_u8[NnueNetwork::H2];
        for (int j = 0; j < NnueNetwork::H2; j += 4) {
            int32_t sums[4];
            matvec4_u8_i8<2 * NnueNetwork::V6_H1>(
                h1_u8,
                hd.l1_weights[j].data(), hd.l1_weights[j + 1].data(),
                hd.l1_weights[j + 2].data(), hd.l1_weights[j + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l1_bias[j + r] + sums[r];
                h2_u8[j + r] = static_cast<uint8_t>(std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA));
            }
        }
        for (int k = 0; k < NnueNetwork::H3; k += 4) {
            int32_t sums[4];
            matvec4_u8_i8<NnueNetwork::H2>(
                h2_u8,
                hd.l2_weights_hidden[k].data(), hd.l2_weights_hidden[k + 1].data(),
                hd.l2_weights_hidden[k + 2].data(), hd.l2_weights_hidden[k + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l2_bias_hidden[k + r] + sums[r];
                const int32_t act = std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA);
                out_sum += act * static_cast<int32_t>(hd.l2_weights[k + r]);
            }
        }
    } else if (net_->version == 5) {
        // SHOGINN5: 1024 -> 32 -> 32 -> 1 on phase-selected head
        alignas(32) uint8_t h2_u8[NnueNetwork::H2];
        for (int j = 0; j < NnueNetwork::H2; j += 4) {
            int32_t sums[4];
            matvec4_u8_i8<2 * NnueNetwork::V5_H1>(
                h1_u8,
                hd.l1_weights[j].data(), hd.l1_weights[j + 1].data(),
                hd.l1_weights[j + 2].data(), hd.l1_weights[j + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l1_bias[j + r] + sums[r];
                h2_u8[j + r] = static_cast<uint8_t>(std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA));
            }
        }
        for (int k = 0; k < NnueNetwork::H3; k += 4) {
            int32_t sums[4];
            matvec4_u8_i8<NnueNetwork::H2>(
                h2_u8,
                hd.l2_weights_hidden[k].data(), hd.l2_weights_hidden[k + 1].data(),
                hd.l2_weights_hidden[k + 2].data(), hd.l2_weights_hidden[k + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l2_bias_hidden[k + r] + sums[r];
                const int32_t act = std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA);
                out_sum += act * static_cast<int32_t>(hd.l2_weights[k + r]);
            }
        }
    } else if (net_->version == 4) {
        // SHOGINN4: 512 -> 32 -> 32 -> 1 (4-row unrolled AVX2/VNNI matmul)
        alignas(32) uint8_t h2_u8[NnueNetwork::H2];
        for (int j = 0; j < NnueNetwork::H2; j += 4) {
            int32_t sums[4];
            matvec4_u8_i8<2 * NnueNetwork::V4_H1>(
                h1_u8,
                hd.l1_weights[j].data(), hd.l1_weights[j + 1].data(),
                hd.l1_weights[j + 2].data(), hd.l1_weights[j + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l1_bias[j + r] + sums[r];
                h2_u8[j + r] = static_cast<uint8_t>(std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA));
            }
        }
        for (int k = 0; k < NnueNetwork::H3; k += 4) {
            int32_t sums[4];
            matvec4_u8_i8<NnueNetwork::H2>(
                h2_u8,
                hd.l2_weights_hidden[k].data(), hd.l2_weights_hidden[k + 1].data(),
                hd.l2_weights_hidden[k + 2].data(), hd.l2_weights_hidden[k + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l2_bias_hidden[k + r] + sums[r];
                const int32_t act = std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA);
                out_sum += act * static_cast<int32_t>(hd.l2_weights[k + r]);
            }
        }
    } else {
        // SHOGINN3: 256 -> 32 -> 1 (4-row unrolled AVX2/VNNI matmul)
        for (int j = 0; j < NnueNetwork::H2; j += 4) {
            int32_t sums[4];
            matvec4_u8_i8<2 * NnueNetwork::V3_H1>(
                h1_u8,
                hd.l1_weights[j].data(), hd.l1_weights[j + 1].data(),
                hd.l1_weights[j + 2].data(), hd.l1_weights[j + 3].data(),
                sums);
            for (int r = 0; r < 4; ++r) {
                const int32_t s = hd.l1_bias[j + r] + sums[r];
                const int32_t act = std::clamp<int32_t>(s >> 6, 0, NnueNetwork::QA);
                out_sum += act * static_cast<int32_t>(hd.l2_weights[j + r]);
            }
        }
    }

    constexpr int32_t DENOM = static_cast<int32_t>(NnueNetwork::QA) * NnueNetwork::QC;
    const int64_t scaled = static_cast<int64_t>(out_sum) * static_cast<int64_t>(NnueNetwork::OUTPUT_SCALE);
    return static_cast<Score>(scaled / DENOM);
}

Score NnueEvaluator::forward_scalar_debug(const Position& pos) const {
    static const MaterialEvaluator base_material;
    const Score mat = base_material.evaluate(pos);
    if (!is_loaded()) return mat;

    Accumulator acc;
    refresh_accumulator(pos, acc);

    const Color stm = pos.side_to_move();
    const int width = net_->h1;
    const bool use_screlu = (net_->version == 6);
    uint8_t h1_u8[2 * NnueNetwork::H1_MAX];
    for (int i = 0; i < width; ++i) {
        int32_t vu = std::clamp<int16_t>(acc.v[stm][i], 0, NnueNetwork::QA);
        int32_t vt = std::clamp<int16_t>(acc.v[~stm][i], 0, NnueNetwork::QA);
        if (use_screlu) {
            vu = (vu * vu + vu) >> 7;
            vt = (vt * vt + vt) >> 7;
        }
        h1_u8[i] = static_cast<uint8_t>(vu);
        h1_u8[width + i] = static_cast<uint8_t>(vt);
    }

    const int hidx = (net_->version >= 5) ? NnueNetwork::v5_phase_bucket(pos) : 0;
    const NnueNetwork::OutputHead& hd = net_->heads[static_cast<size_t>(hidx)];
    int32_t out_sum = hd.l2_bias;

    if (net_->version >= 4) {
        uint8_t h2_u8[NnueNetwork::H2];
        for (int j = 0; j < NnueNetwork::H2; ++j) {
            int32_t sum = hd.l1_bias[j];
            for (int i = 0; i < 2 * width; ++i) {
                sum += static_cast<int32_t>(h1_u8[i]) * static_cast<int32_t>(hd.l1_weights[j][i]);
            }
            h2_u8[j] = static_cast<uint8_t>(std::clamp<int32_t>(sum >> 6, 0, NnueNetwork::QA));
        }
        for (int k = 0; k < NnueNetwork::H3; ++k) {
            int32_t sum = hd.l2_bias_hidden[k];
            for (int j = 0; j < NnueNetwork::H2; ++j) {
                sum += static_cast<int32_t>(h2_u8[j]) * static_cast<int32_t>(hd.l2_weights_hidden[k][j]);
            }
            const int32_t act = std::clamp<int32_t>(sum >> 6, 0, NnueNetwork::QA);
            out_sum += act * static_cast<int32_t>(hd.l2_weights[k]);
        }
    } else {
        for (int j = 0; j < NnueNetwork::H2; ++j) {
            int32_t sum = hd.l1_bias[j];
            for (int i = 0; i < 2 * width; ++i) {
                sum += static_cast<int32_t>(h1_u8[i]) * static_cast<int32_t>(hd.l1_weights[j][i]);
            }
            const int32_t act = std::clamp<int32_t>(sum >> 6, 0, NnueNetwork::QA);
            out_sum += act * static_cast<int32_t>(hd.l2_weights[j]);
        }
    }

    constexpr int32_t DENOM = static_cast<int32_t>(NnueNetwork::QA) * NnueNetwork::QC;
    const int64_t scaled = static_cast<int64_t>(out_sum) * static_cast<int64_t>(NnueNetwork::OUTPUT_SCALE);
    return mat + static_cast<Score>(scaled / DENOM);
}

Score NnueEvaluator::evaluate(const Position& pos) const {
    if (!is_loaded()) {
        static const MaterialEvaluator base_material;
        return base_material.evaluate(pos);
    }

    if (top_ >= 0 && stack_[top_].piece_key == piece_only_key(pos)) {
        const Accumulator& acc = stack_[top_];
        ensure_computed(pos);
        const Color stm = pos.side_to_move();
        const Score mat = (stm == BLACK) ? acc.material_black : -acc.material_black;
        const int phase_b = (net_->version >= 5) ? v5_phase_bucket_from_progress(acc.phase_progress) : 0;
        return mat + forward_from_accumulator(acc, stm, phase_b);
    }

    Accumulator tmp;
    refresh_accumulator(pos, tmp);
    const Color stm = pos.side_to_move();
    const Score mat = (stm == BLACK) ? tmp.material_black : -tmp.material_black;
    const int phase_b = (net_->version >= 5) ? v5_phase_bucket_from_progress(tmp.phase_progress) : 0;
    return mat + forward_from_accumulator(tmp, stm, phase_b);
}

} // namespace shogi
