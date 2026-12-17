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

constexpr char NNUE_MAGIC[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '3'};
constexpr uint32_t NNUE_VERSION = 3; // v3: King-Bucketed (9x2344) int8 AVX2/VNNI Material-Residual

constexpr int HAND_OFFSET[PIECE_HAND_NB] = {0, 0, 18, 22, 26, 30, 32, 34};
constexpr int HAND_MAX[PIECE_HAND_NB]    = {0, 18, 4, 4, 4, 2, 2, 4};

inline Square orient_square(Color perspective, Square sq) {
    return (perspective == BLACK) ? sq : static_cast<Square>(SQ_NB - 1 - static_cast<int>(sq));
}

inline Key piece_only_key(const Position& pos) {
    return pos.key() & ~zobrist::SIDE_KEY;
}

inline int32_t dot_u8_i8_256(const uint8_t* a, const int8_t* w) {
#if defined(__AVXVNNI__)
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 2 * NnueNetwork::H1; i += 32) {
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        acc = _mm256_dpbusd_epi32(acc, va, vw);
    }
    __m128i low = _mm256_castsi256_si128(acc);
    __m128i high = _mm256_extracti128_si256(acc, 1);
    __m128i s4 = _mm_add_epi32(low, high);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 2 * NnueNetwork::H1; i += 32) {
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        // Since va in [0, 127] and vw in [-127, 127], pair sum <= 32258 < 32767 (overflow-free!)
        __m256i prod = _mm256_maddubs_epi16(va, vw);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, ones));
    }
    __m128i low = _mm256_castsi256_si128(acc);
    __m128i high = _mm256_extracti128_si256(acc, 1);
    __m128i s4 = _mm_add_epi32(low, high);
    __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s1);
#else
    int32_t sum = 0;
    for (int i = 0; i < 2 * NnueNetwork::H1; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

} // namespace

NnueNetwork::NnueNetwork() {
    init_zero();
}

void NnueNetwork::init_zero() {
    ft_weights.assign(static_cast<size_t>(INPUT_DIM) * H1, 0);
    ft_bias.fill(0);
    for (auto& row : l1_weights) row.fill(0);
    l1_bias.fill(0);
    l2_weights.fill(0);
    l2_bias = 0;
    loaded = false;
}

int NnueNetwork::king_bucket(Color perspective, Square king_sq) {
    if (king_sq == SQ_NONE) return 7; // Default center-back bucket
    const Square osq = orient_square(perspective, king_sq);
    const int bf = static_cast<int>(file_of(osq)) / 3; // 0..2
    const int br = static_cast<int>(rank_of(osq)) / 3; // 0..2
    return br * 3 + bf; // 0..8
}

int NnueNetwork::base_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq) {
    const int rel_color = (piece_color == perspective) ? 0 : 1;
    const int pt_idx = static_cast<int>(pt) - 1; // 0..13
    const int sq_idx = static_cast<int>(orient_square(perspective, sq));
    return (rel_color * 14 + pt_idx) * SQ_NB + sq_idx;
}

int NnueNetwork::base_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based) {
    const int rel_color = (hand_color == perspective) ? 0 : 1;
    const int clamped = std::clamp(count_1based, 1, HAND_MAX[pt]);
    return BOARD_FEATS + rel_color * HAND_FEATS_PER_SIDE + HAND_OFFSET[pt] + (clamped - 1);
}

void NnueNetwork::extract_base_features(const Position& pos, Color perspective, std::vector<int>& out) {
    out.clear();
    out.reserve(48);

    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            Bitboard bb = pos.pieces(c, pt);
            while (bb.any()) {
                out.push_back(base_board_feature(perspective, c, pt, bb.pop_lsb()));
            }
        }
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            const int cnt = std::min<int>(static_cast<int>(h.count(pt)), HAND_MAX[pt]);
            for (int k = 1; k <= cnt; ++k) {
                out.push_back(base_hand_feature(perspective, c, pt, k));
            }
        }
    }
}

void NnueNetwork::extract_features(const Position& pos, Color perspective, std::vector<int>& out) {
    extract_base_features(pos, perspective, out);
    const int b = king_bucket(perspective, pos.king_square(perspective));
    const int offset = b * BASE_DIM;
    for (int& f : out) {
        f += offset;
    }
}

bool NnueNetwork::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const uint32_t ver = NNUE_VERSION;
    const uint32_t buckets = NUM_BUCKETS;
    const uint32_t base_dim = BASE_DIM;
    const uint32_t h1 = H1;
    const uint32_t h2 = H2;

    ofs.write(NNUE_MAGIC, sizeof(NNUE_MAGIC));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&buckets), sizeof(buckets));
    ofs.write(reinterpret_cast<const char*>(&base_dim), sizeof(base_dim));
    ofs.write(reinterpret_cast<const char*>(&h1), sizeof(h1));
    ofs.write(reinterpret_cast<const char*>(&h2), sizeof(h2));

    ofs.write(reinterpret_cast<const char*>(ft_weights.data()),
              static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
    ofs.write(reinterpret_cast<const char*>(ft_bias.data()),
              static_cast<std::streamsize>(ft_bias.size() * sizeof(int16_t)));
    for (int i = 0; i < H2; ++i) {
        ofs.write(reinterpret_cast<const char*>(l1_weights[i].data()),
                  static_cast<std::streamsize>(l1_weights[i].size() * sizeof(int8_t)));
    }
    ofs.write(reinterpret_cast<const char*>(l1_bias.data()),
              static_cast<std::streamsize>(l1_bias.size() * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(l2_weights.data()),
              static_cast<std::streamsize>(l2_weights.size() * sizeof(int16_t)));
    ofs.write(reinterpret_cast<const char*>(&l2_bias), sizeof(l2_bias));

    return ofs.good();
}

bool NnueNetwork::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8];
    uint32_t ver = 0, buckets = 0, base_dim = 0, h1 = 0, h2 = 0;
    ifs.read(magic, sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&buckets), sizeof(buckets));
    ifs.read(reinterpret_cast<char*>(&base_dim), sizeof(base_dim));
    ifs.read(reinterpret_cast<char*>(&h1), sizeof(h1));
    ifs.read(reinterpret_cast<char*>(&h2), sizeof(h2));

    if (!ifs || std::memcmp(magic, NNUE_MAGIC, sizeof(magic)) != 0
        || ver != NNUE_VERSION || buckets != NUM_BUCKETS || base_dim != BASE_DIM
        || h1 != H1 || h2 != H2) {
        return false;
    }

    ft_weights.resize(static_cast<size_t>(INPUT_DIM) * H1);
    ifs.read(reinterpret_cast<char*>(ft_weights.data()),
             static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
    ifs.read(reinterpret_cast<char*>(ft_bias.data()),
             static_cast<std::streamsize>(ft_bias.size() * sizeof(int16_t)));
    for (int i = 0; i < H2; ++i) {
        ifs.read(reinterpret_cast<char*>(l1_weights[i].data()),
                 static_cast<std::streamsize>(l1_weights[i].size() * sizeof(int8_t)));
    }
    ifs.read(reinterpret_cast<char*>(l1_bias.data()),
             static_cast<std::streamsize>(l1_bias.size() * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(l2_weights.data()),
             static_cast<std::streamsize>(l2_weights.size() * sizeof(int16_t)));
    ifs.read(reinterpret_cast<char*>(&l2_bias), sizeof(l2_bias));

    if (!ifs) {
        init_zero();
        return false;
    }
    loaded = true;
    return true;
}

NnueEvaluator::NnueEvaluator() : net_(std::make_shared<NnueNetwork>()), stack_(STACK_SIZE) {}

NnueEvaluator::NnueEvaluator(std::shared_ptr<const NnueNetwork> shared_net)
    : net_(std::move(shared_net)), stack_(STACK_SIZE) {}

std::unique_ptr<IEvaluator> NnueEvaluator::clone() const {
    return std::make_unique<NnueEvaluator>(net_);
}

bool NnueEvaluator::load_weights(const std::string& path) {
    top_ = -1;
    auto fresh = std::make_shared<NnueNetwork>();
    const bool ok = fresh->load(path);
    net_ = std::move(fresh);
    return ok;
}

void NnueEvaluator::add_feature(int16_t* acc, int feat_idx) const {
    const int16_t* w = net_->ft_weights.data() + static_cast<size_t>(feat_idx) * NnueNetwork::H1;
#ifdef __AVX2__
    for (int i = 0; i < NnueNetwork::H1; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#else
    for (int i = 0; i < NnueNetwork::H1; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
#endif
}

void NnueEvaluator::sub_feature(int16_t* acc, int feat_idx) const {
    const int16_t* w = net_->ft_weights.data() + static_cast<size_t>(feat_idx) * NnueNetwork::H1;
#ifdef __AVX2__
    for (int i = 0; i < NnueNetwork::H1; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, b));
    }
#else
    for (int i = 0; i < NnueNetwork::H1; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
#endif
}

void NnueEvaluator::refresh_perspective(const Position& pos, Color persp, Accumulator& acc) const {
    std::vector<int> feats;
    acc.bucket[persp] = NnueNetwork::king_bucket(persp, pos.king_square(persp));
    acc.v[persp] = net_->ft_bias;
    NnueNetwork::extract_features(pos, persp, feats);
    for (int f : feats) {
        add_feature(acc.v[persp].data(), f);
    }
}

void NnueEvaluator::refresh_accumulator(const Position& pos, Accumulator& acc) const {
    refresh_perspective(pos, BLACK, acc);
    refresh_perspective(pos, WHITE, acc);
    acc.piece_key = piece_only_key(pos);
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

    const Accumulator& prev = stack_[top_];
    Accumulator& cur = stack_[top_ + 1];

    const Color us = ~pos.side_to_move();
    const Color them = pos.side_to_move();
    const Square to = m.to();

    for (int p_i = 0; p_i < COLOR_NB; ++p_i) {
        const Color persp = static_cast<Color>(p_i);
        const int new_bucket = NnueNetwork::king_bucket(persp, pos.king_square(persp));

        // If this perspective's King crossed a 3x3 bucket boundary, refresh only this perspective
        if (new_bucket != prev.bucket[p_i]) {
            refresh_perspective(pos, persp, cur);
            continue;
        }

        cur.bucket[p_i] = new_bucket;
        cur.v[p_i] = prev.v[p_i];
        int16_t* dst = cur.v[p_i].data();

        if (m.is_drop()) {
            const PieceType pt = m.drop_piece_type();
            const int prev_cnt = static_cast<int>(pos.hand(us).count(pt)) + 1;
            if (prev_cnt <= HAND_MAX[pt]) {
                sub_feature(dst, NnueNetwork::bucketed_feature(
                                     new_bucket, NnueNetwork::base_hand_feature(persp, us, pt, prev_cnt)));
            }
            add_feature(dst, NnueNetwork::bucketed_feature(
                                 new_bucket, NnueNetwork::base_board_feature(persp, us, pt, to)));
        } else {
            const Square from = m.from();
            const PieceType moved_pt = type_of(m.moved_piece());
            const PieceType placed_pt = m.is_promote() ? promote_piece_type(moved_pt) : moved_pt;

            sub_feature(dst, NnueNetwork::bucketed_feature(
                                 new_bucket, NnueNetwork::base_board_feature(persp, us, moved_pt, from)));
            add_feature(dst, NnueNetwork::bucketed_feature(
                                 new_bucket, NnueNetwork::base_board_feature(persp, us, placed_pt, to)));

            const Piece cap = m.captured_piece();
            if (cap != NO_PIECE) {
                const PieceType cap_pt = type_of(cap);
                const PieceType raw_cap = unpromote_piece_type(cap_pt);
                sub_feature(dst, NnueNetwork::bucketed_feature(
                                     new_bucket, NnueNetwork::base_board_feature(persp, them, cap_pt, to)));
                const int new_cnt = static_cast<int>(pos.hand(us).count(raw_cap));
                if (new_cnt <= HAND_MAX[raw_cap]) {
                    add_feature(dst, NnueNetwork::bucketed_feature(
                                         new_bucket, NnueNetwork::base_hand_feature(persp, us, raw_cap, new_cnt)));
                }
            }
        }
    }

    cur.piece_key = piece_only_key(pos);
    ++top_;
}

void NnueEvaluator::on_undo_move(const Position& /*pos*/, Move /*m*/) {
    if (top_ > 0) {
        --top_;
    }
}

Score NnueEvaluator::forward_from_accumulator(const Accumulator& acc, Color stm) const {
    alignas(32) uint8_t h1_u8[2 * NnueNetwork::H1];

    const int16_t* us_acc = acc.v[stm].data();
    const int16_t* them_acc = acc.v[~stm].data();

#ifdef __AVX2__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max_qa = _mm256_set1_epi16(NnueNetwork::QA);

    // Clamp int16 [0, 127] and pack 32 int16 -> 32 uint8 (preserving lane order via permute4x64)
    auto pack_half = [&](const int16_t* src, uint8_t* dst) {
        for (int i = 0; i < NnueNetwork::H1; i += 32) {
            __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i)), zero), max_qa);
            __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16)), zero), max_qa);
            __m256i packed = _mm256_packus_epi16(v0, v1);
            packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
        }
    };
    pack_half(us_acc, h1_u8);
    pack_half(them_acc, h1_u8 + NnueNetwork::H1);
#else
    for (int i = 0; i < NnueNetwork::H1; ++i) {
        h1_u8[i] = static_cast<uint8_t>(std::clamp<int16_t>(us_acc[i], 0, NnueNetwork::QA));
        h1_u8[NnueNetwork::H1 + i] = static_cast<uint8_t>(std::clamp<int16_t>(them_acc[i], 0, NnueNetwork::QA));
    }
#endif

    // Layer 2 (256 u8 x i8 -> 32 i32) -> CReLU [0, 127] -> Layer 3 (32 -> 1)
    int32_t out_sum = net_->l2_bias;
    for (int j = 0; j < NnueNetwork::H2; ++j) {
        const int32_t sum = net_->l1_bias[j] + dot_u8_i8_256(h1_u8, net_->l1_weights[j].data());
        // Divide by QB (64) and clamp to [0, QA (127)]
        const int32_t act = std::clamp<int32_t>(sum >> 6, 0, NnueNetwork::QA);
        out_sum += act * static_cast<int32_t>(net_->l2_weights[j]);
    }

    // out_sum is scaled by (QA * QC) = 127 * 64 = 8128; map to centipawns (OUTPUT_SCALE = 400)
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
    uint8_t h1_u8[2 * NnueNetwork::H1];
    for (int i = 0; i < NnueNetwork::H1; ++i) {
        h1_u8[i] = static_cast<uint8_t>(std::clamp<int16_t>(acc.v[stm][i], 0, NnueNetwork::QA));
        h1_u8[NnueNetwork::H1 + i] = static_cast<uint8_t>(std::clamp<int16_t>(acc.v[~stm][i], 0, NnueNetwork::QA));
    }

    int32_t out_sum = net_->l2_bias;
    for (int j = 0; j < NnueNetwork::H2; ++j) {
        int32_t sum = net_->l1_bias[j];
        for (int i = 0; i < 2 * NnueNetwork::H1; ++i) {
            sum += static_cast<int32_t>(h1_u8[i]) * static_cast<int32_t>(net_->l1_weights[j][i]);
        }
        const int32_t act = std::clamp<int32_t>(sum >> 6, 0, NnueNetwork::QA);
        out_sum += act * static_cast<int32_t>(net_->l2_weights[j]);
    }

    constexpr int32_t DENOM = static_cast<int32_t>(NnueNetwork::QA) * NnueNetwork::QC;
    const int64_t scaled = static_cast<int64_t>(out_sum) * static_cast<int64_t>(NnueNetwork::OUTPUT_SCALE);
    return mat + static_cast<Score>(scaled / DENOM);
}

Score NnueEvaluator::evaluate(const Position& pos) const {
    static const MaterialEvaluator base_material;
    const Score mat = base_material.evaluate(pos);
    if (!is_loaded()) {
        return mat;
    }

    Score residual = 0;
    if (top_ >= 0 && stack_[top_].piece_key == piece_only_key(pos)) {
        residual = forward_from_accumulator(stack_[top_], pos.side_to_move());
    } else {
        Accumulator tmp;
        refresh_accumulator(pos, tmp);
        residual = forward_from_accumulator(tmp, pos.side_to_move());
    }
    return mat + residual;
}

} // namespace shogi
