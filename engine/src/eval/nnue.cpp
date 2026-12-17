#include "shogi/eval/nnue.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/core/zobrist.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace shogi {

namespace {

constexpr char NNUE_MAGIC[8] = {'S', 'H', 'O', 'G', 'I', 'N', 'N', '1'};
constexpr uint32_t NNUE_VERSION = 2; // v2: Material-Residual Dual-Perspective NNUE

// Offsets into the 38 hand thermometer bits per color (PAWN..GOLD = 1..7)
constexpr int HAND_OFFSET[PIECE_HAND_NB] = {0, 0, 18, 22, 26, 30, 32, 34};
constexpr int HAND_MAX[PIECE_HAND_NB]    = {0, 18, 4, 4, 4, 2, 2, 4};

inline Square orient_square(Color perspective, Square sq) {
    return (perspective == BLACK) ? sq : static_cast<Square>(SQ_NB - 1 - static_cast<int>(sq));
}

inline Key piece_only_key(const Position& pos) {
    return pos.key() & ~zobrist::SIDE_KEY;
}

} // namespace

NnueNetwork::NnueNetwork() {
    init_zero();
}

void NnueNetwork::init_zero() {
    ft_weights.assign(static_cast<size_t>(INPUT_DIM) * H1, 0);
    ft_bias.fill(0);
    for (auto& row : l1_weights) row.fill(0.0f);
    l1_bias.fill(0.0f);
    l2_weights.fill(0.0f);
    l2_bias = 0.0f;
    loaded = false;
}

int NnueNetwork::board_feature_index(Color perspective, Color piece_color, PieceType pt, Square sq) {
    const int rel_color = (piece_color == perspective) ? 0 : 1;
    const int pt_idx = static_cast<int>(pt) - 1; // 0..13
    const int sq_idx = static_cast<int>(orient_square(perspective, sq));
    return (rel_color * 14 + pt_idx) * SQ_NB + sq_idx;
}

int NnueNetwork::hand_feature_index(Color perspective, Color hand_color, PieceType pt, int count_1based) {
    const int rel_color = (hand_color == perspective) ? 0 : 1;
    const int clamped = std::clamp(count_1based, 1, HAND_MAX[pt]);
    return BOARD_FEATS + rel_color * HAND_FEATS_PER_SIDE + HAND_OFFSET[pt] + (clamped - 1);
}

void NnueNetwork::extract_features(const Position& pos, Color perspective, std::vector<int>& out) {
    out.clear();
    out.reserve(48);

    for (int c_i = 0; c_i < COLOR_NB; ++c_i) {
        const Color c = static_cast<Color>(c_i);
        for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            Bitboard bb = pos.pieces(c, pt);
            while (bb.any()) {
                out.push_back(board_feature_index(perspective, c, pt, bb.pop_lsb()));
            }
        }
        const Hand h = pos.hand(c);
        for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
            const PieceType pt = static_cast<PieceType>(pt_i);
            const int cnt = std::min<int>(static_cast<int>(h.count(pt)), HAND_MAX[pt]);
            for (int k = 1; k <= cnt; ++k) {
                out.push_back(hand_feature_index(perspective, c, pt, k));
            }
        }
    }
}

bool NnueNetwork::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const uint32_t ver = NNUE_VERSION;
    const uint32_t in_dim = INPUT_DIM;
    const uint32_t h1 = H1;
    const uint32_t h2 = H2;

    ofs.write(NNUE_MAGIC, sizeof(NNUE_MAGIC));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&in_dim), sizeof(in_dim));
    ofs.write(reinterpret_cast<const char*>(&h1), sizeof(h1));
    ofs.write(reinterpret_cast<const char*>(&h2), sizeof(h2));

    ofs.write(reinterpret_cast<const char*>(ft_weights.data()),
              static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
    ofs.write(reinterpret_cast<const char*>(ft_bias.data()),
              static_cast<std::streamsize>(ft_bias.size() * sizeof(int16_t)));
    for (int i = 0; i < H2; ++i) {
        ofs.write(reinterpret_cast<const char*>(l1_weights[i].data()),
                  static_cast<std::streamsize>(l1_weights[i].size() * sizeof(float)));
    }
    ofs.write(reinterpret_cast<const char*>(l1_bias.data()),
              static_cast<std::streamsize>(l1_bias.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(l2_weights.data()),
              static_cast<std::streamsize>(l2_weights.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(&l2_bias), sizeof(l2_bias));

    return ofs.good();
}

bool NnueNetwork::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8];
    uint32_t ver = 0, in_dim = 0, h1 = 0, h2 = 0;
    ifs.read(magic, sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&in_dim), sizeof(in_dim));
    ifs.read(reinterpret_cast<char*>(&h1), sizeof(h1));
    ifs.read(reinterpret_cast<char*>(&h2), sizeof(h2));

    if (!ifs || std::memcmp(magic, NNUE_MAGIC, sizeof(magic)) != 0
        || ver != NNUE_VERSION || in_dim != INPUT_DIM || h1 != H1 || h2 != H2) {
        return false;
    }

    ft_weights.resize(static_cast<size_t>(INPUT_DIM) * H1);
    ifs.read(reinterpret_cast<char*>(ft_weights.data()),
             static_cast<std::streamsize>(ft_weights.size() * sizeof(int16_t)));
    ifs.read(reinterpret_cast<char*>(ft_bias.data()),
             static_cast<std::streamsize>(ft_bias.size() * sizeof(int16_t)));
    for (int i = 0; i < H2; ++i) {
        ifs.read(reinterpret_cast<char*>(l1_weights[i].data()),
                 static_cast<std::streamsize>(l1_weights[i].size() * sizeof(float)));
    }
    ifs.read(reinterpret_cast<char*>(l1_bias.data()),
             static_cast<std::streamsize>(l1_bias.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(l2_weights.data()),
             static_cast<std::streamsize>(l2_weights.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(&l2_bias), sizeof(l2_bias));

    if (!ifs) {
        init_zero();
        return false;
    }
    loaded = true;
    return true;
}

NnueEvaluator::NnueEvaluator() : stack_(STACK_SIZE) {}

bool NnueEvaluator::load_weights(const std::string& path) {
    top_ = -1;
    return net_.load(path);
}

void NnueEvaluator::add_feature(int16_t* acc, int feat_idx) const {
    const int16_t* w = net_.ft_weights.data() + static_cast<size_t>(feat_idx) * NnueNetwork::H1;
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
    const int16_t* w = net_.ft_weights.data() + static_cast<size_t>(feat_idx) * NnueNetwork::H1;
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

void NnueEvaluator::refresh_accumulator(const Position& pos, Accumulator& acc) const {
    std::vector<int> feats;
    for (int p_i = 0; p_i < COLOR_NB; ++p_i) {
        const Color persp = static_cast<Color>(p_i);
        acc.v[p_i] = net_.ft_bias;
        NnueNetwork::extract_features(pos, persp, feats);
        for (int f : feats) {
            add_feature(acc.v[p_i].data(), f);
        }
    }
    acc.piece_key = piece_only_key(pos);
}

void NnueEvaluator::on_set_position(const Position& pos) {
    if (!net_.loaded) {
        top_ = -1;
        return;
    }
    top_ = 0;
    refresh_accumulator(pos, stack_[0]);
}

void NnueEvaluator::on_do_move(const Position& pos, Move m) {
    if (!net_.loaded) return;
    if (top_ < 0 || top_ + 1 >= STACK_SIZE) {
        on_set_position(pos);
        return;
    }

    const Accumulator& prev = stack_[top_];
    Accumulator& cur = stack_[top_ + 1];
    cur.v[BLACK] = prev.v[BLACK];
    cur.v[WHITE] = prev.v[WHITE];

    const Color us = ~pos.side_to_move();
    const Color them = pos.side_to_move();
    const Square to = m.to();

    for (int p_i = 0; p_i < COLOR_NB; ++p_i) {
        const Color persp = static_cast<Color>(p_i);
        int16_t* dst = cur.v[p_i].data();

        if (m.is_drop()) {
            const PieceType pt = m.drop_piece_type();
            // After drop, pos.hand(us).count(pt) is (prev_cnt - 1), so removed bit is (new_cnt + 1)
            const int prev_cnt = static_cast<int>(pos.hand(us).count(pt)) + 1;
            if (prev_cnt <= HAND_MAX[pt]) {
                sub_feature(dst, NnueNetwork::hand_feature_index(persp, us, pt, prev_cnt));
            }
            add_feature(dst, NnueNetwork::board_feature_index(persp, us, pt, to));
        } else {
            const Square from = m.from();
            const PieceType moved_pt = type_of(m.moved_piece());
            const PieceType placed_pt = m.is_promote() ? promote_piece_type(moved_pt) : moved_pt;

            sub_feature(dst, NnueNetwork::board_feature_index(persp, us, moved_pt, from));
            add_feature(dst, NnueNetwork::board_feature_index(persp, us, placed_pt, to));

            const Piece cap = m.captured_piece();
            if (cap != NO_PIECE) {
                const PieceType cap_pt = type_of(cap);
                const PieceType raw_cap = unpromote_piece_type(cap_pt);
                sub_feature(dst, NnueNetwork::board_feature_index(persp, them, cap_pt, to));
                const int new_cnt = static_cast<int>(pos.hand(us).count(raw_cap));
                if (new_cnt <= HAND_MAX[raw_cap]) {
                    add_feature(dst, NnueNetwork::hand_feature_index(persp, us, raw_cap, new_cnt));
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
    alignas(32) float h1_act[2 * NnueNetwork::H1];
    const float inv_qa = 1.0f / static_cast<float>(NnueNetwork::QA);

    // Perspective concatenation: [side_to_move, opponent] with CReLU [0, 1]
    const int16_t* us_acc = acc.v[stm].data();
    const int16_t* them_acc = acc.v[~stm].data();

    for (int i = 0; i < NnueNetwork::H1; ++i) {
        const int16_t u = std::clamp<int16_t>(us_acc[i], 0, NnueNetwork::QA);
        const int16_t t = std::clamp<int16_t>(them_acc[i], 0, NnueNetwork::QA);
        h1_act[i] = static_cast<float>(u) * inv_qa;
        h1_act[NnueNetwork::H1 + i] = static_cast<float>(t) * inv_qa;
    }

    // Hidden layer 2: (256 -> 32) + CReLU, fused with output layer (32 -> 1)
    float out = net_.l2_bias;

    for (int j = 0; j < NnueNetwork::H2; ++j) {
        const float* w = net_.l1_weights[j].data();
        float sum = net_.l1_bias[j];
#ifdef __AVX2__
        __m256 vsum = _mm256_setzero_ps();
        for (int i = 0; i < 2 * NnueNetwork::H1; i += 8) {
            __m256 va = _mm256_load_ps(h1_act + i);
            __m256 vw = _mm256_load_ps(w + i);
            vsum = _mm256_fmadd_ps(va, vw, vsum);
        }
        // Horizontal sum of 8 floats
        __m128 low = _mm256_castps256_ps128(vsum);
        __m128 high = _mm256_extractf128_ps(vsum, 1);
        __m128 s4 = _mm_add_ps(low, high);
        __m128 shuf = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, shuf);
        shuf = _mm_movehl_ps(shuf, s2);
        sum += _mm_cvtss_f32(_mm_add_ss(s2, shuf));
#else
        for (int i = 0; i < 2 * NnueNetwork::H1; ++i) {
            sum += h1_act[i] * w[i];
        }
#endif
        const float act = std::clamp(sum, 0.0f, 1.0f);
        out += act * net_.l2_weights[j];
    }

    return static_cast<Score>(std::lround(out * NnueNetwork::OUTPUT_SCALE));
}

Score NnueEvaluator::evaluate(const Position& pos) const {
    static const MaterialEvaluator base_material;
    const Score mat = base_material.evaluate(pos);
    if (!net_.loaded) {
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
