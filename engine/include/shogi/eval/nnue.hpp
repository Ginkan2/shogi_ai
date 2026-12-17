#pragma once

#include "shogi/eval/evaluator.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace shogi {

// Dual-Perspective Shogi NNUE (2344 -> 128x2 -> 32 -> 1)
// - Feature set per perspective (Black view & 180-deg rotated White view):
//     Board pieces: 2 (us/them) * 14 (PieceType 1..14) * 81 squares = 2268
//     Hand pieces (thermometer): 2 (us/them) * (18+4+4+4+2+2+4 = 38) = 76
//     Total INPUT_DIM = 2344
// - Layer 1 (Feature Transformer): int16 weights/biases, O(1) incremental accumulator with AVX2
// - Activation: Clipped ReLU (CReLU)
// - Layer 2 (256 -> 32) & Layer 3 (32 -> 1): float32/int16 AVX2 SIMD inference
struct NnueNetwork {
    static constexpr int BOARD_FEATS = 2 * 14 * SQ_NB; // 2268
    static constexpr int HAND_FEATS_PER_SIDE = 38;     // P:18, L:4, N:4, S:4, B:2, R:2, G:4
    static constexpr int INPUT_DIM = BOARD_FEATS + 2 * HAND_FEATS_PER_SIDE; // 2344
    static constexpr int H1 = 128;
    static constexpr int H2 = 32;

    static constexpr int16_t QA = 256; // Feature transformer quantization scale
    static constexpr float OUTPUT_SCALE = 400.0f;

    // Layer 1 (quantized int16 for ultra-fast AVX2 incremental updates)
    // Layout: ft_weights[feat * H1 + j]
    std::vector<int16_t> ft_weights; // INPUT_DIM * H1
    alignas(32) std::array<int16_t, H1> ft_bias{};

    // Layer 2: (2 * H1) -> H2 (float32, 32-byte aligned for AVX2 FMA)
    alignas(32) std::array<std::array<float, 2 * H1>, H2> l1_weights{};
    alignas(32) std::array<float, H2> l1_bias{};

    // Layer 3: H2 -> 1
    alignas(32) std::array<float, H2> l2_weights{};
    float l2_bias = 0.0f;

    bool loaded = false;

    NnueNetwork();
    void init_zero();
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    // Feature index helpers (perspective c: BLACK=normal, WHITE=180-deg rotated)
    static int board_feature_index(Color perspective, Color piece_color, PieceType pt, Square sq);
    static int hand_feature_index(Color perspective, Color hand_color, PieceType pt, int count_1based);
    static void extract_features(const Position& pos, Color perspective, std::vector<int>& out);
};

class NnueEvaluator final : public IEvaluator {
public:
    NnueEvaluator();

    std::string_view name() const override { return "nnue"; }
    Score evaluate(const Position& pos) const override;

    void on_set_position(const Position& pos) override;
    void on_do_move(const Position& pos, Move m) override;
    void on_undo_move(const Position& pos, Move m) override;

    bool load_weights(const std::string& path) override;
    bool is_loaded() const { return net_.loaded; }

private:
    struct Accumulator {
        alignas(32) std::array<int16_t, NnueNetwork::H1> v[COLOR_NB];
        Key piece_key = 0;
    };

    void refresh_accumulator(const Position& pos, Accumulator& acc) const;
    void add_feature(int16_t* acc, int feat_idx) const;
    void sub_feature(int16_t* acc, int feat_idx) const;
    Score forward_from_accumulator(const Accumulator& acc, Color side_to_move) const;

    NnueNetwork net_;
    static constexpr int STACK_SIZE = 256;
    std::vector<Accumulator> stack_;
    int top_ = -1;
};

} // namespace shogi
