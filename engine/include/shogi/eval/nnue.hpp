#pragma once

#include "shogi/eval/evaluator.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shogi {

// Dual-Perspective Material-Residual Shogi NNUE supporting:
//   - SHOGINN6 (SCReLU 384x2 + 4 Phase Heads + Sep G/+P):  (81 * 1939) -> 384x2 (SCReLU) -> 4x(32 -> 32 -> 1)
//   - SHOGINN5 (CReLU 256x2 + 4 Phase Heads + Sep G/+P):   (81 * 1939) -> 256x2 -> 4x(32 -> 32 -> 1)
//   - SHOGINN4 (HalfKP + Enemy King):                      (81 * 1615) -> 256x2 -> 32 -> 32 -> 1
//   - SHOGINN3 (legacy 3x3 King-Bucketed):                 (9 * 2344)  -> 128x2 -> 32 -> 1
// 100% pure-integer AVX2 / AVX-VNNI forward pass with zero heap allocation in incremental updates.
struct NnueNetwork {
    static constexpr int HAND_FEATS_PER_SIDE = 38; // P:18, L:4, N:4, S:4, B:2, R:2, G:4

    // --- SHOGINN3 (legacy v3) dimensions ---
    static constexpr int V3_BOARD_FEATS = 2 * 14 * SQ_NB; // 2268
    static constexpr int V3_BASE_DIM = V3_BOARD_FEATS + 2 * HAND_FEATS_PER_SIDE; // 2344
    static constexpr int V3_BUCKETS = 9;
    static constexpr int V3_INPUT_DIM = V3_BUCKETS * V3_BASE_DIM; // 21096
    static constexpr int V3_H1 = 128;

    // --- SHOGINN4 (HalfKP v4) dimensions ---
    // 9 merged non-king board piece types (P,L,N,S,G/+P/+L/+N/+S,B,R,H,D) * 2 colors + 1 enemy King
    static constexpr int V4_BOARD_FEATS = (2 * 9 + 1) * SQ_NB; // 1539
    static constexpr int V4_BASE_DIM = V4_BOARD_FEATS + 2 * HAND_FEATS_PER_SIDE; // 1615
    static constexpr int V4_BUCKETS = SQ_NB; // 81 exact oriented king squares
    static constexpr int V4_INPUT_DIM = V4_BUCKETS * V4_BASE_DIM; // 130815
    static constexpr int V4_H1 = 256;

    // --- SHOGINN5 (HalfKP v5 + separated Gold/Tokin/Promoted + 4 balanced phase output heads) ---
    // 11 non-king board piece types (P,L,N,S,G,+P,+L/+N/+S,B,R,H,D) * 2 colors + 1 enemy King
    static constexpr int V5_BOARD_FEATS = (2 * 11 + 1) * SQ_NB; // 1863
    static constexpr int V5_BASE_DIM = V5_BOARD_FEATS + 2 * HAND_FEATS_PER_SIDE; // 1939
    static constexpr int V5_BUCKETS = SQ_NB; // 81 exact oriented king squares
    static constexpr int V5_INPUT_DIM = V5_BUCKETS * V5_BASE_DIM; // 157059
    static constexpr int V5_H1 = 256;
    static constexpr int V5_OUT_BUCKETS = 4;

    // --- SHOGINN6 (SCReLU 256x2 + separated Gold/Tokin/Promoted + 4 balanced phase output heads) ---
    static constexpr int V6_BOARD_FEATS = V5_BOARD_FEATS; // 1863
    static constexpr int V6_BASE_DIM = V5_BASE_DIM;       // 1939
    static constexpr int V6_BUCKETS = V5_BUCKETS;         // 81
    static constexpr int V6_INPUT_DIM = V5_INPUT_DIM;     // 157059
    static constexpr int V6_H1 = 256;                     // Same high NPS as v5, SCReLU nonlinearity
    static constexpr int V6_OUT_BUCKETS = 4;

    // Shared upper-layer widths and max capacities
    static constexpr int H1_MAX = V6_H1; // 256
    static constexpr int H2 = 32;
    static constexpr int H3 = 32;

    // Aliases pointing to latest v6 defaults
    static constexpr int BASE_DIM = V6_BASE_DIM;
    static constexpr int NUM_BUCKETS = V6_BUCKETS;
    static constexpr int INPUT_DIM = V6_INPUT_DIM;
    static constexpr int H1 = V6_H1;

    // Pure-integer quantization constants (guaranteed overflow-free in maddubs/dpbusd)
    static constexpr int16_t QA = 127; // ClippedReLU activation range [0, 127] (uint8_t)
    static constexpr int32_t QB = 64;  // Hidden int8 weight scale ([-127, 127])
    static constexpr int32_t QC = 64;  // Output int16 weight scale
    static constexpr float OUTPUT_SCALE = 400.0f;

    struct OutputHead {
        alignas(32) std::array<std::array<int8_t, 2 * H1_MAX>, H2> l1_weights{};
        alignas(32) std::array<int32_t, H2> l1_bias{};
        alignas(32) std::array<std::array<int8_t, H2>, H3> l2_weights_hidden{};
        alignas(32) std::array<int32_t, H3> l2_bias_hidden{};
        alignas(32) std::array<int16_t, H3> l2_weights{};
        int32_t l2_bias = 0;
    };

    uint32_t version = 6; // 3 = SHOGINN3, 4 = SHOGINN4, 5 = SHOGINN5, 6 = SHOGINN6 (SCReLU 384x2)
    int h1 = V6_H1;
    int num_buckets = V6_BUCKETS;
    int base_dim = V6_BASE_DIM;
    int num_out_buckets = V6_OUT_BUCKETS;

    // Feature Transformer: (num_buckets * base_dim) * h1 int16 weights + bias
    std::vector<int16_t> ft_weights;
    alignas(32) std::array<int16_t, H1_MAX> ft_bias{};

    // Phase-specialized output heads (size = 1 for v3/v4, size = 4 for v5/v6)
    std::vector<OutputHead> heads;

    bool loaded = false;

    explicit NnueNetwork(uint32_t ver = 6);
    void init_zero(uint32_t ver = 6);
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    // --- SHOGINN5 (Endgame-Sharpened HalfKP + 8 Phase Heads) feature indexing ---
    static int v5_phase_bucket(const Position& pos); // [0..7] opening -> deep endgame
    static int v5_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq); // -1 for own king
    static int v5_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based);
    static int v5_feature(int bucket, int base_feat) {
        return bucket * V5_BASE_DIM + base_feat;
    }
    static int extract_v5_base_features(const Position& pos, Color perspective, int* out_buf);
    static int extract_v5_features(const Position& pos, Color perspective, int* out_buf);

    // --- SHOGINN4 (HalfKP + Enemy King) feature indexing ---
    static int hkp_king_bucket(Color perspective, Square king_sq); // [0..80]
    static int hkp_region_bucket(int king_bucket_0_80);            // [0..8] 3x3 region for factorizer
    static int hkp_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq); // -1 for own king
    static int hkp_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based);
    static int hkp_feature(int bucket, int base_feat) {
        return bucket * V4_BASE_DIM + base_feat;
    }
    static int extract_hkp_base_features(const Position& pos, Color perspective, int* out_buf);
    static int extract_hkp_features(const Position& pos, Color perspective, int* out_buf);

    // --- SHOGINN3 (legacy 3x3) feature indexing ---
    static int v3_king_bucket(Color perspective, Square king_sq); // [0..8]
    static int v3_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq);
    static int v3_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based);
    static int v3_feature(int bucket, int base_feat) {
        return bucket * V3_BASE_DIM + base_feat;
    }
    static int extract_v3_features(const Position& pos, Color perspective, int* out_buf);
};

class NnueEvaluator final : public IEvaluator {
public:
    NnueEvaluator();
    explicit NnueEvaluator(std::shared_ptr<const NnueNetwork> shared_net);

    std::string_view name() const override { return "nnue"; }
    Score evaluate(const Position& pos) const override;

    void on_set_position(const Position& pos) override;
    void on_do_move(const Position& pos, Move m) override;
    void on_undo_move(const Position& pos, Move m) override;

    bool load_weights(const std::string& path) override;
    bool is_loaded() const { return net_ && net_->loaded; }
    std::unique_ptr<IEvaluator> clone() const override;

    // Exposed for unit testing exact AVX2/VNNI vs scalar parity
    Score forward_scalar_debug(const Position& pos) const;

private:
    struct Accumulator {
        alignas(32) std::array<int16_t, NnueNetwork::H1_MAX> v[COLOR_NB];
        int bucket[COLOR_NB] = {0, 0};
        Key piece_key = 0;
        Score material_black = 0;
        int16_t phase_progress = 0;
        bool computed[COLOR_NB] = {false, false};
        Move dirty_move = Move::none();
        Color dirty_us = BLACK;
        uint8_t dirty_drop_prev_cnt = 0;
        uint8_t dirty_cap_new_cnt = 0;
    };

    void refresh_perspective(const Position& pos, Color persp, Accumulator& acc) const;
    void refresh_accumulator(const Position& pos, Accumulator& acc) const;
    void ensure_computed(const Position& pos) const;
    void apply_dirty_move(const Accumulator& prev, Accumulator& cur, Color persp) const;
    void add_feature(int16_t* acc, int feat_idx) const;
    Score forward_from_accumulator(const Accumulator& acc, Color side_to_move, int phase_bucket) const;

    std::shared_ptr<const NnueNetwork> net_;
    static constexpr int STACK_SIZE = 256;
    mutable std::vector<Accumulator> stack_;
    int top_ = -1;
};

} // namespace shogi
