#pragma once

#include "shogi/eval/evaluator.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shogi {

// King-Bucketed Dual-Perspective Material-Residual Shogi NNUE (SHOGINN3)
// Architecture: (9 king buckets * 2344) -> 128x2 (int16 FT) -> 32 (int8 AVX2/VNNI) -> 1 (int16)
// - 3x3 King buckets capture Shogi castle/enclosure geometry (矢倉/美濃/穴熊/居玉/入玉)
// - 100% pure-integer AVX2 / AVX-VNNI forward pass (zero float ops in inference)
// - O(1) incremental accumulator on >97% of moves; single-perspective refresh on bucket change
struct NnueNetwork {
    static constexpr int BOARD_FEATS = 2 * 14 * SQ_NB; // 2268
    static constexpr int HAND_FEATS_PER_SIDE = 38;     // P:18, L:4, N:4, S:4, B:2, R:2, G:4
    static constexpr int BASE_DIM = BOARD_FEATS + 2 * HAND_FEATS_PER_SIDE; // 2344
    static constexpr int NUM_BUCKETS = 9;              // 3x3 king grid
    static constexpr int INPUT_DIM = NUM_BUCKETS * BASE_DIM; // 21096
    static constexpr int H1 = 128;
    static constexpr int H2 = 32;

    // Pure-integer quantization constants (guaranteed overflow-free in maddubs/dpbusd)
    static constexpr int16_t QA = 127; // FT activation range [0, 127] (uint8_t)
    static constexpr int32_t QB = 64;  // L1 weight scale (int8_t in [-127, 127])
    static constexpr int32_t QC = 64;  // L2 weight scale (int16_t)
    static constexpr float OUTPUT_SCALE = 400.0f;

    // Layer 1 (Feature Transformer): int16 weights/biases
    std::vector<int16_t> ft_weights; // INPUT_DIM * H1
    alignas(32) std::array<int16_t, H1> ft_bias{};

    // Layer 2: (2 * H1) -> H2 (quantized int8 weights, int32 biases scaled by QA * QB)
    alignas(32) std::array<std::array<int8_t, 2 * H1>, H2> l1_weights{};
    alignas(32) std::array<int32_t, H2> l1_bias{};

    // Layer 3: H2 -> 1 (quantized int16 weights scaled by QC, int32 bias scaled by QA * QC)
    alignas(32) std::array<int16_t, H2> l2_weights{};
    int32_t l2_bias = 0;

    bool loaded = false;

    NnueNetwork();
    void init_zero();
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    // King bucket index in [0..8] for perspective `persp` (3x3 board grid)
    static int king_bucket(Color perspective, Square king_sq);

    // Base feature index in [0..BASE_DIM-1] (bucket-independent)
    static int base_board_feature(Color perspective, Color piece_color, PieceType pt, Square sq);
    static int base_hand_feature(Color perspective, Color hand_color, PieceType pt, int count_1based);

    // Bucketed feature index in [0..INPUT_DIM-1]
    static int bucketed_feature(int bucket, int base_feat) {
        return bucket * BASE_DIM + base_feat;
    }

    static void extract_base_features(const Position& pos, Color perspective, std::vector<int>& out);
    static void extract_features(const Position& pos, Color perspective, std::vector<int>& out);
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
        alignas(32) std::array<int16_t, NnueNetwork::H1> v[COLOR_NB];
        int bucket[COLOR_NB] = {0, 0};
        Key piece_key = 0;
    };

    void refresh_perspective(const Position& pos, Color persp, Accumulator& acc) const;
    void refresh_accumulator(const Position& pos, Accumulator& acc) const;
    void add_feature(int16_t* acc, int feat_idx) const;
    void sub_feature(int16_t* acc, int feat_idx) const;
    Score forward_from_accumulator(const Accumulator& acc, Color side_to_move) const;

    std::shared_ptr<const NnueNetwork> net_;
    static constexpr int STACK_SIZE = 256;
    std::vector<Accumulator> stack_;
    int top_ = -1;
};

} // namespace shogi
