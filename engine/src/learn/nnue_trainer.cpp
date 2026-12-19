#include "shogi/learn/trainer.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/eval/nnue.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace shogi {

namespace {

constexpr int BASE_DIM = NnueNetwork::V5_BASE_DIM;     // 1939 (separated Gold / Tokin / +LNS)
constexpr int NUM_REGIONS = 9;                       // 3x3 king grid
constexpr int REGION_DIM = NUM_REGIONS * BASE_DIM;   // 17451
constexpr int NUM_BUCKETS = NnueNetwork::V5_BUCKETS; // 81 exact king squares
constexpr int HKP_DIM = NnueNetwork::V5_INPUT_DIM;   // 157059
constexpr int H1 = NnueNetwork::V5_H1;               // 256 (CReLU)
constexpr int H2 = NnueNetwork::H2;                  // 32
constexpr int H3 = NnueNetwork::H3;                  // 32
constexpr int OUT_BUCKETS = NnueNetwork::V5_OUT_BUCKETS; // 4 phase-specialized output heads
constexpr float SCALE = NnueNetwork::OUTPUT_SCALE;
constexpr float SIGMOID_K = 600.0f;

inline uint8_t mirror_sq(uint8_t sq) {
    const uint8_t f = sq / 9U;
    const uint8_t r = sq % 9U;
    return static_cast<uint8_t>((8U - f) * 9U + r);
}

inline uint16_t mirror_feat(uint16_t f) {
    if (f >= static_cast<uint16_t>(NnueNetwork::V6_BOARD_FEATS)) {
        return f; // Hand features are file-invariant
    }
    const uint16_t plane = f / 81U;
    const uint8_t sq = static_cast<uint8_t>(f % 81U);
    return static_cast<uint16_t>(plane * 81U + mirror_sq(sq));
}

inline float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline void vec_add_256(float* dst, const float* src) {
#ifdef __AVX2__
    for (int i = 0; i < H1; i += 8) {
        __m256 a = _mm256_loadu_ps(dst + i);
        __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
#else
    for (int i = 0; i < H1; ++i) dst[i] += src[i];
#endif
}

inline void vec_add3_256(float* dst, const float* a, const float* b, const float* c) {
#ifdef __AVX2__
    for (int i = 0; i < H1; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vc = _mm256_loadu_ps(c + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_add_ps(vd, va), _mm256_add_ps(vb, vc)));
    }
#else
    for (int i = 0; i < H1; ++i) dst[i] += a[i] + b[i] + c[i];
#endif
}

inline float dot_f32_512(const float* a, const float* b) {
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    for (int i = 0; i < 2 * H1; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#ifdef __FMA__
        sum = _mm256_fmadd_ps(va, vb, sum);
#else
        sum = _mm256_add_ps(sum, _mm256_mul_ps(va, vb));
#endif
    }
    __m128 low = _mm256_castps256_ps128(sum);
    __m128 high = _mm256_extractf128_ps(sum, 1);
    __m128 s4 = _mm_add_ps(low, high);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
#else
    float sum = 0.0f;
    for (int i = 0; i < 2 * H1; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void fmadd_row_512(float* gw, float* dh, const float* w, const float* h, float dz) {
#ifdef __AVX2__
    const __m256 vdz = _mm256_set1_ps(dz);
    for (int i = 0; i < 2 * H1; i += 8) {
        __m256 vh = _mm256_loadu_ps(h + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        __m256 vgw = _mm256_loadu_ps(gw + i);
        __m256 vdh = _mm256_loadu_ps(dh + i);
#ifdef __FMA__
        _mm256_storeu_ps(gw + i, _mm256_fmadd_ps(vdz, vh, vgw));
        _mm256_storeu_ps(dh + i, _mm256_fmadd_ps(vdz, vw, vdh));
#else
        _mm256_storeu_ps(gw + i, _mm256_add_ps(vgw, _mm256_mul_ps(vdz, vh)));
        _mm256_storeu_ps(dh + i, _mm256_add_ps(vdh, _mm256_mul_ps(vdz, vw)));
#endif
    }
#else
    for (int i = 0; i < 2 * H1; ++i) {
        gw[i] += dz * h[i];
        dh[i] += dz * w[i];
    }
#endif
}

// Flat-pooled sample representation: 28 bytes/sample, zero per-sample heap allocations
struct SampleMeta {
    uint32_t us_off = 0;
    uint32_t them_off = 0;
    uint8_t us_len = 0;
    uint8_t them_len = 0;
    uint8_t ksq_us = 0;
    uint8_t ksq_them = 0;
    uint16_t ply = 1;
    uint8_t phase_bucket = 0;
    float mat_cp = 0.0f;
    float score_cp = 0.0f;
    float result = 0.5f;
};

struct Dataset {
    std::vector<SampleMeta> samples;
    std::vector<uint16_t> feat_pool;
};

struct HeadTensors {
    std::array<std::array<float, 2 * H1>, H2> w2{};
    std::array<float, H2> b2{};
    std::array<std::array<float, H2>, H3> w3{};
    std::array<float, H3> b3{};
    std::array<float, H3> w4{};
    float b4 = 0.0f;

    void zero() {
        for (auto& r : w2) r.fill(0.0f);
        b2.fill(0.0f);
        for (auto& r : w3) r.fill(0.0f);
        b3.fill(0.0f);
        w4.fill(0.0f);
        b4 = 0.0f;
    }
};

// Small dense tensors (~5.1 MB total per thread)
// Factorized output heads: eff_head[b] = head_shared + heads[b] (smooth phase specialization, zero boundary cliff)
struct SmallTensors {
    std::vector<float> w_global; // BASE_DIM * H1 (1939 * 256)
    std::array<float, H1> b1{};
    HeadTensors head_shared{};
    std::array<HeadTensors, OUT_BUCKETS> heads{};

    SmallTensors() : w_global(static_cast<size_t>(BASE_DIM) * H1, 0.0f) {}

    void zero() {
        std::fill(w_global.begin(), w_global.end(), 0.0f);
        b1.fill(0.0f);
        head_shared.zero();
        for (auto& h : heads) h.zero();
    }
};

inline void fuse_heads(const SmallTensors& sm, std::array<HeadTensors, OUT_BUCKETS>& eff) {
    const HeadTensors& sh = sm.head_shared;
    for (int b = 0; b < OUT_BUCKETS; ++b) {
        const HeadTensors& dl = sm.heads[b];
        HeadTensors& out = eff[b];
        for (int j = 0; j < H2; ++j) {
            for (int c = 0; c < 2 * H1; ++c) out.w2[j][c] = sh.w2[j][c] + dl.w2[j][c];
            out.b2[j] = sh.b2[j] + dl.b2[j];
        }
        for (int r = 0; r < H3; ++r) {
            for (int j = 0; j < H2; ++j) out.w3[r][j] = sh.w3[r][j] + dl.w3[r][j];
            out.b3[r] = sh.b3[r] + dl.b3[r];
            out.w4[r] = sh.w4[r] + dl.w4[r];
        }
        out.b4 = sh.b4 + dl.b4;
    }
}

// Full 3-Level Virtual Factorizer weights for SHOGINN4 (HalfKP + Enemy King):
//   W_eff(k, f) = w_global[f] + w_region[region(k), f] + w_hkp[k, f]
struct ModelWeights {
    SmallTensors sm;
    std::vector<float> w_region; // REGION_DIM * H1 (14.9 MB)
    std::vector<float> w_hkp;    // HKP_DIM * H1    (134.0 MB)

    ModelWeights()
        : w_region(static_cast<size_t>(REGION_DIM) * H1, 0.0f),
          w_hkp(static_cast<size_t>(HKP_DIM) * H1, 0.0f) {}
};

void adamw_step_range(float* p, float* m, float* v, const float* g, size_t n,
                      float inv_batch, float lr, float wd, float bc1, float bc2,
                      float clamp_abs = 0.0f) {
    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS = 1e-8f;
    const float inv_bc1 = 1.0f / bc1;
    const float inv_bc2 = 1.0f / bc2;
    for (size_t i = 0; i < n; ++i) {
        const float gi = g[i] * inv_batch;
        const float mi = BETA1 * m[i] + (1.0f - BETA1) * gi;
        const float vi = BETA2 * v[i] + (1.0f - BETA2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const float mh = mi * inv_bc1;
        const float vh = vi * inv_bc2;
        float val = p[i] - lr * (mh / (std::sqrt(vh) + EPS) + wd * p[i]);
        if (clamp_abs > 0.0f) {
            val = std::clamp(val, -clamp_abs, clamp_abs);
        }
        p[i] = val;
    }
}

// Sparse AdamW update for a single H1-wide embedding row with exact lazy weight decay
// and configurable epsilon (prevents single-sample Adam step blowup on rare HalfKP rows).
void adamw_sparse_row(float* p, float* m, float* v, float* g,
                      float inv_batch, float lr, float wd, float lazy_decay,
                      float bc1, float bc2, float eps, float clamp_abs) {
    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    const float inv_bc1 = 1.0f / bc1;
    const float inv_bc2 = 1.0f / bc2;
    for (int i = 0; i < H1; ++i) {
        const float gi = g[i] * inv_batch;
        g[i] = 0.0f;
        const float pi = p[i] * lazy_decay;
        const float mi = BETA1 * m[i] + (1.0f - BETA1) * gi;
        const float vi = BETA2 * v[i] + (1.0f - BETA2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const float mh = mi * inv_bc1;
        const float vh = vi * inv_bc2;
        float val = pi - lr * (mh / (std::sqrt(vh) + eps) + wd * pi);
        val = std::clamp(val, -clamp_abs, clamp_abs);
        p[i] = val;
    }
}

float forward_backward_sample(const Dataset& ds,
                              size_t sample_idx,
                              const ModelWeights& w,
                              const std::array<HeadTensors, OUT_BUCKETS>& eff_heads,
                              float result_lambda,
                              bool mirror,
                              SmallTensors* sm_grad,
                              float* out_daus,
                              float* out_dath,
                              float* out_mae_cp = nullptr,
                              float sample_weight = 1.0f) {
    const SampleMeta& s = ds.samples[sample_idx];
    const uint16_t* us_feats = ds.feat_pool.data() + s.us_off;
    const uint16_t* them_feats = ds.feat_pool.data() + s.them_off;

    const uint8_t ksq_u = mirror ? mirror_sq(s.ksq_us) : s.ksq_us;
    const uint8_t ksq_t = mirror ? mirror_sq(s.ksq_them) : s.ksq_them;
    const int reg_us = NnueNetwork::hkp_region_bucket(ksq_u);
    const int reg_th = NnueNetwork::hkp_region_bucket(ksq_t);
    const size_t reg_off_us = static_cast<size_t>(reg_us) * BASE_DIM;
    const size_t reg_off_th = static_cast<size_t>(reg_th) * BASE_DIM;
    const size_t hkp_off_us = static_cast<size_t>(ksq_u) * BASE_DIM;
    const size_t hkp_off_th = static_cast<size_t>(ksq_t) * BASE_DIM;

    alignas(32) std::array<float, H1> a_us = w.sm.b1;
    alignas(32) std::array<float, H1> a_th = w.sm.b1;

    for (uint8_t k = 0; k < s.us_len; ++k) {
        const size_t f = mirror ? static_cast<size_t>(mirror_feat(us_feats[k])) : static_cast<size_t>(us_feats[k]);
        vec_add3_256(a_us.data(),
                     w.sm.w_global.data() + f * H1,
                     w.w_region.data() + (reg_off_us + f) * H1,
                     w.w_hkp.data() + (hkp_off_us + f) * H1);
    }
    for (uint8_t k = 0; k < s.them_len; ++k) {
        const size_t f = mirror ? static_cast<size_t>(mirror_feat(them_feats[k])) : static_cast<size_t>(them_feats[k]);
        vec_add3_256(a_th.data(),
                     w.sm.w_global.data() + f * H1,
                     w.w_region.data() + (reg_off_th + f) * H1,
                     w.w_hkp.data() + (hkp_off_th + f) * H1);
    }

    // CReLU: clamp(x, 0, 1) on dual-perspective Feature Transformer
    alignas(32) std::array<float, 2 * H1> h1;
    for (int i = 0; i < H1; ++i) {
        h1[i] = std::clamp(a_us[i], 0.0f, 1.0f);
        h1[H1 + i] = std::clamp(a_th[i], 0.0f, 1.0f);
    }

    const HeadTensors& hd = eff_heads[s.phase_bucket];

    // L1: 768 -> 32 (phase-specialized head)
    std::array<float, H2> z2;
    std::array<float, H2> h2;
    for (int j = 0; j < H2; ++j) {
        const float sum = hd.b2[j] + dot_f32_512(hd.w2[j].data(), h1.data());
        z2[j] = sum;
        h2[j] = std::clamp(sum, 0.0f, 1.0f);
    }

    // L2: 32 -> 32
    std::array<float, H3> z3;
    std::array<float, H3> h3;
    float out = hd.b4;
    for (int k = 0; k < H3; ++k) {
        float sum = hd.b3[k];
        const float* row = hd.w3[k].data();
        for (int j = 0; j < H2; ++j) sum += row[j] * h2[j];
        z3[k] = sum;
        h3[k] = std::clamp(sum, 0.0f, 1.0f);
        out += hd.w4[k] * h3[k];
    }

    const float pred_cp = s.mat_cp + out * SCALE;
    const float pred_prob = sigmoid(pred_cp / SIGMOID_K);
    const float score_prob = sigmoid(s.score_cp / SIGMOID_K);
    const float target_prob = (1.0f - result_lambda) * score_prob + result_lambda * s.result;
    const float diff = pred_prob - target_prob;
    const float loss = diff * diff;

    if (out_mae_cp != nullptr) {
        *out_mae_cp = std::abs(pred_cp - s.score_cp);
    }

    if (sm_grad != nullptr) {
        HeadTensors& ghd = sm_grad->heads[s.phase_bucket];
        const float d_out = 2.0f * diff * pred_prob * (1.0f - pred_prob) * (SCALE / SIGMOID_K) * sample_weight;
        ghd.b4 += d_out;

        // Backprop L3 -> L2 (32 -> 32)
        std::array<float, H2> d_h2{};
        for (int k = 0; k < H3; ++k) {
            ghd.w4[k] += d_out * h3[k];
            if (z3[k] > 0.0f && z3[k] < 1.0f) {
                const float dz3 = d_out * hd.w4[k];
                ghd.b3[k] += dz3;
                float* gw3 = ghd.w3[k].data();
                const float* w3row = hd.w3[k].data();
                for (int j = 0; j < H2; ++j) {
                    gw3[j] += dz3 * h2[j];
                    d_h2[j] += dz3 * w3row[j];
                }
            }
        }

        // Backprop L1 (32 -> 768)
        alignas(32) std::array<float, 2 * H1> d_h1{};
        for (int j = 0; j < H2; ++j) {
            if (z2[j] > 0.0f && z2[j] < 1.0f) {
                const float dz2 = d_h2[j];
                ghd.b2[j] += dz2;
                fmadd_row_512(ghd.w2[j].data(), d_h1.data(), hd.w2[j].data(), h1.data(), dz2);
            }
        }

        // Backprop CReLU FT activations
        for (int i = 0; i < H1; ++i) {
            const float gu = (a_us[i] > 0.0f && a_us[i] < 1.0f) ? d_h1[i] : 0.0f;
            const float gt = (a_th[i] > 0.0f && a_th[i] < 1.0f) ? d_h1[H1 + i] : 0.0f;
            out_daus[i] = gu;
            out_dath[i] = gt;
            sm_grad->b1[i] += gu + gt;
        }

        // Accumulate dense global embedding gradients immediately
        for (uint8_t k = 0; k < s.us_len; ++k) {
            const size_t f = mirror ? static_cast<size_t>(mirror_feat(us_feats[k])) : static_cast<size_t>(us_feats[k]);
            vec_add_256(sm_grad->w_global.data() + f * H1, out_daus);
        }
        for (uint8_t k = 0; k < s.them_len; ++k) {
            const size_t f = mirror ? static_cast<size_t>(mirror_feat(them_feats[k])) : static_cast<size_t>(them_feats[k]);
            vec_add_256(sm_grad->w_global.data() + f * H1, out_dath);
        }
    }

    return loss;
}

bool load_dataset(const std::string& path, Dataset& ds) {
    std::ifstream ifs(path);
    if (!ifs) return false;

    static const MaterialEvaluator mat_eval;
    Position pos;
    StateInfo st;
    int tmp_feats[64];
    std::string line;

    ds.samples.clear();
    ds.feat_pool.clear();
    ds.samples.reserve(1000000);
    ds.feat_pool.reserve(76000000);

    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;

        const std::string sfen = line.substr(0, t1);
        const float score_cp = std::stof(line.substr(t1 + 1, t2 - t1 - 1));
        const float result = std::stof(line.substr(t2 + 1));

        if (!pos.set_sfen(sfen, st)) continue;

        SampleMeta s;
        s.ply = static_cast<uint16_t>(std::clamp(pos.game_ply(), 1, 65535));
        s.phase_bucket = static_cast<uint8_t>(NnueNetwork::v5_phase_bucket(pos));
        s.mat_cp = static_cast<float>(mat_eval.evaluate(pos));
        s.score_cp = score_cp;
        s.result = result;

        const Color us = pos.side_to_move();
        s.ksq_us = static_cast<uint8_t>(NnueNetwork::hkp_king_bucket(us, pos.king_square(us)));
        s.ksq_them = static_cast<uint8_t>(NnueNetwork::hkp_king_bucket(~us, pos.king_square(~us)));

        s.us_off = static_cast<uint32_t>(ds.feat_pool.size());
        const int n_us = NnueNetwork::extract_v5_base_features(pos, us, tmp_feats);
        s.us_len = static_cast<uint8_t>(n_us);
        for (int i = 0; i < n_us; ++i) ds.feat_pool.push_back(static_cast<uint16_t>(tmp_feats[i]));

        s.them_off = static_cast<uint32_t>(ds.feat_pool.size());
        const int n_th = NnueNetwork::extract_v5_base_features(pos, ~us, tmp_feats);
        s.them_len = static_cast<uint8_t>(n_th);
        for (int i = 0; i < n_th; ++i) ds.feat_pool.push_back(static_cast<uint16_t>(tmp_feats[i]));

        ds.samples.push_back(s);
    }
    return !ds.samples.empty();
}

} // namespace

TrainStats run_nnue_training(const TrainConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    TrainStats stats;

    Dataset ds;
    if (!load_dataset(cfg.data_path, ds)) {
        std::cerr << "Error: failed to load training samples from " << cfg.data_path << '\n';
        return stats;
    }

    const size_t total_n = ds.samples.size();
    const size_t val_n = std::max<size_t>(1, static_cast<size_t>(total_n * cfg.val_ratio));
    const size_t train_n = (total_n > val_n) ? (total_n - val_n) : total_n;
    stats.train_samples = train_n;
    stats.val_samples = total_n - train_n;

    // Shuffle indices once before splitting train/val so validation reflects all generations uniformly
    std::mt19937_64 rng(cfg.seed);
    std::vector<size_t> all_idx(total_n);
    std::iota(all_idx.begin(), all_idx.end(), 0);
    std::shuffle(all_idx.begin(), all_idx.end(), rng);
    std::vector<size_t> order(all_idx.begin(), all_idx.begin() + static_cast<ptrdiff_t>(train_n));
    std::vector<size_t> val_order(all_idx.begin() + static_cast<ptrdiff_t>(train_n), all_idx.end());

    ModelWeights w;
    ModelWeights adam_m;
    ModelWeights adam_v;

    // Initialize factorizer + 3-layer residual weights
    {
        std::normal_distribution<float> dg(0.0f, 0.03f);
        for (float& x : w.sm.w_global) x = dg(rng);
        // Region & exact-king-square deltas start at 0 so early steps share knowledge via w_global
        std::fill(w.w_region.begin(), w.w_region.end(), 0.0f);
        std::fill(w.w_hkp.begin(), w.w_hkp.end(), 0.0f);
        w.sm.b1.fill(0.05f);

        std::normal_distribution<float> d2(0.0f, std::sqrt(1.0f / static_cast<float>(2 * H1)));
        std::normal_distribution<float> d3(0.0f, std::sqrt(1.0f / static_cast<float>(H2)));
        std::normal_distribution<float> d4(0.0f, 0.05f);
        // Shared output head learns global structure; per-phase deltas start at 0 for smooth specialization
        HeadTensors& sh = w.sm.head_shared;
        for (auto& row : sh.w2) {
            for (float& x : row) x = std::clamp(d2(rng), -1.9f, 1.9f);
        }
        sh.b2.fill(0.05f);
        for (auto& row : sh.w3) {
            for (float& x : row) x = std::clamp(d3(rng), -1.9f, 1.9f);
        }
        sh.b3.fill(0.05f);
        for (float& x : sh.w4) x = d4(rng);
        sh.b4 = 0.0f;
        for (int b = 0; b < OUT_BUCKETS; ++b) {
            w.sm.heads[b].zero();
        }
    }

    const int num_threads = std::clamp(cfg.threads, 1, 16);
    const size_t batch_cap = static_cast<size_t>(std::max(1, cfg.batch_size));

    // Per-thread small dense gradients (~1.7 MB each)
    std::vector<SmallTensors> thread_sm_grads(static_cast<size_t>(num_threads));

    // Per-batch FT activation gradients & mirror flags for Phase 2 disjoint sparse scatter
    std::vector<float> batch_daus(batch_cap * H1, 0.0f);
    std::vector<float> batch_dath(batch_cap * H1, 0.0f);
    std::vector<uint8_t> batch_mirror(batch_cap, 0);

    // Single shared scratch buffers partitioned across threads by disjoint region / king-square ranges
    std::vector<float> g_region(static_cast<size_t>(REGION_DIM) * H1, 0.0f);
    std::vector<float> g_hkp(static_cast<size_t>(HKP_DIM) * H1, 0.0f);
    std::vector<uint8_t> region_mark(REGION_DIM, 0);
    std::vector<uint8_t> hkp_mark(HKP_DIM, 0);

    // Per-row sparse AdamW step counters & lazy weight-decay timestamps
    std::vector<uint32_t> region_step(REGION_DIM, 0);
    std::vector<uint32_t> region_last(REGION_DIM, 0);
    std::vector<uint32_t> hkp_step(HKP_DIM, 0);
    std::vector<uint32_t> hkp_last(HKP_DIM, 0);

    // Precompute disjoint [k0, k1) king-square ranges and [r0, r1) region ranges per thread
    std::vector<int> k_ranges(static_cast<size_t>(num_threads + 1));
    std::vector<int> r_ranges(static_cast<size_t>(num_threads + 1));
    for (int t = 0; t <= num_threads; ++t) {
        k_ranges[static_cast<size_t>(t)] = (NUM_BUCKETS * t) / num_threads;
        r_ranges[static_cast<size_t>(t)] = (NUM_REGIONS * t) / num_threads;
    }

    std::cout << "[TrainNNUE-v5] Loaded " << total_n << " samples (train=" << train_n
              << ", val=" << stats.val_samples
              << ") | SHOGINN5 81x1939 -> 256x2 (CReLU) -> 4x(32 -> 32 -> 1) + Shuffled-Val | threads="
              << num_threads << " | batch=" << batch_cap << " | epochs=" << cfg.epochs
              << " | open_w=" << cfg.opening_weight << " (ply<=" << cfg.opening_ply_max << ")\n"
              << std::flush;

    uint32_t global_step = 0;
    const int batches_per_epoch = std::max(1, static_cast<int>((train_n + batch_cap - 1) / batch_cap));
    const int total_steps = cfg.epochs * batches_per_epoch;

    ModelWeights best_w = w;
    float best_val_loss = 1e9f;
    float best_val_mae = 0.0f;
    int best_epoch = 0;

    // Helper to flush any pending lazy weight decay before validation or checkpoint snapshot
    auto flush_lazy_decay = [&](float cur_lr) {
        const float lr_reg = cur_lr * 0.7f;
        const float lr_hkp = cur_lr * 0.4f;
        const float wd_reg = cfg.weight_decay * 2.0f;
        const float wd_hkp = cfg.weight_decay * 4.0f;
        for (int r = 0; r < REGION_DIM; ++r) {
            if (region_last[r] > 0 && region_last[r] < global_step) {
                const uint32_t gap = global_step - region_last[r];
                const float decay = std::exp(-static_cast<float>(gap) * lr_reg * wd_reg);
                float* row = w.w_region.data() + static_cast<size_t>(r) * H1;
                for (int i = 0; i < H1; ++i) row[i] *= decay;
                region_last[r] = global_step;
            }
        }
        for (int r = 0; r < HKP_DIM; ++r) {
            if (hkp_last[r] > 0 && hkp_last[r] < global_step) {
                const uint32_t gap = global_step - hkp_last[r];
                const float decay = std::exp(-static_cast<float>(gap) * lr_hkp * wd_hkp);
                float* row = w.w_hkp.data() + static_cast<size_t>(r) * H1;
                for (int i = 0; i < H1; ++i) row[i] *= decay;
                hkp_last[r] = global_step;
            }
        }
    };

    float last_lr = cfg.lr;
    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double train_loss_sum = 0.0;

        for (size_t b_start = 0; b_start < train_n; b_start += batch_cap) {
            const size_t b_end = std::min(train_n, b_start + batch_cap);
            const size_t b_len = b_end - b_start;

            // Pre-fuse shared + phase-delta heads once per batch (no mirror distortion; keep exact Shogi file geometry)
            std::array<HeadTensors, OUT_BUCKETS> eff_heads;
            fuse_heads(w.sm, eff_heads);
            std::fill(batch_mirror.begin(), batch_mirror.begin() + static_cast<ptrdiff_t>(b_len), 0);

            // --- Phase 1: Parallel forward + backward over batch ---
            std::vector<double> t_loss(static_cast<size_t>(num_threads), 0.0);
            {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(num_threads));
                for (int t = 0; t < num_threads; ++t) {
                    const size_t local0 = (b_len * static_cast<size_t>(t)) / static_cast<size_t>(num_threads);
                    const size_t local1 = (b_len * static_cast<size_t>(t + 1)) / static_cast<size_t>(num_threads);
                    pool.emplace_back([&, t, local0, local1]() {
                        thread_sm_grads[static_cast<size_t>(t)].zero();
                        double lsum = 0.0;
                        for (size_t li = local0; li < local1; ++li) {
                            const size_t sidx = order[b_start + li];
                            const SampleMeta& sm = ds.samples[sidx];
                            float sw = 1.0f;
                            if (sm.ply <= static_cast<uint16_t>(cfg.opening_ply_max)) {
                                sw = cfg.opening_weight;
                            } else if (sm.phase_bucket >= 2) {
                                sw = 1.25f; // Gently sharpen middlegame combat & endgame output heads
                            }
                            lsum += forward_backward_sample(
                                ds, sidx, w, eff_heads, cfg.result_lambda, batch_mirror[li] != 0,
                                &thread_sm_grads[static_cast<size_t>(t)],
                                batch_daus.data() + li * H1,
                                batch_dath.data() + li * H1,
                                nullptr,
                                sw);
                        }
                        t_loss[static_cast<size_t>(t)] = lsum;
                    });
                }
                for (auto& th : pool) th.join();
            }
            for (double l : t_loss) train_loss_sum += l;

            ++global_step;
            const float progress = static_cast<float>(global_step) / static_cast<float>(std::max(1, total_steps));
            const float cur_lr = cfg.lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));
            last_lr = cur_lr;

            const float inv_b = 1.0f / static_cast<float>(b_len);
            const float bc1_dense = 1.0f - std::pow(0.9f, static_cast<float>(global_step));
            const float bc2_dense = 1.0f - std::pow(0.999f, static_cast<float>(global_step));
            const float lr_reg = cur_lr * 0.7f;
            const float lr_hkp = cur_lr * 0.4f;
            const float wd_reg = cfg.weight_decay * 2.0f;
            const float wd_hkp = cfg.weight_decay * 4.0f;
            constexpr float EPS_REG = 1e-5f;
            constexpr float EPS_HKP = 5e-5f;

            // --- Phase 2: Parallel disjoint sparse scatter + AdamW for W_region & W_hkp ---
            {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(num_threads));
                for (int t = 0; t < num_threads; ++t) {
                    const int k0 = k_ranges[static_cast<size_t>(t)];
                    const int k1 = k_ranges[static_cast<size_t>(t + 1)];
                    const int r0 = r_ranges[static_cast<size_t>(t)];
                    const int r1 = r_ranges[static_cast<size_t>(t + 1)];

                    pool.emplace_back([&, k0, k1, r0, r1]() {
                        std::vector<int> touched_reg;
                        std::vector<int> touched_hkp;
                        touched_reg.reserve(2048);
                        touched_hkp.reserve(8192);

                        for (size_t li = 0; li < b_len; ++li) {
                            const SampleMeta& s = ds.samples[order[b_start + li]];
                            const bool mir = (batch_mirror[li] != 0);
                            const uint8_t ksq_u = mir ? mirror_sq(s.ksq_us) : s.ksq_us;
                            const uint8_t ksq_t = mir ? mirror_sq(s.ksq_them) : s.ksq_them;
                            const float* gu = batch_daus.data() + li * H1;
                            const float* gt = batch_dath.data() + li * H1;

                            // W_region scatter for owned [r0, r1)
                            if (r0 < r1) {
                                const int reg_u = NnueNetwork::hkp_region_bucket(ksq_u);
                                if (reg_u >= r0 && reg_u < r1) {
                                    const uint16_t* uf = ds.feat_pool.data() + s.us_off;
                                    const int base_row = reg_u * BASE_DIM;
                                    for (uint8_t j = 0; j < s.us_len; ++j) {
                                        const uint16_t fj = mir ? mirror_feat(uf[j]) : uf[j];
                                        const int row = base_row + fj;
                                        if (!region_mark[row]) {
                                            region_mark[row] = 1;
                                            touched_reg.push_back(row);
                                        }
                                        vec_add_256(g_region.data() + static_cast<size_t>(row) * H1, gu);
                                    }
                                }
                                const int reg_t = NnueNetwork::hkp_region_bucket(ksq_t);
                                if (reg_t >= r0 && reg_t < r1) {
                                    const uint16_t* tf = ds.feat_pool.data() + s.them_off;
                                    const int base_row = reg_t * BASE_DIM;
                                    for (uint8_t j = 0; j < s.them_len; ++j) {
                                        const uint16_t fj = mir ? mirror_feat(tf[j]) : tf[j];
                                        const int row = base_row + fj;
                                        if (!region_mark[row]) {
                                            region_mark[row] = 1;
                                            touched_reg.push_back(row);
                                        }
                                        vec_add_256(g_region.data() + static_cast<size_t>(row) * H1, gt);
                                    }
                                }
                            }

                            // W_hkp scatter for owned king squares [k0, k1)
                            if (ksq_u >= k0 && ksq_u < k1) {
                                const uint16_t* uf = ds.feat_pool.data() + s.us_off;
                                const int base_row = static_cast<int>(ksq_u) * BASE_DIM;
                                for (uint8_t j = 0; j < s.us_len; ++j) {
                                    const uint16_t fj = mir ? mirror_feat(uf[j]) : uf[j];
                                    const int row = base_row + fj;
                                    if (!hkp_mark[row]) {
                                        hkp_mark[row] = 1;
                                        touched_hkp.push_back(row);
                                    }
                                    vec_add_256(g_hkp.data() + static_cast<size_t>(row) * H1, gu);
                                }
                            }
                            if (ksq_t >= k0 && ksq_t < k1) {
                                const uint16_t* tf = ds.feat_pool.data() + s.them_off;
                                const int base_row = static_cast<int>(ksq_t) * BASE_DIM;
                                for (uint8_t j = 0; j < s.them_len; ++j) {
                                    const uint16_t fj = mir ? mirror_feat(tf[j]) : tf[j];
                                    const int row = base_row + fj;
                                    if (!hkp_mark[row]) {
                                        hkp_mark[row] = 1;
                                        touched_hkp.push_back(row);
                                    }
                                    vec_add_256(g_hkp.data() + static_cast<size_t>(row) * H1, gt);
                                }
                            }
                        }

                        // Sparse AdamW on touched W_region rows
                        for (int row : touched_reg) {
                            region_mark[row] = 0;
                            const uint32_t prev_g = region_last[row];
                            const uint32_t gap = (prev_g > 0 && global_step > prev_g + 1) ? (global_step - prev_g - 1) : 0;
                            const float decay = (gap > 0) ? std::exp(-static_cast<float>(gap) * lr_reg * wd_reg) : 1.0f;
                            const uint32_t stp = ++region_step[row];
                            region_last[row] = global_step;
                            const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(stp));
                            const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(stp));
                            const size_t off = static_cast<size_t>(row) * H1;
                            adamw_sparse_row(w.w_region.data() + off, adam_m.w_region.data() + off,
                                             adam_v.w_region.data() + off, g_region.data() + off,
                                             inv_b, lr_reg, wd_reg, decay, bc1, bc2, EPS_REG, 2.0f);
                        }

                        // Sparse AdamW on touched W_hkp rows
                        for (int row : touched_hkp) {
                            hkp_mark[row] = 0;
                            const uint32_t prev_g = hkp_last[row];
                            const uint32_t gap = (prev_g > 0 && global_step > prev_g + 1) ? (global_step - prev_g - 1) : 0;
                            const float decay = (gap > 0) ? std::exp(-static_cast<float>(gap) * lr_hkp * wd_hkp) : 1.0f;
                            const uint32_t stp = ++hkp_step[row];
                            hkp_last[row] = global_step;
                            const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(stp));
                            const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(stp));
                            const size_t off = static_cast<size_t>(row) * H1;
                            adamw_sparse_row(w.w_hkp.data() + off, adam_m.w_hkp.data() + off,
                                             adam_v.w_hkp.data() + off, g_hkp.data() + off,
                                             inv_b, lr_hkp, wd_hkp, decay, bc1, bc2, EPS_HKP, 2.0f);
                        }
                    });
                }
                for (auto& th : pool) th.join();
            }

            // Reduce & dense AdamW over small tensors + 8 phase output heads
            SmallTensors& g0 = thread_sm_grads[0];
            for (int k = 1; k < num_threads; ++k) {
                const SmallTensors& gk = thread_sm_grads[static_cast<size_t>(k)];
                for (size_t i = 0; i < w.sm.w_global.size(); ++i) g0.w_global[i] += gk.w_global[i];
                for (int i = 0; i < H1; ++i) g0.b1[i] += gk.b1[i];
                for (int b = 0; b < OUT_BUCKETS; ++b) {
                    HeadTensors& gh0 = g0.heads[b];
                    const HeadTensors& ghk = gk.heads[b];
                    for (int j = 0; j < H2; ++j) {
                        for (int c = 0; c < 2 * H1; ++c) gh0.w2[j][c] += ghk.w2[j][c];
                        gh0.b2[j] += ghk.b2[j];
                    }
                    for (int r = 0; r < H3; ++r) {
                        for (int j = 0; j < H2; ++j) gh0.w3[r][j] += ghk.w3[r][j];
                        gh0.b3[r] += ghk.b3[r];
                        gh0.w4[r] += ghk.w4[r];
                    }
                    gh0.b4 += ghk.b4;
                }
            }

            // Sum gradients across all phase buckets into shared head gradient
            g0.head_shared.zero();
            for (int b = 0; b < OUT_BUCKETS; ++b) {
                const HeadTensors& gh = g0.heads[b];
                for (int j = 0; j < H2; ++j) {
                    for (int c = 0; c < 2 * H1; ++c) g0.head_shared.w2[j][c] += gh.w2[j][c];
                    g0.head_shared.b2[j] += gh.b2[j];
                }
                for (int r = 0; r < H3; ++r) {
                    for (int j = 0; j < H2; ++j) g0.head_shared.w3[r][j] += gh.w3[r][j];
                    g0.head_shared.b3[r] += gh.b3[r];
                    g0.head_shared.w4[r] += gh.w4[r];
                }
                g0.head_shared.b4 += gh.b4;
            }

            // Count samples per phase head in this batch for unbiased per-head gradient normalization
            std::array<size_t, OUT_BUCKETS> head_counts{};
            for (size_t li = 0; li < b_len; ++li) {
                ++head_counts[ds.samples[order[b_start + li]].phase_bucket];
            }

            adamw_step_range(w.sm.w_global.data(), adam_m.sm.w_global.data(), adam_v.sm.w_global.data(),
                             g0.w_global.data(), w.sm.w_global.size(), inv_b, cur_lr, cfg.weight_decay,
                             bc1_dense, bc2_dense, 2.0f);
            adamw_step_range(w.sm.b1.data(), adam_m.sm.b1.data(), adam_v.sm.b1.data(),
                             g0.b1.data(), H1, inv_b, cur_lr, 0.0f, bc1_dense, bc2_dense, 2.0f);

            // Update shared output head on 100% of samples
            {
                HeadTensors& wh = w.sm.head_shared;
                HeadTensors& mh = adam_m.sm.head_shared;
                HeadTensors& vh = adam_v.sm.head_shared;
                const HeadTensors& gh = g0.head_shared;
                for (int j = 0; j < H2; ++j) {
                    adamw_step_range(wh.w2[j].data(), mh.w2[j].data(), vh.w2[j].data(),
                                     gh.w2[j].data(), 2 * H1, inv_b, cur_lr, cfg.weight_decay,
                                     bc1_dense, bc2_dense, 1.50f);
                }
                adamw_step_range(wh.b2.data(), mh.b2.data(), vh.b2.data(),
                                 gh.b2.data(), H2, inv_b, cur_lr, 0.0f, bc1_dense, bc2_dense);
                for (int r = 0; r < H3; ++r) {
                    adamw_step_range(wh.w3[r].data(), mh.w3[r].data(), vh.w3[r].data(),
                                     gh.w3[r].data(), H2, inv_b, cur_lr, cfg.weight_decay,
                                     bc1_dense, bc2_dense, 1.50f);
                }
                adamw_step_range(wh.b3.data(), mh.b3.data(), vh.b3.data(),
                                 gh.b3.data(), H3, inv_b, cur_lr, 0.0f, bc1_dense, bc2_dense);
                adamw_step_range(wh.w4.data(), mh.w4.data(), vh.w4.data(),
                                 gh.w4.data(), H3, inv_b, cur_lr, cfg.weight_decay, bc1_dense, bc2_dense, 6.0f);
                adamw_step_range(&wh.b4, &mh.b4, &vh.b4,
                                 &gh.b4, 1, inv_b, cur_lr, 0.0f, bc1_dense, bc2_dense);
            }

            // Update regularized phase-delta heads smoothly (0.4x LR, 3.0x WD -> zero cliff at phase boundaries!)
            const float lr_delta = cur_lr * 0.4f;
            const float wd_delta = cfg.weight_decay * 3.0f;
            for (int b = 0; b < OUT_BUCKETS; ++b) {
                if (head_counts[b] == 0) continue;
                const float inv_hb = 1.0f / static_cast<float>(head_counts[b]);
                HeadTensors& wh = w.sm.heads[b];
                HeadTensors& mh = adam_m.sm.heads[b];
                HeadTensors& vh = adam_v.sm.heads[b];
                const HeadTensors& gh = g0.heads[b];
                for (int j = 0; j < H2; ++j) {
                    adamw_step_range(wh.w2[j].data(), mh.w2[j].data(), vh.w2[j].data(),
                                     gh.w2[j].data(), 2 * H1, inv_hb, lr_delta, wd_delta,
                                     bc1_dense, bc2_dense, 0.48f);
                }
                adamw_step_range(wh.b2.data(), mh.b2.data(), vh.b2.data(),
                                 gh.b2.data(), H2, inv_hb, lr_delta, wd_delta, bc1_dense, bc2_dense);
                for (int r = 0; r < H3; ++r) {
                    adamw_step_range(wh.w3[r].data(), mh.w3[r].data(), vh.w3[r].data(),
                                     gh.w3[r].data(), H2, inv_hb, lr_delta, wd_delta,
                                     bc1_dense, bc2_dense, 0.48f);
                }
                adamw_step_range(wh.b3.data(), mh.b3.data(), vh.b3.data(),
                                 gh.b3.data(), H3, inv_hb, lr_delta, wd_delta, bc1_dense, bc2_dense);
                adamw_step_range(wh.w4.data(), mh.w4.data(), vh.w4.data(),
                                 gh.w4.data(), H3, inv_hb, lr_delta, wd_delta, bc1_dense, bc2_dense, 2.0f);
                adamw_step_range(&wh.b4, &mh.b4, &vh.b4,
                                 &gh.b4, 1, inv_hb, lr_delta, wd_delta, bc1_dense, bc2_dense);
            }
        }

        flush_lazy_decay(last_lr);

        // Parallel validation pass
        std::array<HeadTensors, OUT_BUCKETS> val_eff_heads;
        fuse_heads(w.sm, val_eff_heads);
        double val_loss_sum = 0.0;
        double val_mae_sum = 0.0;
        if (stats.val_samples > 0) {
            std::vector<double> vl(static_cast<size_t>(num_threads), 0.0);
            std::vector<double> vm(static_cast<size_t>(num_threads), 0.0);
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(num_threads));
            for (int t = 0; t < num_threads; ++t) {
                const size_t v0 = (stats.val_samples * static_cast<size_t>(t)) / static_cast<size_t>(num_threads);
                const size_t v1 = (stats.val_samples * static_cast<size_t>(t + 1)) / static_cast<size_t>(num_threads);
                pool.emplace_back([&, t, v0, v1]() {
                    double ls = 0.0, ms = 0.0;
                    for (size_t i = v0; i < v1; ++i) {
                        float mae = 0.0f;
                        ls += forward_backward_sample(ds, val_order[i], w, val_eff_heads, cfg.result_lambda, false, nullptr, nullptr, nullptr, &mae);
                        ms += mae;
                    }
                    vl[static_cast<size_t>(t)] = ls;
                    vm[static_cast<size_t>(t)] = ms;
                });
            }
            for (auto& th : pool) th.join();
            for (int t = 0; t < num_threads; ++t) {
                val_loss_sum += vl[static_cast<size_t>(t)];
                val_mae_sum += vm[static_cast<size_t>(t)];
            }
        }

        stats.final_train_loss = static_cast<float>(train_loss_sum / static_cast<double>(train_n));
        stats.final_val_loss = (stats.val_samples > 0)
                                   ? static_cast<float>(val_loss_sum / static_cast<double>(stats.val_samples))
                                   : stats.final_train_loss;
        stats.final_val_mae_cp = (stats.val_samples > 0)
                                     ? static_cast<float>(val_mae_sum / static_cast<double>(stats.val_samples))
                                     : 0.0f;

        const bool improved = (stats.final_val_loss < best_val_loss);
        if (improved) {
            best_val_loss = stats.final_val_loss;
            best_val_mae = stats.final_val_mae_cp;
            best_epoch = epoch;
            best_w = w;
        }

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[Epoch " << std::setw(2) << epoch << "/" << cfg.epochs << "] "
                  << "train_loss=" << std::fixed << std::setprecision(5) << stats.final_train_loss
                  << " | val_loss=" << stats.final_val_loss
                  << " | val_mae=" << std::setprecision(1) << stats.final_val_mae_cp << " cp"
                  << (improved ? " *best*" : "")
                  << " | " << sec << "s\n"
                  << std::flush;
    }

    if (best_epoch > 0) {
        w = best_w;
        stats.final_val_loss = best_val_loss;
        stats.final_val_mae_cp = best_val_mae;
        std::cout << "[TrainNNUE-v5] Exporting best checkpoint from epoch " << best_epoch
                  << " (val_loss=" << std::fixed << std::setprecision(5) << best_val_loss
                  << ", val_mae=" << std::setprecision(1) << best_val_mae << " cp)\n" << std::flush;
    }

    // Fuse 3-level virtual factorizer (w_global + w_region + w_hkp) into pure-integer SHOGINN5
    NnueNetwork net(5);
    const float qa = static_cast<float>(NnueNetwork::QA);
    const float qb = static_cast<float>(NnueNetwork::QB);
    const float qc = static_cast<float>(NnueNetwork::QC);

    for (int k = 0; k < NUM_BUCKETS; ++k) {
        const int reg = NnueNetwork::hkp_region_bucket(k);
        for (int f = 0; f < BASE_DIM; ++f) {
            const size_t dst_row = static_cast<size_t>(k * BASE_DIM + f) * H1;
            const size_t r_row = static_cast<size_t>(reg * BASE_DIM + f) * H1;
            const size_t g_row = static_cast<size_t>(f) * H1;
            for (int i = 0; i < H1; ++i) {
                const float fused = w.sm.w_global[g_row + i] + w.w_region[r_row + i] + w.w_hkp[dst_row + i];
                const int32_t q = static_cast<int32_t>(std::lround(fused * qa));
                net.ft_weights[dst_row + i] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
            }
        }
    }
    for (int i = 0; i < H1; ++i) {
        const int32_t q = static_cast<int32_t>(std::lround(w.sm.b1[i] * qa));
        net.ft_bias[i] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
    }
    std::array<HeadTensors, OUT_BUCKETS> export_heads;
    fuse_heads(w.sm, export_heads);
    for (int b = 0; b < OUT_BUCKETS; ++b) {
        const HeadTensors& wh = export_heads[b];
        NnueNetwork::OutputHead& nh = net.heads[static_cast<size_t>(b)];
        for (int j = 0; j < H2; ++j) {
            for (int c = 0; c < 2 * H1; ++c) {
                const int32_t q = static_cast<int32_t>(std::lround(wh.w2[j][c] * qb));
                nh.l1_weights[j][c] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
            nh.l1_bias[j] = static_cast<int32_t>(std::lround(wh.b2[j] * qa * qb));
        }
        for (int r = 0; r < H3; ++r) {
            for (int j = 0; j < H2; ++j) {
                const int32_t q = static_cast<int32_t>(std::lround(wh.w3[r][j] * qb));
                nh.l2_weights_hidden[r][j] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
            nh.l2_bias_hidden[r] = static_cast<int32_t>(std::lround(wh.b3[r] * qa * qb));
        }
        for (int r = 0; r < H3; ++r) {
            const int32_t q = static_cast<int32_t>(std::lround(wh.w4[r] * qc));
            nh.l2_weights[r] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
        }
        nh.l2_bias = static_cast<int32_t>(std::lround(wh.b4 * qa * qc));
    }
    net.loaded = true;

    if (!net.save(cfg.output_path)) {
        std::cerr << "Error: failed to save NNUE weights to " << cfg.output_path << '\n';
    } else {
        std::cout << "[TrainNNUE-v5] Saved fused int8/int16 SHOGINN5 (256x2 CReLU, 4-head) weights to " << cfg.output_path << '\n';
    }

    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

} // namespace shogi
