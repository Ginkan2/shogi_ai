#include "shogi/learn/trainer.hpp"
#include "shogi/core/position.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/eval/nnue.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

namespace shogi {

namespace {

constexpr int BASE_DIM = NnueNetwork::BASE_DIM;
constexpr int NUM_BUCKETS = NnueNetwork::NUM_BUCKETS;
constexpr int BUCKET_DIM = NnueNetwork::INPUT_DIM; // 9 * 2344 = 21096
constexpr int H1 = NnueNetwork::H1;
constexpr int H2 = NnueNetwork::H2;
constexpr float SCALE = NnueNetwork::OUTPUT_SCALE;
constexpr float SIGMOID_K = 600.0f;

inline float sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

struct Sample {
    std::vector<uint16_t> base_us;
    std::vector<uint16_t> base_them;
    uint8_t bucket_us = 0;
    uint8_t bucket_them = 0;
    float mat_cp = 0.0f;
    float score_cp = 0.0f;
    float result = 0.5f;
};

// Virtual Factorizer weights:
// Effective embedding for (bucket b, base feature f) = w_global[f] + w_bucket[b * BASE_DIM + f].
// Fused into a single table on export so inference pays zero extra lookups.
struct FloatWeights {
    std::vector<float> w_global; // BASE_DIM * H1
    std::vector<float> w_bucket; // BUCKET_DIM * H1
    std::array<float, H1> b1{};
    std::array<std::array<float, 2 * H1>, H2> w2{};
    std::array<float, H2> b2{};
    std::array<float, H2> w3{};
    float b3 = 0.0f;

    FloatWeights()
        : w_global(static_cast<size_t>(BASE_DIM) * H1, 0.0f),
          w_bucket(static_cast<size_t>(BUCKET_DIM) * H1, 0.0f) {}

    void zero() {
        std::fill(w_global.begin(), w_global.end(), 0.0f);
        std::fill(w_bucket.begin(), w_bucket.end(), 0.0f);
        b1.fill(0.0f);
        for (auto& r : w2) r.fill(0.0f);
        b2.fill(0.0f);
        w3.fill(0.0f);
        b3 = 0.0f;
    }
};

void adamw_step_range(float* p, float* m, float* v, const float* g, size_t n,
                      float inv_batch, float lr, float wd, float bc1, float bc2,
                      float clamp_abs = 0.0f) {
    constexpr float BETA1 = 0.9f;
    constexpr float BETA2 = 0.999f;
    constexpr float EPS = 1e-8f;
    for (size_t i = 0; i < n; ++i) {
        const float gi = g[i] * inv_batch;
        m[i] = BETA1 * m[i] + (1.0f - BETA1) * gi;
        v[i] = BETA2 * v[i] + (1.0f - BETA2) * gi * gi;
        const float mh = m[i] / bc1;
        const float vh = v[i] / bc2;
        float val = p[i] - lr * (mh / (std::sqrt(vh) + EPS) + wd * p[i]);
        if (clamp_abs > 0.0f) {
            val = std::clamp(val, -clamp_abs, clamp_abs);
        }
        p[i] = val;
    }
}

void reduce_and_adamw(FloatWeights& w, FloatWeights& m, FloatWeights& v,
                      std::vector<FloatWeights>& tgrads,
                      int batch_size, int step, float lr, float wd, int num_threads) {
    const float inv_b = 1.0f / static_cast<float>(batch_size);
    const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step));
    const float bc2 = 1.0f - std::pow(0.999f, static_cast<float>(step));

    // Parallel reduce + AdamW over w_bucket (largest tensor: 2.7M floats)
    const size_t n_b = w.w_bucket.size();
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        const size_t i0 = (n_b * static_cast<size_t>(t)) / static_cast<size_t>(num_threads);
        const size_t i1 = (n_b * static_cast<size_t>(t + 1)) / static_cast<size_t>(num_threads);
        pool.emplace_back([&, i0, i1]() {
            float* g0 = tgrads[0].w_bucket.data();
            for (int k = 1; k < num_threads; ++k) {
                const float* gk = tgrads[k].w_bucket.data();
                for (size_t i = i0; i < i1; ++i) g0[i] += gk[i];
            }
            // Stronger regularization on bucket deltas encourages sharing via w_global
            adamw_step_range(w.w_bucket.data() + i0, m.w_bucket.data() + i0,
                             v.w_bucket.data() + i0, g0 + i0, i1 - i0,
                             inv_b, lr, wd * 2.0f, bc1, bc2, 2.0f);
        });
    }
    for (auto& th : pool) th.join();

    // Reduce + AdamW over smaller tensors
    for (int k = 1; k < num_threads; ++k) {
        for (size_t i = 0; i < w.w_global.size(); ++i) tgrads[0].w_global[i] += tgrads[k].w_global[i];
        for (int i = 0; i < H1; ++i) tgrads[0].b1[i] += tgrads[k].b1[i];
        for (int j = 0; j < H2; ++j) {
            for (int c = 0; c < 2 * H1; ++c) tgrads[0].w2[j][c] += tgrads[k].w2[j][c];
            tgrads[0].b2[j] += tgrads[k].b2[j];
            tgrads[0].w3[j] += tgrads[k].w3[j];
        }
        tgrads[0].b3 += tgrads[k].b3;
    }

    adamw_step_range(w.w_global.data(), m.w_global.data(), v.w_global.data(),
                     tgrads[0].w_global.data(), w.w_global.size(), inv_b, lr, wd, bc1, bc2, 2.0f);
    adamw_step_range(w.b1.data(), m.b1.data(), v.b1.data(),
                     tgrads[0].b1.data(), H1, inv_b, lr, 0.0f, bc1, bc2, 2.0f);
    // Clamp w2 to [-1.98, 1.98] so int8 quantization (QB=64 -> [-127, 127]) has zero clipping loss
    for (int j = 0; j < H2; ++j) {
        adamw_step_range(w.w2[j].data(), m.w2[j].data(), v.w2[j].data(),
                         tgrads[0].w2[j].data(), 2 * H1, inv_b, lr, wd, bc1, bc2, 1.98f);
    }
    adamw_step_range(w.b2.data(), m.b2.data(), v.b2.data(),
                     tgrads[0].b2.data(), H2, inv_b, lr, 0.0f, bc1, bc2);
    adamw_step_range(w.w3.data(), m.w3.data(), v.w3.data(),
                     tgrads[0].w3.data(), H2, inv_b, lr, wd, bc1, bc2, 8.0f);
    adamw_step_range(&w.b3, &m.b3, &v.b3, &tgrads[0].b3, 1, inv_b, lr, 0.0f, bc1, bc2);
}

float eval_sample(const Sample& s, const FloatWeights& w, float result_lambda,
                  FloatWeights* grad, float* out_mae_cp = nullptr) {
    std::array<float, H1> a_us = w.b1;
    std::array<float, H1> a_th = w.b1;

    const size_t off_us = static_cast<size_t>(s.bucket_us) * BASE_DIM;
    const size_t off_th = static_cast<size_t>(s.bucket_them) * BASE_DIM;

    for (uint16_t f : s.base_us) {
        const float* rg = w.w_global.data() + static_cast<size_t>(f) * H1;
        const float* rb = w.w_bucket.data() + (off_us + f) * H1;
        for (int i = 0; i < H1; ++i) a_us[i] += rg[i] + rb[i];
    }
    for (uint16_t f : s.base_them) {
        const float* rg = w.w_global.data() + static_cast<size_t>(f) * H1;
        const float* rb = w.w_bucket.data() + (off_th + f) * H1;
        for (int i = 0; i < H1; ++i) a_th[i] += rg[i] + rb[i];
    }

    std::array<float, 2 * H1> h1;
    for (int i = 0; i < H1; ++i) {
        h1[i] = std::clamp(a_us[i], 0.0f, 1.0f);
        h1[H1 + i] = std::clamp(a_th[i], 0.0f, 1.0f);
    }

    std::array<float, H2> z2;
    std::array<float, H2> h2;
    float out = w.b3;
    for (int j = 0; j < H2; ++j) {
        float sum = w.b2[j];
        const float* row = w.w2[j].data();
        for (int k = 0; k < 2 * H1; ++k) {
            sum += row[k] * h1[k];
        }
        z2[j] = sum;
        h2[j] = std::clamp(sum, 0.0f, 1.0f);
        out += w.w3[j] * h2[j];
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

    if (grad != nullptr) {
        const float d_out = 2.0f * diff * pred_prob * (1.0f - pred_prob) * (SCALE / SIGMOID_K);
        grad->b3 += d_out;

        std::array<float, 2 * H1> d_h1{};
        for (int j = 0; j < H2; ++j) {
            grad->w3[j] += d_out * h2[j];
            if (z2[j] > 0.0f && z2[j] < 1.0f) {
                const float dz = d_out * w.w3[j];
                grad->b2[j] += dz;
                float* gw2 = grad->w2[j].data();
                const float* w2row = w.w2[j].data();
                for (int k = 0; k < 2 * H1; ++k) {
                    gw2[k] += dz * h1[k];
                    d_h1[k] += dz * w2row[k];
                }
            }
        }

        std::array<float, H1> d_aus{};
        std::array<float, H1> d_ath{};
        for (int i = 0; i < H1; ++i) {
            if (a_us[i] > 0.0f && a_us[i] < 1.0f) d_aus[i] = d_h1[i];
            if (a_th[i] > 0.0f && a_th[i] < 1.0f) d_ath[i] = d_h1[H1 + i];
            grad->b1[i] += d_aus[i] + d_ath[i];
        }
        for (uint16_t f : s.base_us) {
            float* gg = grad->w_global.data() + static_cast<size_t>(f) * H1;
            float* gb = grad->w_bucket.data() + (off_us + f) * H1;
            for (int i = 0; i < H1; ++i) {
                gg[i] += d_aus[i];
                gb[i] += d_aus[i];
            }
        }
        for (uint16_t f : s.base_them) {
            float* gg = grad->w_global.data() + static_cast<size_t>(f) * H1;
            float* gb = grad->w_bucket.data() + (off_th + f) * H1;
            for (int i = 0; i < H1; ++i) {
                gg[i] += d_ath[i];
                gb[i] += d_ath[i];
            }
        }
    }

    return loss;
}

bool load_dataset(const std::string& path, std::vector<Sample>& samples) {
    std::ifstream ifs(path);
    if (!ifs) return false;

    static const MaterialEvaluator mat_eval;
    Position pos;
    StateInfo st;
    std::vector<int> tmp_feats;
    std::string line;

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

        Sample s;
        s.mat_cp = static_cast<float>(mat_eval.evaluate(pos));
        s.score_cp = score_cp;
        s.result = result;

        const Color us = pos.side_to_move();
        s.bucket_us = static_cast<uint8_t>(NnueNetwork::king_bucket(us, pos.king_square(us)));
        s.bucket_them = static_cast<uint8_t>(NnueNetwork::king_bucket(~us, pos.king_square(~us)));

        NnueNetwork::extract_base_features(pos, us, tmp_feats);
        s.base_us.reserve(tmp_feats.size());
        for (int f : tmp_feats) s.base_us.push_back(static_cast<uint16_t>(f));

        NnueNetwork::extract_base_features(pos, ~us, tmp_feats);
        s.base_them.reserve(tmp_feats.size());
        for (int f : tmp_feats) s.base_them.push_back(static_cast<uint16_t>(f));

        samples.push_back(std::move(s));
    }
    return !samples.empty();
}

} // namespace

TrainStats run_nnue_training(const TrainConfig& cfg) {
    const auto t0 = std::chrono::steady_clock::now();
    TrainStats stats;

    std::vector<Sample> all_samples;
    if (!load_dataset(cfg.data_path, all_samples)) {
        std::cerr << "Error: failed to load training samples from " << cfg.data_path << '\n';
        return stats;
    }

    // Split train/val before shuffling training order (reduces cross-game leakage from contiguous selfplay)
    const size_t val_n = std::max<size_t>(1, static_cast<size_t>(all_samples.size() * cfg.val_ratio));
    const size_t train_n = (all_samples.size() > val_n) ? (all_samples.size() - val_n) : all_samples.size();
    stats.train_samples = train_n;
    stats.val_samples = all_samples.size() - train_n;

    std::mt19937_64 rng(cfg.seed);

    // Initialize residual factorizer weights near zero
    FloatWeights w, adam_m, adam_v;
    {
        std::normal_distribution<float> dg(0.0f, 0.04f);
        for (float& x : w.w_global) x = dg(rng);
        // Bucket delta starts at 0 so early epochs share knowledge cleanly via w_global
        std::fill(w.w_bucket.begin(), w.w_bucket.end(), 0.0f);
        w.b1.fill(0.05f);

        std::normal_distribution<float> d2(0.0f, std::sqrt(1.0f / static_cast<float>(2 * H1)));
        for (auto& row : w.w2) {
            for (float& x : row) x = std::clamp(d2(rng), -1.9f, 1.9f);
        }
        w.b2.fill(0.05f);

        std::normal_distribution<float> d3(0.0f, 0.05f);
        for (float& x : w.w3) x = d3(rng);
        w.b3 = 0.0f;
    }

    // Cap gradient threads at 8 for optimal L3 cache bandwidth during reduction
    const int num_threads = std::clamp(cfg.threads, 1, 8);
    std::vector<FloatWeights> thread_grads(static_cast<size_t>(num_threads));
    std::vector<size_t> order(train_n);
    std::iota(order.begin(), order.end(), 0);

    std::cout << "[TrainNNUE-v3] Loaded " << all_samples.size() << " samples (train=" << train_n
              << ", val=" << stats.val_samples << ") | 9 King Buckets (Factorized) | threads="
              << num_threads << " | epochs=" << cfg.epochs << '\n' << std::flush;

    int global_step = 0;
    const int batches_per_epoch = std::max(1, static_cast<int>((train_n + cfg.batch_size - 1) / cfg.batch_size));
    const int total_steps = cfg.epochs * batches_per_epoch;

    FloatWeights best_w = w;
    float best_val_loss = 1e9f;
    float best_val_mae = 0.0f;
    int best_epoch = 0;

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double train_loss_sum = 0.0;

        for (size_t b_start = 0; b_start < train_n; b_start += static_cast<size_t>(cfg.batch_size)) {
            const size_t b_end = std::min(train_n, b_start + static_cast<size_t>(cfg.batch_size));
            const size_t b_len = b_end - b_start;

            std::vector<double> t_loss(static_cast<size_t>(num_threads), 0.0);
            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(num_threads));

            for (int t = 0; t < num_threads; ++t) {
                const size_t s0 = b_start + (b_len * static_cast<size_t>(t)) / static_cast<size_t>(num_threads);
                const size_t s1 = b_start + (b_len * static_cast<size_t>(t + 1)) / static_cast<size_t>(num_threads);
                pool.emplace_back([&, t, s0, s1]() {
                    thread_grads[t].zero();
                    double lsum = 0.0;
                    for (size_t i = s0; i < s1; ++i) {
                        lsum += eval_sample(all_samples[order[i]], w, cfg.result_lambda, &thread_grads[t]);
                    }
                    t_loss[t] = lsum;
                });
            }
            for (auto& th : pool) th.join();

            for (double l : t_loss) train_loss_sum += l;

            ++global_step;
            const float progress = static_cast<float>(global_step) / static_cast<float>(std::max(1, total_steps));
            const float cur_lr = cfg.lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * progress)));

            reduce_and_adamw(w, adam_m, adam_v, thread_grads,
                             static_cast<int>(b_len), global_step, cur_lr, cfg.weight_decay, num_threads);
        }

        // Validation evaluation
        double val_loss_sum = 0.0;
        double val_mae_sum = 0.0;
        for (size_t i = train_n; i < all_samples.size(); ++i) {
            float mae = 0.0f;
            val_loss_sum += eval_sample(all_samples[i], w, cfg.result_lambda, nullptr, &mae);
            val_mae_sum += mae;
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
        std::cout << "[TrainNNUE-v3] Exporting best checkpoint from epoch " << best_epoch
                  << " (val_loss=" << std::fixed << std::setprecision(5) << best_val_loss
                  << ", val_mae=" << std::setprecision(1) << best_val_mae << " cp)\n" << std::flush;
    }

    // Fuse Virtual Factorizer (w_global + w_bucket) and quantize to pure-integer SHOGINN3 format
    NnueNetwork net;
    const float qa = static_cast<float>(NnueNetwork::QA);
    const float qb = static_cast<float>(NnueNetwork::QB);
    const float qc = static_cast<float>(NnueNetwork::QC);

    for (int b = 0; b < NUM_BUCKETS; ++b) {
        for (int f = 0; f < BASE_DIM; ++f) {
            const size_t dst_row = static_cast<size_t>(b * BASE_DIM + f) * H1;
            const size_t g_row = static_cast<size_t>(f) * H1;
            for (int i = 0; i < H1; ++i) {
                const float fused = w.w_global[g_row + i] + w.w_bucket[dst_row + i];
                const int32_t q = static_cast<int32_t>(std::lround(fused * qa));
                net.ft_weights[dst_row + i] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
            }
        }
    }
    for (int i = 0; i < H1; ++i) {
        const int32_t q = static_cast<int32_t>(std::lround(w.b1[i] * qa));
        net.ft_bias[i] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
    }
    for (int j = 0; j < H2; ++j) {
        for (int k = 0; k < 2 * H1; ++k) {
            const int32_t q = static_cast<int32_t>(std::lround(w.w2[j][k] * qb));
            net.l1_weights[j][k] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
        net.l1_bias[j] = static_cast<int32_t>(std::lround(w.b2[j] * qa * qb));
    }
    for (int j = 0; j < H2; ++j) {
        const int32_t q = static_cast<int32_t>(std::lround(w.w3[j] * qc));
        net.l2_weights[j] = static_cast<int16_t>(std::clamp(q, -32000, 32000));
    }
    net.l2_bias = static_cast<int32_t>(std::lround(w.b3 * qa * qc));
    net.loaded = true;

    if (!net.save(cfg.output_path)) {
        std::cerr << "Error: failed to save NNUE weights to " << cfg.output_path << '\n';
    } else {
        std::cout << "[TrainNNUE-v3] Saved fused int8/int16 SHOGINN3 weights to " << cfg.output_path << '\n';
    }

    stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return stats;
}

} // namespace shogi
