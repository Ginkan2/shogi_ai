#pragma once

#include <cstdint>
#include <string>

namespace shogi {

struct SelfPlayConfig {
    int num_games = 400;
    int threads = 8;
    int depth = 0;
    uint64_t nodes = 2000;
    int random_plies = 10;                 // Opening exploration plies (varies around random_plies)
    std::string opening_mode = "shallow";  // "shallow" (natural top-margin) or "random" (legacy uniform)
    int opening_margin_cp = 75;            // Candidate moves within [best - margin_cp, best]
    int opening_depth = 2;                 // Shallow search depth for scoring opening candidates
    float opening_temp = 35.0f;            // Softmax temperature (cp); <= 0 uses uniform over eligible moves
    std::string start_openings_path;       // Optional SFEN book (e.g. Floodgate real openings)
    float opening_book_prob = 0.5f;        // Probability to start a game from start_openings_path
    bool record_early_plies = true;        // Record full-search labels during opening exploration plies
    int early_ply_max = 24;                // 1-based ply threshold always kept at 100%
    float late_sample_prob = 1.0f;         // Keep probability for quiet samples after early_ply_max (0..1)
    int max_plies = 220;
    std::string evaluator_name = "pst";
    std::string eval_file;
    std::string output_path = "experiments/selfplay.tsv";
    uint64_t seed = 20261218;
};

struct SelfPlayStats {
    int games_completed = 0;
    uint64_t samples_written = 0;
    int black_wins = 0;
    int white_wins = 0;
    int draws = 0;
    double elapsed_sec = 0.0;
};

struct TrainConfig {
    std::string data_path;
    std::string output_path = "data/weights/shogi_v1.nnue";
    int epochs = 20;
    int batch_size = 1024;
    int threads = 8;
    float lr = 0.004f;
    float weight_decay = 1e-4f;
    float result_lambda = 0.35f; // Weight of game result vs search score
    float opening_weight = 1.0f; // Loss gradient multiplier for positions with ply <= opening_ply_max
    int opening_ply_max = 24;    // 1-based ply threshold for opening_weight
    float val_ratio = 0.1f;
    uint64_t seed = 42;
};

struct TrainStats {
    size_t train_samples = 0;
    size_t val_samples = 0;
    float final_train_loss = 0.0f;
    float final_val_loss = 0.0f;
    float final_val_mae_cp = 0.0f;
    double elapsed_sec = 0.0;
};

struct RescoreConfig {
    std::string input_path;
    std::string output_path;
    int threads = 16;
    uint64_t nodes = 40000;
    std::string evaluator_name = "nnue";
    std::string eval_file;
    bool drop_tactical = true; // Drop positions where stronger engine prefers capture/promo or finds mate
};

struct RescoreStats {
    uint64_t samples_read = 0;
    uint64_t samples_written = 0;
    uint64_t samples_dropped = 0;
    double elapsed_sec = 0.0;
};

SelfPlayStats run_selfplay(const SelfPlayConfig& cfg);
RescoreStats run_rescore(const RescoreConfig& cfg);
TrainStats run_nnue_training(const TrainConfig& cfg);

} // namespace shogi
