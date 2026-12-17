#pragma once

#include <cstdint>
#include <string>

namespace shogi {

struct SelfPlayConfig {
    int num_games = 400;
    int threads = 8;
    int depth = 0;
    uint64_t nodes = 2000;
    int random_plies = 8;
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

SelfPlayStats run_selfplay(const SelfPlayConfig& cfg);
TrainStats run_nnue_training(const TrainConfig& cfg);

} // namespace shogi
