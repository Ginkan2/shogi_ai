#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/core/zobrist.hpp"
#include "shogi/learn/trainer.hpp"
#include "shogi/usi/usi_engine.hpp"

#include <chrono>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout << "shogi_engine 0.4.0\n"
              << "Usage:\n"
              << "  " << prog << "                               Start USI engine mode (default)\n"
              << "  " << prog << " usi                           Start USI engine mode\n"
              << "  " << prog << " arbiter                       Start rules arbiter mode (for Python tools)\n"
              << "  " << prog << " perft <depth> [sfen]          Run perft at given depth\n"
              << "  " << prog << " divide <depth> [sfen]         Run perft divide per root move\n"
              << "  " << prog << " show [sfen]                   Display board and legal moves\n"
              << "  " << prog << " selfplay [options]            Generate self-play training data (.tsv)\n"
              << "  " << prog << " train-nnue [options]          Train and export quantized .nnue weights\n";
}

std::string join_args(int argc, char* argv[], int start_idx) {
    std::string out;
    for (int i = start_idx; i < argc; ++i) {
        if (i > start_idx) out.push_back(' ');
        out += argv[i];
    }
    return out;
}

std::string position_status(const shogi::Position& pos) {
    const shogi::RepetitionState rep = pos.is_repetition();
    if (rep == shogi::RepetitionState::DRAW) return "REPETITION_DRAW";
    if (rep == shogi::RepetitionState::WIN)  return "REPETITION_WIN";
    if (rep == shogi::RepetitionState::LOSE) return "REPETITION_LOSE";

    shogi::MoveList moves;
    shogi::generate_legal(pos, moves);
    if (moves.empty()) {
        return "CHECKMATE";
    }
    return "ONGOING";
}

// Persistent rules arbiter loop used by Python match_runner / CUI play tools
int run_arbiter() {
    shogi::Position pos;
    std::deque<shogi::StateInfo> history;
    history.emplace_back();
    pos.set_startpos(history.back());

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "startpos") {
            history.clear();
            history.emplace_back();
            pos.set_startpos(history.back());
            std::cout << "OK " << position_status(pos) << '\n' << std::flush;
        } else if (cmd == "sfen") {
            std::string rest;
            std::getline(iss >> std::ws, rest);
            history.clear();
            history.emplace_back();
            if (!pos.set_sfen(rest, history.back())) {
                std::cout << "ERR invalid_sfen\n" << std::flush;
            } else {
                std::cout << "OK " << position_status(pos) << '\n' << std::flush;
            }
        } else if (cmd == "play") {
            std::string usi_move;
            if (!(iss >> usi_move)) {
                std::cout << "ERR missing_move\n" << std::flush;
                continue;
            }
            shogi::Move m = pos.parse_usi_move(usi_move);
            if (m.is_none() || !shogi::is_legal_move(pos, m)) {
                std::cout << "ILLEGAL\n" << std::flush;
            } else {
                history.emplace_back();
                pos.do_move(m, history.back());
                std::cout << "OK " << position_status(pos) << '\n' << std::flush;
            }
        } else if (cmd == "legal") {
            shogi::MoveList moves;
            shogi::generate_legal(pos, moves);
            std::cout << "LEGAL";
            for (shogi::Move m : moves) {
                std::cout << ' ' << m.to_usi();
            }
            std::cout << '\n' << std::flush;
        } else if (cmd == "status") {
            std::cout << "STATUS " << position_status(pos)
                      << " " << (pos.side_to_move() == shogi::BLACK ? "b" : "w")
                      << " " << (pos.in_check() ? "check" : "normal")
                      << '\n' << std::flush;
        } else if (cmd == "info") {
            std::cout << "SFEN " << pos.to_sfen() << '\n' << std::flush;
        } else if (cmd == "pretty") {
            std::cout << pos.pretty() << "END\n" << std::flush;
        } else if (cmd == "quit") {
            break;
        } else {
            std::cout << "ERR unknown_command\n" << std::flush;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    shogi::bb::init();
    shogi::zobrist::init();

    // Default (no args) or explicit "usi" runs the USI protocol loop
    if (argc < 2 || std::string(argv[1]) == "usi") {
        shogi::UsiEngine engine;
        engine.loop(std::cin, std::cout);
        return 0;
    }

    const std::string cmd = argv[1];

    if (cmd == "arbiter") {
        return run_arbiter();
    }

    if (cmd == "selfplay") {
        shogi::SelfPlayConfig cfg;
        for (int i = 2; i + 1 < argc; i += 2) {
            const std::string k = argv[i];
            const std::string v = argv[i + 1];
            if (k == "--games") cfg.num_games = std::stoi(v);
            else if (k == "--threads") cfg.threads = std::stoi(v);
            else if (k == "--depth") cfg.depth = std::stoi(v);
            else if (k == "--nodes") cfg.nodes = std::stoull(v);
            else if (k == "--random-plies") cfg.random_plies = std::stoi(v);
            else if (k == "--opening-mode") cfg.opening_mode = v;
            else if (k == "--opening-margin") cfg.opening_margin_cp = std::stoi(v);
            else if (k == "--opening-depth") cfg.opening_depth = std::stoi(v);
            else if (k == "--opening-temp") cfg.opening_temp = std::stof(v);
            else if (k == "--start-openings") cfg.start_openings_path = v;
            else if (k == "--opening-book-prob") cfg.opening_book_prob = std::stof(v);
            else if (k == "--record-early-plies") cfg.record_early_plies = (v != "0" && v != "false");
            else if (k == "--early-ply-max") cfg.early_ply_max = std::stoi(v);
            else if (k == "--late-sample-prob") cfg.late_sample_prob = std::stof(v);
            else if (k == "--max-plies") cfg.max_plies = std::stoi(v);
            else if (k == "--evaluator") cfg.evaluator_name = v;
            else if (k == "--eval-file") cfg.eval_file = v;
            else if (k == "--out") cfg.output_path = v;
            else if (k == "--seed") cfg.seed = std::stoull(v);
        }
        shogi::run_selfplay(cfg);
        return 0;
    }

    if (cmd == "rescore") {
        shogi::RescoreConfig cfg;
        for (int i = 2; i + 1 < argc; i += 2) {
            const std::string k = argv[i];
            const std::string v = argv[i + 1];
            if (k == "--in") cfg.input_path = v;
            else if (k == "--out") cfg.output_path = v;
            else if (k == "--threads") cfg.threads = std::stoi(v);
            else if (k == "--nodes") cfg.nodes = std::stoull(v);
            else if (k == "--evaluator") cfg.evaluator_name = v;
            else if (k == "--eval-file") cfg.eval_file = v;
            else if (k == "--drop-tactical") cfg.drop_tactical = (v != "0" && v != "false");
        }
        if (cfg.input_path.empty() || cfg.output_path.empty()) {
            std::cerr << "Error: --in <old.tsv> and --out <rescored.tsv> are required\n";
            return 1;
        }
        shogi::run_rescore(cfg);
        return 0;
    }

    if (cmd == "train-nnue") {
        shogi::TrainConfig cfg;
        for (int i = 2; i + 1 < argc; i += 2) {
            const std::string k = argv[i];
            const std::string v = argv[i + 1];
            if (k == "--data") cfg.data_path = v;
            else if (k == "--out") cfg.output_path = v;
            else if (k == "--epochs") cfg.epochs = std::stoi(v);
            else if (k == "--batch-size") cfg.batch_size = std::stoi(v);
            else if (k == "--threads") cfg.threads = std::stoi(v);
            else if (k == "--lr") cfg.lr = std::stof(v);
            else if (k == "--wd") cfg.weight_decay = std::stof(v);
            else if (k == "--lambda") cfg.result_lambda = std::stof(v);
            else if (k == "--opening-weight") cfg.opening_weight = std::stof(v);
            else if (k == "--opening-ply-max") cfg.opening_ply_max = std::stoi(v);
            else if (k == "--seed") cfg.seed = std::stoull(v);
        }
        if (cfg.data_path.empty()) {
            std::cerr << "Error: --data <selfplay.tsv> is required\n";
            return 1;
        }
        shogi::run_nnue_training(cfg);
        return 0;
    }

    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage(argv[0]);
        return 0;
    }

    shogi::Position pos;
    shogi::StateInfo root_st;

    if (cmd == "show") {
        std::string sfen = (argc >= 3) ? join_args(argc, argv, 2)
                                       : std::string(shogi::STARTPOS_SFEN);
        if (!pos.set_sfen(sfen, root_st)) {
            std::cerr << "Error: invalid SFEN: " << sfen << '\n';
            return 1;
        }
        shogi::MoveList list;
        shogi::generate_legal(pos, list);
        std::cout << pos.pretty();
        std::cout << "Legal moves (" << list.size() << "):";
        for (shogi::Move m : list) {
            std::cout << ' ' << m.to_usi();
        }
        std::cout << '\n';
        return 0;
    }

    if (cmd == "perft" || cmd == "divide") {
        if (argc < 3) {
            print_usage(argv[0]);
            return 1;
        }
        const int depth = std::atoi(argv[2]);
        if (depth < 0) {
            std::cerr << "Error: depth must be >= 0\n";
            return 1;
        }
        std::string sfen = (argc >= 4) ? join_args(argc, argv, 3)
                                       : std::string(shogi::STARTPOS_SFEN);
        if (!pos.set_sfen(sfen, root_st)) {
            std::cerr << "Error: invalid SFEN: " << sfen << '\n';
            return 1;
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t total = 0;

        if (cmd == "divide") {
            auto results = shogi::perft_divide(pos, depth);
            for (const auto& [m, nodes] : results) {
                std::cout << m.to_usi() << ": " << nodes << '\n';
                total += nodes;
            }
        } else {
            total = shogi::perft(pos, depth);
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double nps = (sec > 0.0) ? (static_cast<double>(total) / sec) : 0.0;

        std::cout << "depth=" << depth
                  << " nodes=" << total
                  << " time=" << std::fixed << std::setprecision(4) << sec << "s"
                  << " nps=" << std::setprecision(0) << nps << '\n';
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
