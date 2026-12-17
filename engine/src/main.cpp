#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/position.hpp"
#include "shogi/core/zobrist.hpp"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::cout << "shogi_engine (Phase 1: Core & Perft)\n"
              << "Usage:\n"
              << "  " << prog << " perft <depth> [sfen]          Run perft at given depth\n"
              << "  " << prog << " divide <depth> [sfen]         Run perft divide per root move\n"
              << "  " << prog << " show [sfen]                   Display board and legal move count\n";
}

std::string join_args(int argc, char* argv[], int start_idx) {
    std::string out;
    for (int i = start_idx; i < argc; ++i) {
        if (i > start_idx) out.push_back(' ');
        out += argv[i];
    }
    return out;
}

} // namespace

int main(int argc, char* argv[]) {
    shogi::bb::init();
    shogi::zobrist::init();

    if (argc < 2) {
        print_usage(argv[0]);
        return 0;
    }

    const std::string cmd = argv[1];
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
