#include "shogi/usi/usi_engine.hpp"
#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"
#include "shogi/core/zobrist.hpp"
#include "shogi/search/mate_solver.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>

namespace shogi {

namespace {

bool parse_bool(const std::string& v) {
    return v == "true" || v == "1" || v == "on" || v == "yes";
}

std::string format_info(const SearchInfo& info) {
    std::ostringstream oss;
    oss << "info depth " << info.depth
        << " seldepth " << info.seldepth;
    if (is_mate_score(info.score)) {
        const int plies = mate_distance_plies(info.score);
        oss << " score mate " << (plies >= 0 ? "" : "") << plies;
    } else {
        oss << " score cp " << info.score;
    }
    oss << " nodes " << info.nodes
        << " time " << info.time_ms
        << " nps " << info.nps
        << " hashfull " << info.hashfull;
    if (!info.pv.empty()) {
        oss << " pv";
        for (Move m : info.pv) {
            oss << ' ' << m.to_usi();
        }
    }
    return oss.str();
}

} // namespace

UsiEngine::UsiEngine() {
    bb::init();
    zobrist::init();
    state_history_.emplace_back();
    pos_.set_startpos(state_history_.back());
}

UsiEngine::~UsiEngine() {
    stop_search();
}

void UsiEngine::write_line(std::ostream& out, const std::string& line) {
    std::lock_guard<std::mutex> lk(out_mutex_);
    out << line << '\n' << std::flush;
}

void UsiEngine::stop_search() {
    stop_flag_.store(true, std::memory_order_release);
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UsiEngine::ensure_components() {
    if (book_dirty_) {
        book_.clear();
        if (use_book_ && !book_file_.empty()) {
            book_.load(book_file_);
        }
        book_dirty_ = false;
    }
    if (!components_dirty_ && searcher_ && evaluator_) {
        return;
    }
    searcher_ = create_searcher(searcher_name_);
    if (!searcher_) {
        searcher_ = create_searcher("alphabeta");
    }
    evaluator_ = create_evaluator(evaluator_name_);
    if (!evaluator_) {
        evaluator_ = create_evaluator("material");
    }
    if (!eval_file_.empty()) {
        evaluator_->load_weights(eval_file_);
    }
    components_dirty_ = false;
}

void UsiEngine::handle_usi(std::ostream& out) {
    std::ostringstream oss;
    oss << "id name shogi_ai 0.4.0\n";
    oss << "id author shogi_ai\n";

    oss << "option name Searcher type combo default " << searcher_name_;
    for (const auto& name : available_searchers()) {
        oss << " var " << name;
    }
    oss << '\n';

    oss << "option name Evaluator type combo default " << evaluator_name_;
    for (const auto& name : available_evaluators()) {
        oss << " var " << name;
    }
    oss << '\n';

    oss << "option name USI_Hash type spin default " << config_.hash_mb << " min 1 max 4096\n";
    oss << "option name USI_Ponder type check default " << (usi_ponder_ ? "true" : "false") << '\n';
    oss << "option name Threads type spin default " << config_.threads << " min 1 max 32\n";
    oss << "option name NetworkDelay type spin default " << config_.network_delay_ms << " min 0 max 5000\n";
    oss << "option name ByoyomiMargin type spin default " << config_.byoyomi_margin_ms << " min 0 max 5000\n";
    oss << "option name MaxDepth type spin default " << config_.max_depth << " min 1 max 128\n";
    oss << "option name Seed type spin default " << config_.rng_seed << " min 0 max 2147483647\n";
    oss << "option name EvalFile type string default <empty>\n";
    oss << "option name UseBook type check default " << (use_book_ ? "true" : "false") << '\n';
    oss << "option name BookFile type string default <empty>\n";
    oss << "option name BookMaxPly type spin default " << book_max_ply_ << " min 0 max 60\n";
    oss << "option name BookDeterministic type check default " << (book_deterministic_ ? "true" : "false") << '\n';
    oss << "option name UseTT type check default " << (config_.use_tt ? "true" : "false") << '\n';
    oss << "option name UseQuiescence type check default " << (config_.use_quiescence ? "true" : "false") << '\n';
    oss << "option name UsePVS type check default " << (config_.use_pvs ? "true" : "false") << '\n';
    oss << "option name UseNullMove type check default " << (config_.use_null_move ? "true" : "false") << '\n';
    oss << "option name UseLMR type check default " << (config_.use_lmr ? "true" : "false") << '\n';
    oss << "option name UseSEE type check default " << (config_.use_see ? "true" : "false") << '\n';
    oss << "option name UseMate1Ply type check default " << (config_.use_mate1ply ? "true" : "false") << '\n';
    oss << "option name UseMate3Ply type check default " << (config_.use_mate3ply ? "true" : "false") << '\n';
    oss << "option name UseMateSolver type check default " << (config_.use_mate_solver ? "true" : "false") << '\n';
    oss << "option name MateSolverNodes type spin default " << config_.mate_solver_nodes << " min 0 max 500000\n";
    oss << "option name UseFutility type check default " << (config_.use_futility ? "true" : "false") << '\n';
    oss << "option name UseSearchV2 type check default " << (config_.use_search_v2 ? "true" : "false") << '\n';
    oss << "option name UseSearchV3 type check default " << (config_.use_search_v3 ? "true" : "false") << '\n';
    oss << "usiok";
    write_line(out, oss.str());
}

void UsiEngine::handle_setoption(std::istringstream& iss, std::ostream& out) {
    stop_search();

    std::string token, name, value;
    bool reading_name = false;
    bool reading_value = false;

    while (iss >> token) {
        if (token == "name") {
            reading_name = true;
            reading_value = false;
        } else if (token == "value") {
            reading_name = false;
            reading_value = true;
        } else if (reading_name) {
            if (!name.empty()) name.push_back(' ');
            name += token;
        } else if (reading_value) {
            if (!value.empty()) value.push_back(' ');
            value += token;
        }
    }

    if (name == "Searcher") {
        if (create_searcher(value)) {
            searcher_name_ = value;
            components_dirty_ = true;
        } else {
            write_line(out, "info string Unknown Searcher: " + value);
        }
    } else if (name == "Evaluator") {
        if (create_evaluator(value)) {
            evaluator_name_ = value;
            components_dirty_ = true;
        } else {
            write_line(out, "info string Unknown Evaluator: " + value);
        }
    } else if (name == "Hash" || name == "USI_Hash") {
        config_.hash_mb = std::clamp(std::stoi(value), 1, 4096);
    } else if (name == "USI_Ponder") {
        usi_ponder_ = parse_bool(value);
    } else if (name == "Threads") {
        config_.threads = std::clamp(std::stoi(value), 1, 32);
    } else if (name == "NetworkDelay") {
        config_.network_delay_ms = std::clamp(std::stoi(value), 0, 5000);
    } else if (name == "ByoyomiMargin") {
        config_.byoyomi_margin_ms = std::clamp(std::stoi(value), 0, 5000);
    } else if (name == "MaxDepth") {
        config_.max_depth = std::clamp(std::stoi(value), 1, 128);
    } else if (name == "Seed") {
        config_.rng_seed = static_cast<uint64_t>(std::stoull(value));
    } else if (name == "EvalFile") {
        eval_file_ = (value == "<empty>") ? "" : value;
        components_dirty_ = true;
    } else if (name == "UseBook") {
        use_book_ = parse_bool(value);
        book_dirty_ = true;
    } else if (name == "BookFile") {
        book_file_ = (value == "<empty>") ? "" : value;
        book_dirty_ = true;
    } else if (name == "BookMaxPly") {
        book_max_ply_ = std::clamp(std::stoi(value), 0, 60);
    } else if (name == "BookDeterministic") {
        book_deterministic_ = parse_bool(value);
    } else if (name == "UseTT") {
        config_.use_tt = parse_bool(value);
    } else if (name == "UseQuiescence") {
        config_.use_quiescence = parse_bool(value);
    } else if (name == "UsePVS") {
        config_.use_pvs = parse_bool(value);
    } else if (name == "UseNullMove") {
        config_.use_null_move = parse_bool(value);
    } else if (name == "UseLMR") {
        config_.use_lmr = parse_bool(value);
    } else if (name == "UseSEE") {
        config_.use_see = parse_bool(value);
    } else if (name == "UseMate1Ply") {
        config_.use_mate1ply = parse_bool(value);
    } else if (name == "UseMate3Ply") {
        config_.use_mate3ply = parse_bool(value);
    } else if (name == "UseMateSolver") {
        config_.use_mate_solver = parse_bool(value);
    } else if (name == "MateSolverNodes") {
        config_.mate_solver_nodes = std::clamp(std::stoi(value), 0, 500000);
    } else if (name == "UseFutility") {
        config_.use_futility = parse_bool(value);
    } else if (name == "UseSearchV2") {
        config_.use_search_v2 = parse_bool(value);
    } else if (name == "UseSearchV3") {
        config_.use_search_v3 = parse_bool(value);
    }
}

void UsiEngine::handle_isready(std::ostream& out) {
    stop_search();
    ensure_components();
    if (searcher_) {
        searcher_->prepare(config_);
    }
    write_line(out, "readyok");
}

void UsiEngine::handle_usinewgame() {
    stop_search();
    ensure_components();
    if (searcher_) {
        searcher_->prepare(config_);
        searcher_->clear();
    }
}

void UsiEngine::handle_position(std::istringstream& iss) {
    stop_search();

    std::string token;
    if (!(iss >> token)) return;

    std::string sfen;
    if (token == "startpos") {
        sfen = std::string(STARTPOS_SFEN);
        iss >> token; // consume "moves" if present
    } else if (token == "sfen") {
        std::string part;
        while (iss >> part && part != "moves") {
            if (!sfen.empty()) sfen.push_back(' ');
            sfen += part;
        }
        token = part;
    } else {
        return;
    }

    state_history_.clear();
    state_history_.emplace_back();
    if (!pos_.set_sfen(sfen, state_history_.back())) {
        // Fallback to startpos on malformed SFEN
        state_history_.clear();
        state_history_.emplace_back();
        pos_.set_startpos(state_history_.back());
        return;
    }

    if (token == "moves") {
        std::string move_str;
        while (iss >> move_str) {
            Move m = pos_.parse_usi_move(move_str);
            if (m.is_none() || !is_legal_move(pos_, m)) {
                break;
            }
            state_history_.emplace_back();
            pos_.do_move(m, state_history_.back());
        }
    }
}

void UsiEngine::handle_go(std::istringstream& iss, std::ostream& out) {
    stop_search();
    ensure_components();

    SearchLimits limits;
    bool is_mate_search = false;
    int64_t mate_time_ms = 10000;
    std::string token;
    while (iss >> token) {
        if (token == "mate") {
            is_mate_search = true;
            std::string arg;
            if (iss >> arg) {
                if (arg == "infinite") {
                    mate_time_ms = 0;
                    limits.infinite = true;
                } else {
                    try {
                        mate_time_ms = std::max<int64_t>(1, std::stoll(arg));
                    } catch (...) {
                        mate_time_ms = 10000;
                    }
                }
            }
        } else if (token == "btime") {
            iss >> limits.time_ms[BLACK];
            limits.has_clock = true;
        } else if (token == "wtime") {
            iss >> limits.time_ms[WHITE];
            limits.has_clock = true;
        } else if (token == "binc") {
            iss >> limits.inc_ms[BLACK];
            limits.has_clock = true;
        } else if (token == "winc") {
            iss >> limits.inc_ms[WHITE];
            limits.has_clock = true;
        } else if (token == "byoyomi") {
            iss >> limits.byoyomi_ms;
            limits.has_clock = true;
        } else if (token == "depth") {
            iss >> limits.depth;
        } else if (token == "nodes") {
            iss >> limits.nodes;
        } else if (token == "movetime") {
            iss >> limits.movetime_ms;
        } else if (token == "infinite") {
            limits.infinite = true;
        } else if (token == "ponder") {
            limits.ponder = true;
        }
    }

    stop_flag_.store(false, std::memory_order_release);
    ponder_hit_flag_.store(false, std::memory_order_release);
    limits.ponder_hit = &ponder_hit_flag_;
    current_search_infinite_ = limits.infinite || limits.ponder;

    if (is_mate_search) {
        search_thread_ = std::thread([this, mate_time_ms, &out]() {
            DfpnSolver solver(20); // 1M entries (32 MB) for standalone tsume solving
            const MateResult mr = solver.solve(pos_, 0, mate_time_ms, stop_flag_, 61);

            const uint64_t nps = (mr.time_ms > 0)
                                     ? (mr.nodes * 1000ULL / static_cast<uint64_t>(mr.time_ms))
                                     : (mr.nodes * 1000ULL);
            if (mr.status == MateStatus::PROVEN && !mr.pv.empty()) {
                std::ostringstream info;
                info << "info depth " << mr.pv.size()
                     << " score mate " << mr.pv.size()
                     << " nodes " << mr.nodes
                     << " time " << mr.time_ms
                     << " nps " << nps
                     << " pv";
                std::ostringstream cm;
                cm << "checkmate";
                for (Move m : mr.pv) {
                    info << ' ' << m.to_usi();
                    cm << ' ' << m.to_usi();
                }
                write_line(out, info.str());
                write_line(out, cm.str());
            } else if (mr.status == MateStatus::DISPROVEN) {
                std::ostringstream info;
                info << "info nodes " << mr.nodes << " time " << mr.time_ms << " nps " << nps;
                write_line(out, info.str());
                write_line(out, "checkmate nomate");
            } else {
                std::ostringstream info;
                info << "info nodes " << mr.nodes << " time " << mr.time_ms << " nps " << nps;
                write_line(out, info.str());
                write_line(out, "checkmate timeout");
            }
        });
        return;
    }

    if (!is_mate_search && !limits.infinite && !limits.ponder && use_book_ && !book_.empty()
        && pos_.game_ply() <= book_max_ply_) {
        const BookProbeResult br = book_.probe(pos_, book_deterministic_, config_.rng_seed);
        if (!br.move.is_none()) {
            std::ostringstream info;
            info << "info depth 1 seldepth 1 score cp " << br.score_cp
                 << " nodes 0 time 0 pv " << br.move.to_usi();
            write_line(out, info.str());
            write_line(out, "bestmove " + br.move.to_usi());
            return;
        }
    }

    search_thread_ = std::thread([this, limits, &out]() {
        auto on_info = [this, &out](const SearchInfo& info) {
            write_line(out, format_info(info));
        };

        SearchResult result = searcher_->search(pos_, *evaluator_, limits, config_, stop_flag_, on_info);

        // Per USI specification, `go infinite` waits for `stop`, and `go ponder` waits for `ponderhit` or `stop`
        while ((limits.infinite || (limits.ponder && !ponder_hit_flag_.load(std::memory_order_acquire)))
               && !stop_flag_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        if (result.best_move.is_none()) {
            write_line(out, "bestmove resign");
        } else {
            std::string line = "bestmove " + result.best_move.to_usi();
            if (!result.ponder_move.is_none()) {
                line += " ponder " + result.ponder_move.to_usi();
            }
            write_line(out, line);
        }
    });
}

void UsiEngine::loop(std::istream& in, std::ostream& out) {
    std::string line;
    while (std::getline(in, line)) {
        // Strip trailing CR (for Windows/CRLF GUIs)
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "usi") {
            handle_usi(out);
        } else if (cmd == "isready") {
            handle_isready(out);
        } else if (cmd == "setoption") {
            handle_setoption(iss, out);
        } else if (cmd == "usinewgame") {
            handle_usinewgame();
        } else if (cmd == "position") {
            handle_position(iss);
        } else if (cmd == "go") {
            handle_go(iss, out);
        } else if (cmd == "ponderhit") {
            ponder_hit_flag_.store(true, std::memory_order_release);
            current_search_infinite_ = false;
        } else if (cmd == "stop") {
            stop_search();
        } else if (cmd == "gameover") {
            stop_search();
        } else if (cmd == "quit") {
            stop_search();
            break;
        } else if (cmd == "d") {
            stop_search();
            write_line(out, pos_.pretty());
        }
    }
    if (current_search_infinite_) {
        stop_search();
    } else if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

} // namespace shogi
