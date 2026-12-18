#pragma once

#include "shogi/core/position.hpp"
#include "shogi/eval/evaluator.hpp"
#include "shogi/search/opening_book.hpp"
#include "shogi/search/searcher.hpp"

#include <atomic>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace shogi {

class UsiEngine {
public:
    UsiEngine();
    ~UsiEngine();

    // Non-copyable because it owns a worker thread and mutex
    UsiEngine(const UsiEngine&) = delete;
    UsiEngine& operator=(const UsiEngine&) = delete;

    // Run USI command loop reading from `in` and writing to `out`
    void loop(std::istream& in, std::ostream& out);

private:
    void handle_usi(std::ostream& out);
    void handle_setoption(std::istringstream& iss, std::ostream& out);
    void handle_isready(std::ostream& out);
    void handle_usinewgame();
    void handle_position(std::istringstream& iss);
    void handle_go(std::istringstream& iss, std::ostream& out);
    void stop_search();

    void ensure_components();
    void write_line(std::ostream& out, const std::string& line);

    Position pos_;
    std::deque<StateInfo> state_history_;

    std::string searcher_name_ = "alphabeta";
    std::string evaluator_name_ = "pst";
    std::string eval_file_;
    bool usi_ponder_ = false;
    bool use_book_ = true;
    std::string book_file_;
    int book_max_ply_ = 24;
    bool book_deterministic_ = true;
    OpeningBook book_;
    bool book_dirty_ = false;
    SearchConfig config_;

    std::unique_ptr<ISearcher> searcher_;
    std::unique_ptr<IEvaluator> evaluator_;
    bool components_dirty_ = true;

    std::thread search_thread_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> ponder_hit_flag_{false};
    bool current_search_infinite_ = false;
    std::mutex out_mutex_;
};

} // namespace shogi
