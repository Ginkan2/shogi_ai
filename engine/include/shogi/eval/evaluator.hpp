#pragma once

#include "shogi/core/position.hpp"
#include "shogi/core/types.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace shogi {

// Abstract interface for pluggable evaluation functions.
// Includes incremental update hooks so future NNUE evaluators can maintain
// accumulators without requiring changes in search algorithms.
class IEvaluator {
public:
    virtual ~IEvaluator() = default;

    virtual std::string_view name() const = 0;

    // Evaluate position from pos.side_to_move()'s perspective (centipawns).
    virtual Score evaluate(const Position& pos) const = 0;

    // Lifecycle hooks for incremental evaluators (e.g., NNUE). Default no-op.
    virtual void on_set_position(const Position& /*pos*/) {}
    virtual void on_do_move(const Position& /*pos*/, Move /*m*/) {}
    virtual void on_undo_move(const Position& /*pos*/, Move /*m*/) {}

    // Optional weight/parameter loading (returns true if unused or succeeded).
    virtual bool load_weights(const std::string& /*path*/) { return true; }

    // Create a thread-local clone sharing immutable weights (for Lazy SMP workers).
    virtual std::unique_ptr<IEvaluator> clone() const = 0;
};

std::unique_ptr<IEvaluator> create_evaluator(std::string_view name);
std::vector<std::string> available_evaluators();

} // namespace shogi
