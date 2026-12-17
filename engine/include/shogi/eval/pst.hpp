#pragma once

#include "shogi/eval/evaluator.hpp"

#include <array>

namespace shogi {

// O(1) Incrementally-updated Piece-Square Table (PSQT) + King Safety + Material evaluator.
// Exercises the exact IEvaluator incremental hooks that Phase 4 NNUE will use.
class PstEvaluator final : public IEvaluator {
public:
    std::string_view name() const override { return "pst"; }
    Score evaluate(const Position& pos) const override;

    void on_set_position(const Position& pos) override;
    void on_do_move(const Position& pos, Move m) override;
    void on_undo_move(const Position& pos, Move m) override;
    std::unique_ptr<IEvaluator> clone() const override {
        return std::make_unique<PstEvaluator>();
    }

private:
    static Score compute_full_mat_pst(const Position& pos);
    static Score compute_king_shelter(const Position& pos);

    static constexpr int STACK_SIZE = 256;
    std::array<Score, STACK_SIZE> diff_stack_{};
    std::array<Key, STACK_SIZE> key_stack_{};
    int top_ = -1;
};

} // namespace shogi
