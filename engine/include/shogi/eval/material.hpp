#pragma once

#include "shogi/eval/evaluator.hpp"

namespace shogi {

// Simple material-count evaluator (board pieces + hand pieces).
class MaterialEvaluator final : public IEvaluator {
public:
    std::string_view name() const override { return "material"; }
    Score evaluate(const Position& pos) const override;
    std::unique_ptr<IEvaluator> clone() const override {
        return std::make_unique<MaterialEvaluator>();
    }

    static Score piece_value(PieceType pt);
    static Score hand_piece_value(PieceType pt);
};

} // namespace shogi
