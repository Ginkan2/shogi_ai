#include "shogi/eval/evaluator.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/eval/pst.hpp"

namespace shogi {

std::unique_ptr<IEvaluator> create_evaluator(std::string_view name) {
    if (name == "pst") {
        return std::make_unique<PstEvaluator>();
    }
    if (name == "material") {
        return std::make_unique<MaterialEvaluator>();
    }
    return nullptr;
}

std::vector<std::string> available_evaluators() {
    return {"pst", "material"};
}

} // namespace shogi
