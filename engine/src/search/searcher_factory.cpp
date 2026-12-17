#include "shogi/search/searcher.hpp"
#include "shogi/search/alphabeta_searcher.hpp"
#include "shogi/search/mcts_searcher.hpp"
#include "shogi/search/random_searcher.hpp"

namespace shogi {

std::unique_ptr<ISearcher> create_searcher(std::string_view name) {
    if (name == "alphabeta") {
        return std::make_unique<AlphaBetaSearcher>();
    }
    if (name == "mcts") {
        return std::make_unique<MctsSearcher>();
    }
    if (name == "random") {
        return std::make_unique<RandomSearcher>();
    }
    return nullptr;
}

std::vector<std::string> available_searchers() {
    return {"alphabeta", "mcts", "random"};
}

} // namespace shogi
