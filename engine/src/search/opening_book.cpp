#include "shogi/search/opening_book.hpp"
#include "shogi/core/movegen.hpp"

#include <algorithm>
#include <fstream>
#include <random>
#include <sstream>

namespace shogi {

namespace {

std::string strip_to_3fields(const std::string& sfen) {
    std::istringstream iss(sfen);
    std::string board, stm, hands;
    if (!(iss >> board >> stm >> hands)) {
        return {};
    }
    return board + " " + stm + " " + hands;
}

} // namespace

std::string OpeningBook::canonical_sfen_key(const Position& pos) {
    return strip_to_3fields(pos.to_sfen());
}

void OpeningBook::clear() {
    entries_.clear();
    total_moves_ = 0;
}

bool OpeningBook::load(const std::string& path) {
    clear();
    if (path.empty()) return false;

    std::ifstream ifs(path);
    if (!ifs) return false;

    std::string line;
    std::string current_key;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
            line.pop_back();
        }
        size_t pos = 0;
        while (pos < line.size() && line[pos] == ' ') ++pos;
        if (pos >= line.size() || line[pos] == '#') continue;

        const std::string trimmed = line.substr(pos);
        if (trimmed.rfind("sfen ", 0) == 0) {
            current_key = strip_to_3fields(trimmed.substr(5));
            continue;
        }
        if (current_key.empty()) continue;

        std::istringstream iss(trimmed);
        BookEntry e;
        int sc = 0;
        if (!(iss >> e.usi_move >> e.weight)) {
            continue;
        }
        if (iss >> e.count) {
            if (iss >> sc) {
                e.score_cp = static_cast<int16_t>(std::clamp(sc, -30000, 30000));
            }
        } else {
            e.count = std::max<uint32_t>(1, e.weight);
        }
        if (e.weight == 0) continue;

        entries_[current_key].push_back(std::move(e));
        ++total_moves_;
    }

    // Keep each position's moves sorted descending by weight (ties broken by count)
    for (auto& kv : entries_) {
        auto& vec = kv.second;
        std::sort(vec.begin(), vec.end(), [](const BookEntry& a, const BookEntry& b) {
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.count > b.count;
        });
    }
    return !entries_.empty();
}

BookProbeResult OpeningBook::probe(const Position& pos,
                                   bool deterministic,
                                   uint64_t rng_seed) const {
    BookProbeResult out;
    if (entries_.empty()) return out;

    const std::string key = canonical_sfen_key(pos);
    const auto it = entries_.find(key);
    if (it == entries_.end() || it->second.empty()) return out;

    struct LegalCand {
        Move move;
        const BookEntry* entry;
    };
    std::vector<LegalCand> legal;
    legal.reserve(it->second.size());
    for (const auto& e : it->second) {
        const Move m = pos.parse_usi_move(e.usi_move);
        if (!m.is_none() && is_legal_move(pos, m)) {
            legal.push_back(LegalCand{m, &e});
        }
    }
    if (legal.empty()) return out;

    size_t pick_idx = 0;
    if (!deterministic && legal.size() > 1) {
        std::vector<uint64_t> weights;
        weights.reserve(legal.size());
        for (const auto& c : legal) {
            weights.push_back(std::max<uint32_t>(1, c.entry->weight));
        }
        std::mt19937_64 rng(rng_seed != 0 ? rng_seed : (std::random_device{}() ^ pos.key()));
        std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
        pick_idx = dist(rng);
    }

    const auto& chosen = legal[pick_idx];
    out.move = chosen.move;
    out.score_cp = chosen.entry->score_cp;
    out.weight = chosen.entry->weight;
    out.count = chosen.entry->count;
    return out;
}

} // namespace shogi
