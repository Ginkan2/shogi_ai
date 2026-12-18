#pragma once

#include "shogi/core/position.hpp"
#include "shogi/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shogi {

// Maximum legal moves in any reachable Shogi position is 593.
inline constexpr size_t MAX_MOVES = 600;

class MoveList {
public:
    MoveList() : size_(0) {}

    void clear() { size_ = 0; }
    void push(Move m) { moves_[size_++] = m; }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }

    Move& operator[](size_t i) { return moves_[i]; }
    Move operator[](size_t i) const { return moves_[i]; }
    Move* begin() { return moves_; }
    Move* end() { return moves_ + size_; }
    const Move* begin() const { return moves_; }
    const Move* end() const { return moves_ + size_; }

    bool contains(Move m) const {
        for (size_t i = 0; i < size_; ++i) {
            if (moves_[i] == m) return true;
        }
        return false;
    }

private:
    Move moves_[MAX_MOVES];
    size_t size_;
};

// Generate all strictly legal moves for pos.side_to_move().
// Enforces: check evasion, pins, king safety, mandatory promotion,
//           nifu (two pawns on a file), dead-rank drops, and uchifuzume (pawn drop mate).
void generate_legal(const Position& pos, MoveList& list);

// Generate strictly legal tactical moves (captures and promotions) for Quiescence Search.
// Precondition: !pos.in_check() (when in check, use generate_legal for evasions).
void generate_captures(const Position& pos, MoveList& list);

// Generate strictly legal quiet moves (non-capturing, non-promoting board moves + drops).
// Precondition: !pos.in_check(). Forms an exact disjoint partition of generate_legal with generate_captures.
void generate_quiets(const Position& pos, MoveList& list);

// Generate all strictly legal checking moves (direct checks, discovered checks, and drops).
// Works whether or not pos.in_check() is currently true (including counter-checks).
void generate_checks(const Position& pos, MoveList& list);

// Fast exact 1-ply checkmate detector (zero false positives).
// Precondition: !pos.in_check(). Returns a mating Move if found, else Move::none().
Move find_mate_in_1(const Position& pos);

// Check whether a given move is strictly legal in pos.
bool is_legal_move(const Position& pos, Move m);

// Perft: count total leaf nodes at given depth.
uint64_t perft(Position& pos, int depth);

// Perft divide: return (move, subtree node count) for every legal root move.
std::vector<std::pair<Move, uint64_t>> perft_divide(Position& pos, int depth);

} // namespace shogi
