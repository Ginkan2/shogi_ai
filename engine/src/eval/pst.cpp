#include "shogi/eval/pst.hpp"
#include "shogi/eval/material.hpp"
#include "shogi/core/bitboard.hpp"
#include "shogi/core/zobrist.hpp"

namespace shogi {

namespace {

constexpr int file_sym(File f) {
    const int fi = static_cast<int>(f);
    return fi <= 4 ? fi : (8 - fi);
}

// Gentle, well-balanced PSQT bonuses (centipawns) indexed by [relative_rank][file_sym].
// Kept moderate so positional terms guide quiet moves without overriding tactical material.

constexpr Score PST_PAWN[9][5] = {
    {  0,   0,   0,   0,   0},
    { 18,  20,  22,  24,  26},
    { 14,  16,  18,  20,  22},
    {  8,  10,  12,  14,  15},
    {  4,   6,   8,  10,  10},
    {  0,   2,   4,   5,   6},
    {  0,   0,   1,   1,   2},
    { -3,  -3,  -3,  -3,  -3},
    { -5,  -5,  -5,  -5,  -5},
};

constexpr Score PST_LANCE[9][5] = {
    {  0,   0,   0,   0,   0},
    { 10,  12,  12,  12,  12},
    {  8,  10,  10,  10,  10},
    {  6,   8,   8,   8,   8},
    {  4,   5,   6,   6,   6},
    {  2,   3,   4,   4,   4},
    {  1,   2,   2,   2,   2},
    {  0,   1,   1,   1,   1},
    {  0,   0,   0,   0,   0},
};

constexpr Score PST_KNIGHT[9][5] = {
    {  0,   0,   0,   0,   0},
    {  0,   0,   0,   0,   0},
    {  4,  10,  12,  12,  12},
    {  6,  12,  16,  18,  18},
    {  4,  10,  14,  16,  16},
    {  0,   6,  10,  12,  12},
    { -4,   4,   8,   8,   8},
    { -6,  -2,   0,   2,   2},
    { -8,  -4,  -2,  -2,  -2},
};

constexpr Score PST_SILVER[9][5] = {
    { -6,   0,   2,   4,   4},
    {  2,   8,  12,  14,  15},
    {  4,  12,  16,  18,  20},
    {  4,  10,  15,  17,  18},
    {  2,   8,  13,  15,  16},
    {  0,   6,  10,  12,  12},
    { -2,   6,  10,   9,   8},
    { -4,   5,   8,   8,   6},
    { -8,  -2,   2,   1,   0},
};

constexpr Score PST_GOLD[9][5] = {
    { -4,   2,   6,   8,   8},
    {  4,  10,  14,  16,  17},
    {  6,  12,  16,  18,  19},
    {  2,   9,  13,  15,  16},
    {  0,   6,  10,  12,  12},
    { -2,   5,   8,   9,   9},
    { -3,   6,   9,   9,   7},
    { -4,   8,  12,  11,   8},
    { -6,   2,   5,   5,   3},
};

constexpr Score PST_BISHOP[9][5] = {
    { -4,   2,   5,   6,   6},
    {  2,   9,  11,  12,  12},
    {  4,  11,  14,  16,  16},
    {  4,  10,  14,  16,  17},
    {  2,   9,  13,  16,  18},
    {  1,   7,  11,  13,  14},
    {  0,   6,   9,  10,  10},
    { -2,   4,   6,   7,   7},
    { -5,   0,   2,   3,   3},
};

constexpr Score PST_ROOK[9][5] = {
    { 10,  12,  15,  16,  16},
    { 12,  16,  18,  20,  20},
    {  9,  12,  15,  16,  16},
    {  5,   8,  11,  12,  12},
    {  3,   6,   9,  10,  10},
    {  2,   5,   7,   8,   8},
    {  1,   4,   6,   7,   7},
    {  0,   5,   6,   6,   6},
    { -3,   1,   2,   2,   2},
};

constexpr Score PST_PROMOTED_GOLD[9][5] = {
    {  5,  11,  15,  17,  18},
    { 10,  17,  22,  24,  25},
    { 11,  18,  23,  26,  27},
    {  8,  14,  19,  22,  23},
    {  4,   9,  13,  15,  16},
    {  0,   5,   8,   9,   9},
    { -3,   2,   4,   5,   5},
    { -5,   0,   2,   2,   2},
    { -7,  -2,   0,   0,   0},
};

constexpr Score PST_HORSE[9][5] = {
    {  8,  12,  16,  18,  19},
    { 12,  19,  23,  25,  26},
    { 14,  21,  26,  28,  29},
    { 11,  18,  24,  27,  28},
    {  8,  15,  21,  24,  25},
    {  5,  12,  17,  20,  21},
    {  2,   9,  13,  15,  16},
    {  0,   6,   9,  10,  10},
    { -3,   2,   5,   6,   6},
};

constexpr Score PST_DRAGON[9][5] = {
    { 12,  18,  22,  24,  25},
    { 16,  23,  27,  29,  30},
    { 14,  21,  26,  28,  29},
    { 10,  16,  21,  23,  24},
    {  7,  12,  17,  19,  20},
    {  5,   9,  13,  15,  16},
    {  3,   7,  10,  11,  12},
    {  1,   5,   7,   8,   8},
    { -2,   2,   4,   5,   5},
};

constexpr Score PST_KING[9][5] = {
    {-35, -30, -28, -28, -30},
    {-32, -28, -26, -26, -28},
    {-30, -26, -24, -24, -26},
    {-26, -22, -20, -20, -22},
    {-22, -18, -16, -16, -18},
    {-16, -12, -10, -10, -12},
    { -6,   0,   2,   0,  -4},
    {  4,  18,  20,  10,  -2},
    {  6,  16,  15,   6,  -4},
};

inline Score pst_bonus(Color c, PieceType pt, Square sq) {
    const int rr = static_cast<int>(relative_rank(c, sq));
    const int fs = file_sym(file_of(sq));
    switch (pt) {
        case PAWN:       return PST_PAWN[rr][fs];
        case LANCE:      return PST_LANCE[rr][fs];
        case KNIGHT:     return PST_KNIGHT[rr][fs];
        case SILVER:     return PST_SILVER[rr][fs];
        case GOLD:       return PST_GOLD[rr][fs];
        case BISHOP:     return PST_BISHOP[rr][fs];
        case ROOK:       return PST_ROOK[rr][fs];
        case KING:       return PST_KING[rr][fs];
        case PRO_PAWN:
        case PRO_LANCE:
        case PRO_KNIGHT:
        case PRO_SILVER: return PST_PROMOTED_GOLD[rr][fs];
        case HORSE:      return PST_HORSE[rr][fs];
        case DRAGON:     return PST_DRAGON[rr][fs];
        default:         return 0;
    }
}

inline Score piece_square_value(Color c, PieceType pt, Square sq) {
    return MaterialEvaluator::piece_value(pt) + pst_bonus(c, pt, sq);
}

inline Key position_piece_key(const Position& pos) {
    return pos.key() & ~zobrist::SIDE_KEY;
}

} // namespace

Score PstEvaluator::compute_full_mat_pst(const Position& pos) {
    Score diff = 0;

    for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
        const PieceType pt = static_cast<PieceType>(pt_i);
        Bitboard b = pos.pieces(BLACK, pt);
        while (b.any()) {
            diff += piece_square_value(BLACK, pt, b.pop_lsb());
        }
        Bitboard w = pos.pieces(WHITE, pt);
        while (w.any()) {
            diff -= piece_square_value(WHITE, pt, w.pop_lsb());
        }
    }

    const Hand bh = pos.hand(BLACK);
    const Hand wh = pos.hand(WHITE);
    for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
        const PieceType pt = static_cast<PieceType>(pt_i);
        const Score hv = MaterialEvaluator::hand_piece_value(pt);
        diff += hv * (static_cast<Score>(bh.count(pt)) - static_cast<Score>(wh.count(pt)));
    }
    return diff;
}

Score PstEvaluator::compute_king_shelter(const Position& pos) {
    Score diff = 0;
    const Square bk = pos.king_square(BLACK);
    if (bk != SQ_NONE) {
        const Bitboard zone = bb::king_attacks(bk);
        diff += (zone & pos.gold_movers(BLACK)).popcount() * 14
              + (zone & pos.pieces(BLACK, SILVER)).popcount() * 10;
    }
    const Square wk = pos.king_square(WHITE);
    if (wk != SQ_NONE) {
        const Bitboard zone = bb::king_attacks(wk);
        diff -= (zone & pos.gold_movers(WHITE)).popcount() * 14
              + (zone & pos.pieces(WHITE, SILVER)).popcount() * 10;
    }
    return diff;
}

void PstEvaluator::on_set_position(const Position& pos) {
    top_ = 0;
    diff_stack_[0] = compute_full_mat_pst(pos);
    key_stack_[0] = position_piece_key(pos);
}

void PstEvaluator::on_do_move(const Position& pos, Move m) {
    if (top_ < 0 || top_ + 1 >= STACK_SIZE) {
        on_set_position(pos);
        return;
    }

    // `pos` is already updated after `m`; mover is ~pos.side_to_move()
    const Color us = ~pos.side_to_move();
    const Color them = pos.side_to_move();
    const Score sign = (us == BLACK) ? 1 : -1;
    Score delta = 0;

    const Square to = m.to();
    if (m.is_drop()) {
        const PieceType pt = m.drop_piece_type();
        delta -= MaterialEvaluator::hand_piece_value(pt);
        delta += piece_square_value(us, pt, to);
    } else {
        const Square from = m.from();
        const PieceType moved_pt = type_of(m.moved_piece());
        const PieceType placed_pt = m.is_promote() ? promote_piece_type(moved_pt) : moved_pt;

        delta -= piece_square_value(us, moved_pt, from);
        delta += piece_square_value(us, placed_pt, to);

        const Piece cap = m.captured_piece();
        if (cap != NO_PIECE) {
            const PieceType cap_pt = type_of(cap);
            const PieceType raw_cap = unpromote_piece_type(cap_pt);
            // Opponent loses board piece, we gain hand piece
            delta += piece_square_value(them, cap_pt, to);
            delta += MaterialEvaluator::hand_piece_value(raw_cap);
        }
    }

    ++top_;
    diff_stack_[top_] = diff_stack_[top_ - 1] + sign * delta;
    key_stack_[top_] = position_piece_key(pos);
}

void PstEvaluator::on_undo_move(const Position& /*pos*/, Move /*m*/) {
    if (top_ > 0) {
        --top_;
    }
}

Score PstEvaluator::evaluate(const Position& pos) const {
    Score diff;
    if (top_ >= 0 && key_stack_[top_] == position_piece_key(pos)) {
        diff = diff_stack_[top_];
    } else {
        diff = compute_full_mat_pst(pos);
    }
    diff += compute_king_shelter(pos);
    return (pos.side_to_move() == BLACK) ? diff : -diff;
}

} // namespace shogi
