#include "shogi/eval/material.hpp"

namespace shogi {

namespace {

// Standard baseline centipawn values for Shogi pieces
constexpr Score BOARD_VALUE[PIECE_TYPE_NB] = {
    0,     // NO_PIECE_TYPE
    100,   // PAWN
    350,   // LANCE
    400,   // KNIGHT
    550,   // SILVER
    850,   // BISHOP
    1000,  // ROOK
    600,   // GOLD
    0,     // KING
    600,   // PRO_PAWN
    600,   // PRO_LANCE
    600,   // PRO_KNIGHT
    600,   // PRO_SILVER
    1150,  // HORSE
    1300   // DRAGON
};

// Pieces in hand have slightly higher utility due to drop mobility
constexpr Score HAND_VALUE[PIECE_HAND_NB] = {
    0,     // NO_PIECE_TYPE
    105,   // PAWN
    365,   // LANCE
    420,   // KNIGHT
    575,   // SILVER
    890,   // BISHOP
    1050,  // ROOK
    630    // GOLD
};

} // namespace

Score MaterialEvaluator::piece_value(PieceType pt) {
    return BOARD_VALUE[pt];
}

Score MaterialEvaluator::hand_piece_value(PieceType pt) {
    return HAND_VALUE[pt];
}

Score MaterialEvaluator::evaluate(const Position& pos) const {
    Score black_score = 0;
    Score white_score = 0;

    // Board pieces
    for (int pt_i = PAWN; pt_i < PIECE_TYPE_NB; ++pt_i) {
        const PieceType pt = static_cast<PieceType>(pt_i);
        if (pt == KING) continue;
        const Score val = BOARD_VALUE[pt];
        black_score += val * pos.pieces(BLACK, pt).popcount();
        white_score += val * pos.pieces(WHITE, pt).popcount();
    }

    // Hand pieces
    const Hand bh = pos.hand(BLACK);
    const Hand wh = pos.hand(WHITE);
    for (int pt_i = PAWN; pt_i < PIECE_HAND_NB; ++pt_i) {
        const PieceType pt = static_cast<PieceType>(pt_i);
        const Score val = HAND_VALUE[pt];
        black_score += val * static_cast<Score>(bh.count(pt));
        white_score += val * static_cast<Score>(wh.count(pt));
    }

    const Score diff = black_score - white_score;
    return (pos.side_to_move() == BLACK) ? diff : -diff;
}

} // namespace shogi
