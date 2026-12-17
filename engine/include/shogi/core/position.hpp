#pragma once

#include "shogi/core/bitboard.hpp"
#include "shogi/core/types.hpp"

#include <deque>
#include <string>
#include <string_view>

namespace shogi {

// Initial Hirate SFEN
inline constexpr std::string_view STARTPOS_SFEN =
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

struct StateInfo {
    Key board_key = 0;
    Key hand_key = 0;
    Bitboard checkers;
    Bitboard blockers[COLOR_NB];
    int continuous_check[COLOR_NB] = {0, 0};
    int plies_from_null = 0;
    Move last_move = Move::none();
    StateInfo* prev = nullptr;

    Key key() const { return board_key ^ hand_key; }
};

class Position {
public:
    Position();

    // Initialize position from SFEN string. Returns false on parse error.
    bool set_sfen(std::string_view sfen, StateInfo& root_state);
    bool set_startpos(StateInfo& root_state) { return set_sfen(STARTPOS_SFEN, root_state); }

    std::string to_sfen() const;
    std::string pretty() const;

    // Board & hand queries
    Piece piece_on(Square sq) const { return board_[sq]; }
    Color side_to_move() const { return side_to_move_; }
    Hand hand(Color c) const { return hand_[c]; }
    Square king_square(Color c) const { return king_sq_[c]; }
    int game_ply() const { return game_ply_; }

    Bitboard occupied() const { return by_color_bb_[BLACK] | by_color_bb_[WHITE]; }
    Bitboard empty_bb() const { return ~occupied(); }
    Bitboard pieces(Color c) const { return by_color_bb_[c]; }
    Bitboard pieces(PieceType pt) const { return by_type_bb_[pt]; }
    Bitboard pieces(Color c, PieceType pt) const { return by_color_bb_[c] & by_type_bb_[pt]; }
    Bitboard pieces(Color c, PieceType pt1, PieceType pt2) const {
        return by_color_bb_[c] & (by_type_bb_[pt1] | by_type_bb_[pt2]);
    }
    Bitboard gold_movers(Color c) const {
        return by_color_bb_[c] & (by_type_bb_[GOLD] | by_type_bb_[PRO_PAWN]
                                  | by_type_bb_[PRO_LANCE] | by_type_bb_[PRO_KNIGHT]
                                  | by_type_bb_[PRO_SILVER]);
    }

    // Current state info queries
    const StateInfo* state() const { return st_; }
    Key key() const { return st_->key(); }
    Key board_key() const { return st_->board_key; }
    Key hand_key() const { return st_->hand_key; }
    Bitboard checkers() const { return st_->checkers; }
    bool in_check() const { return st_->checkers.any(); }
    Bitboard blockers_for_king(Color c) const { return st_->blockers[c]; }
    Bitboard pinned(Color c) const { return st_->blockers[c] & by_color_bb_[c]; }

    // Attack detection
    Bitboard attackers_to(Color attacker_color, Square sq, const Bitboard& occ) const;
    Bitboard attackers_to(Color attacker_color, Square sq) const {
        return attackers_to(attacker_color, sq, occupied());
    }
    Bitboard attackers_to(Square sq, const Bitboard& occ) const {
        return attackers_to(BLACK, sq, occ) | attackers_to(WHITE, sq, occ);
    }

    // Move execution (zero heap allocation; caller owns StateInfo on stack)
    void do_move(Move m, StateInfo& new_st);
    void undo_move(Move m);

    // Null move (pass turn) for Null Move Pruning. Precondition: !in_check().
    void do_null_move(StateInfo& new_st);
    void undo_null_move();

    // Special Shogi rule checks
    // Checks whether dropping a pawn by side_to_move_ on `to` is illegal uchifuzume (打ち歩詰め).
    bool is_pawn_drop_mate(Square to) const;

    // Checks 4-fold repetition (千日手) and perpetual check repetition (連続王手の千日手).
    RepetitionState is_repetition(int max_ply = 1024) const;

    // Shogi Static Exchange Evaluation: returns true if swap-off net gain >= threshold.
    bool see_ge(Move m, Score threshold = 0) const;

    // Parse a USI move string (e.g. "7g7f", "2b8h+", "P*5e") into a full Move in this position.
    // Returns Move::none() if malformed or invalid piece/square.
    Move parse_usi_move(std::string_view usi_str) const;

    // Sanity check for debugging & unit tests (verifies bitboards, king_sq, zobrist keys)
    bool is_consistent() const;

    // Deep-copy position along with its full StateInfo repetition history (for Lazy SMP threads)
    Position clone_with_history(std::deque<StateInfo>& out_history) const;

private:
    void clear();
    void put_piece(Piece pc, Square sq);
    void remove_piece(Square sq);
    void update_check_info(StateInfo& st) const;
    Bitboard compute_blockers(Color king_color) const;

    Piece board_[SQ_NB];
    Bitboard by_type_bb_[PIECE_TYPE_NB];
    Bitboard by_color_bb_[COLOR_NB];
    Hand hand_[COLOR_NB];
    Square king_sq_[COLOR_NB];
    Color side_to_move_;
    int game_ply_;
    StateInfo* st_;
};

} // namespace shogi
