#include "shogi/core/movegen.hpp"

namespace shogi {

namespace {

inline bool must_promote(Color us, PieceType pt, Square to) {
    const Rank rr = relative_rank(us, to);
    if (pt == PAWN || pt == LANCE) {
        return rr == RANK_1;
    }
    if (pt == KNIGHT) {
        return rr <= RANK_2;
    }
    return false;
}

template <Color Us>
void emit_board_moves(const Position& pos, PieceType pt, Square from, Bitboard targets, MoveList& list) {
    const Piece moved = make_piece(Us, pt);
    const bool from_in_zone = is_promotion_zone(Us, from);
    const bool promotable = can_promote(pt);

    while (targets.any()) {
        const Square to = targets.pop_lsb();
        const Piece captured = pos.piece_on(to);

        if (promotable && (from_in_zone || is_promotion_zone(Us, to))) {
            list.push(Move::make_move(from, to, moved, captured, true));
            if (!must_promote(Us, pt, to)) {
                list.push(Move::make_move(from, to, moved, captured, false));
            }
        } else {
            list.push(Move::make_move(from, to, moved, captured, false));
        }
    }
}

template <Color Us>
void generate_king_moves(const Position& pos, MoveList& list) {
    const Square ksq = pos.king_square(Us);
    if (ksq == SQ_NONE) return;

    constexpr Color Them = ~Us;
    const Bitboard occ_no_king = pos.occupied() ^ bb::square_bb(ksq);
    Bitboard targets = bb::king_attacks(ksq) & ~pos.pieces(Us);

    while (targets.any()) {
        const Square to = targets.pop_lsb();
        if (pos.attackers_to(Them, to, occ_no_king).none()) {
            list.push(Move::make_move(ksq, to, make_piece(Us, KING), pos.piece_on(to), false));
        }
    }
}

template <Color Us, bool InCheck>
void generate_non_king_board_moves(const Position& pos, const Bitboard& target_mask, MoveList& list) {
    const Square ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupied();
    const Bitboard pinned = pos.pinned(Us);
    // In single check, no pinned piece can legally capture or block the checker.
    const Bitboard movable_mask = InCheck ? ~pinned : Bitboard::all();

    auto gen_piece = [&](PieceType pt, auto attack_fn) {
        Bitboard bb_pieces = pos.pieces(Us, pt) & movable_mask;
        while (bb_pieces.any()) {
            const Square from = bb_pieces.pop_lsb();
            Bitboard att = attack_fn(from) & target_mask;
            if constexpr (!InCheck) {
                if (pinned.test(from)) {
                    att &= bb::line_bb(ksq, from);
                }
            }
            if (att.any()) {
                emit_board_moves<Us>(pos, pt, from, att, list);
            }
        }
    };

    gen_piece(PAWN,   [&](Square sq) { return bb::pawn_attacks(Us, sq); });
    gen_piece(LANCE,  [&](Square sq) { return bb::lance_attacks(Us, sq, occ); });
    gen_piece(KNIGHT, [&](Square sq) { return bb::knight_attacks(Us, sq); });
    gen_piece(SILVER, [&](Square sq) { return bb::silver_attacks(Us, sq); });
    gen_piece(BISHOP, [&](Square sq) { return bb::bishop_attacks(sq, occ); });
    gen_piece(ROOK,   [&](Square sq) { return bb::rook_attacks(sq, occ); });
    gen_piece(GOLD,       [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece(PRO_PAWN,   [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece(PRO_LANCE,  [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece(PRO_KNIGHT, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece(PRO_SILVER, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece(HORSE,      [&](Square sq) { return bb::horse_attacks(sq, occ); });
    gen_piece(DRAGON,     [&](Square sq) { return bb::dragon_attacks(sq, occ); });
}

template <Color Us>
void generate_drops(const Position& pos, const Bitboard& drop_target_mask, MoveList& list) {
    const Hand h = pos.hand(Us);
    if (h.empty() || drop_target_mask.none()) return;

    constexpr Color Them = ~Us;
    const Bitboard rank_last = (Us == BLACK) ? bb::rank_bb(RANK_1) : bb::rank_bb(RANK_9);
    const Bitboard rank_last2 = rank_last | ((Us == BLACK) ? bb::rank_bb(RANK_2) : bb::rank_bb(RANK_8));

    // 1. Pawn drops (exclude last rank, nifu files, and uchifuzume)
    if (h.has(PAWN)) {
        Bitboard targets = drop_target_mask & ~rank_last;

        // Exclude files that already contain an unpromoted pawn of Us (二歩禁止)
        Bitboard our_pawns = pos.pieces(Us, PAWN);
        while (our_pawns.any()) {
            const Square psq = our_pawns.pop_lsb();
            targets &= ~bb::file_bb(file_of(psq));
        }

        // Precompute the single square (if any) where a pawn drop checks opponent's king
        const Square them_ksq = pos.king_square(Them);
        Square check_sq = SQ_NONE;
        if (them_ksq != SQ_NONE) {
            Bitboard check_bb = bb::pawn_attacks(Them, them_ksq);
            if (check_bb.any()) {
                check_sq = check_bb.lsb();
            }
        }

        while (targets.any()) {
            const Square to = targets.pop_lsb();
            if (to == check_sq && pos.is_pawn_drop_mate(to)) {
                continue; // Illegal uchifuzume (打ち歩詰め)
            }
            list.push(Move::make_drop(PAWN, to, Us));
        }
    }

    // 2. Lance drops (exclude last rank)
    if (h.has(LANCE)) {
        Bitboard targets = drop_target_mask & ~rank_last;
        while (targets.any()) {
            list.push(Move::make_drop(LANCE, targets.pop_lsb(), Us));
        }
    }

    // 3. Knight drops (exclude last two ranks)
    if (h.has(KNIGHT)) {
        Bitboard targets = drop_target_mask & ~rank_last2;
        while (targets.any()) {
            list.push(Move::make_drop(KNIGHT, targets.pop_lsb(), Us));
        }
    }

    // 4. Silver, Bishop, Rook, Gold drops (any empty square in target mask)
    static constexpr PieceType FREE_DROP_TYPES[4] = {SILVER, BISHOP, ROOK, GOLD};
    for (PieceType pt : FREE_DROP_TYPES) {
        if (!h.has(pt)) continue;
        Bitboard targets = drop_target_mask;
        while (targets.any()) {
            list.push(Move::make_drop(pt, targets.pop_lsb(), Us));
        }
    }
}

template <Color Us>
void generate_legal_for_color(const Position& pos, MoveList& list) {
    list.clear();

    // King moves are always generated
    generate_king_moves<Us>(pos, list);

    if (pos.in_check()) {
        const Bitboard checkers = pos.checkers();
        // Double check: only king evasions are legal
        if (checkers.more_than_one()) {
            return;
        }
        const Square ksq = pos.king_square(Us);
        const Square checker_sq = checkers.lsb();
        const Bitboard between = bb::between_bb(ksq, checker_sq);
        const Bitboard evasion_targets = between | bb::square_bb(checker_sq);

        generate_non_king_board_moves<Us, true>(pos, evasion_targets, list);
        generate_drops<Us>(pos, between, list);
    } else {
        const Bitboard target_mask = ~pos.pieces(Us);
        generate_non_king_board_moves<Us, false>(pos, target_mask, list);
        generate_drops<Us>(pos, pos.empty_bb(), list);
    }
}

template <Color Us>
void generate_captures_for_color(const Position& pos, MoveList& list) {
    list.clear();

    constexpr Color Them = ~Us;
    const Square ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupied();
    const Bitboard pinned = pos.pinned(Us);
    const Bitboard enemies = pos.pieces(Them);
    const Bitboard empty = pos.empty_bb();
    const Bitboard promo_zone = bb::promotion_zone_bb(Us);

    // 1. King captures
    if (ksq != SQ_NONE) {
        const Bitboard occ_no_king = occ ^ bb::square_bb(ksq);
        Bitboard targets = bb::king_attacks(ksq) & enemies;
        while (targets.any()) {
            const Square to = targets.pop_lsb();
            if (pos.attackers_to(Them, to, occ_no_king).none()) {
                list.push(Move::make_move(ksq, to, make_piece(Us, KING), pos.piece_on(to), false));
            }
        }
    }

    // 2. Non-king captures and (for promotable pieces) quiet promotions
    auto gen_tactical = [&](PieceType pt, auto attack_fn) {
        const bool promotable = can_promote(pt);
        Bitboard bb_pieces = pos.pieces(Us, pt);
        while (bb_pieces.any()) {
            const Square from = bb_pieces.pop_lsb();
            Bitboard att = attack_fn(from);
            if (pinned.test(from)) {
                att &= bb::line_bb(ksq, from);
            }

            // Captures (both promoted and unpromoted where legal)
            Bitboard caps = att & enemies;
            if (caps.any()) {
                emit_board_moves<Us>(pos, pt, from, caps, list);
            }

            // Quiet promotions (non-captures that promote)
            if (promotable) {
                Bitboard quiet_promos = is_promotion_zone(Us, from)
                                            ? (att & empty)
                                            : (att & empty & promo_zone);
                const Piece moved = make_piece(Us, pt);
                while (quiet_promos.any()) {
                    const Square to = quiet_promos.pop_lsb();
                    list.push(Move::make_move(from, to, moved, NO_PIECE, true));
                }
            }
        }
    };

    gen_tactical(PAWN,   [&](Square sq) { return bb::pawn_attacks(Us, sq); });
    gen_tactical(LANCE,  [&](Square sq) { return bb::lance_attacks(Us, sq, occ); });
    gen_tactical(KNIGHT, [&](Square sq) { return bb::knight_attacks(Us, sq); });
    gen_tactical(SILVER, [&](Square sq) { return bb::silver_attacks(Us, sq); });
    gen_tactical(BISHOP, [&](Square sq) { return bb::bishop_attacks(sq, occ); });
    gen_tactical(ROOK,   [&](Square sq) { return bb::rook_attacks(sq, occ); });
    gen_tactical(GOLD,       [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_tactical(PRO_PAWN,   [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_tactical(PRO_LANCE,  [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_tactical(PRO_KNIGHT, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_tactical(PRO_SILVER, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_tactical(HORSE,      [&](Square sq) { return bb::horse_attacks(sq, occ); });
    gen_tactical(DRAGON,     [&](Square sq) { return bb::dragon_attacks(sq, occ); });
}

template <Color Us>
void generate_quiets_for_color(const Position& pos, MoveList& list) {
    list.clear();

    constexpr Color Them = ~Us;
    const Square ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupied();
    const Bitboard pinned = pos.pinned(Us);
    const Bitboard empty = pos.empty_bb();

    // 1. King quiet moves (empty squares not attacked by Them)
    if (ksq != SQ_NONE) {
        const Bitboard occ_no_king = occ ^ bb::square_bb(ksq);
        Bitboard targets = bb::king_attacks(ksq) & empty;
        while (targets.any()) {
            const Square to = targets.pop_lsb();
            if (pos.attackers_to(Them, to, occ_no_king).none()) {
                list.push(Move::make_move(ksq, to, make_piece(Us, KING), NO_PIECE, false));
            }
        }
    }

    // 2. Non-king quiet non-promoting board moves
    auto gen_quiet = [&](PieceType pt, auto attack_fn) {
        const Piece moved = make_piece(Us, pt);
        Bitboard bb_pieces = pos.pieces(Us, pt);
        while (bb_pieces.any()) {
            const Square from = bb_pieces.pop_lsb();
            Bitboard att = attack_fn(from) & empty;
            if (pinned.test(from)) {
                att &= bb::line_bb(ksq, from);
            }
            while (att.any()) {
                const Square to = att.pop_lsb();
                if (!must_promote(Us, pt, to)) {
                    list.push(Move::make_move(from, to, moved, NO_PIECE, false));
                }
            }
        }
    };

    gen_quiet(PAWN,   [&](Square sq) { return bb::pawn_attacks(Us, sq); });
    gen_quiet(LANCE,  [&](Square sq) { return bb::lance_attacks(Us, sq, occ); });
    gen_quiet(KNIGHT, [&](Square sq) { return bb::knight_attacks(Us, sq); });
    gen_quiet(SILVER, [&](Square sq) { return bb::silver_attacks(Us, sq); });
    gen_quiet(BISHOP, [&](Square sq) { return bb::bishop_attacks(sq, occ); });
    gen_quiet(ROOK,   [&](Square sq) { return bb::rook_attacks(sq, occ); });
    gen_quiet(GOLD,       [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_quiet(PRO_PAWN,   [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_quiet(PRO_LANCE,  [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_quiet(PRO_KNIGHT, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_quiet(PRO_SILVER, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_quiet(HORSE,      [&](Square sq) { return bb::horse_attacks(sq, occ); });
    gen_quiet(DRAGON,     [&](Square sq) { return bb::dragon_attacks(sq, occ); });

    // 3. Drops onto empty squares
    generate_drops<Us>(pos, empty, list);
}

} // namespace

void generate_legal(const Position& pos, MoveList& list) {
    if (pos.side_to_move() == BLACK) {
        generate_legal_for_color<BLACK>(pos, list);
    } else {
        generate_legal_for_color<WHITE>(pos, list);
    }
}

void generate_captures(const Position& pos, MoveList& list) {
    if (pos.side_to_move() == BLACK) {
        generate_captures_for_color<BLACK>(pos, list);
    } else {
        generate_captures_for_color<WHITE>(pos, list);
    }
}

void generate_quiets(const Position& pos, MoveList& list) {
    if (pos.side_to_move() == BLACK) {
        generate_quiets_for_color<BLACK>(pos, list);
    } else {
        generate_quiets_for_color<WHITE>(pos, list);
    }
}

namespace {

template <Color Us>
void generate_checks_for_color(const Position& pos, MoveList& list) {
    list.clear();

    constexpr Color Them = ~Us;
    const Square them_ksq = pos.king_square(Them);
    if (them_ksq == SQ_NONE) return;

    const Square our_ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupied();
    const Bitboard our_pieces = pos.pieces(Us);
    const Bitboard pinned = pos.pinned(Us);
    const Bitboard dc_candidates = pos.blockers_for_king(Them) & our_pieces;
    const bool in_check = pos.in_check();

    // 1. King discovered checks (legal whether or not we are in check)
    if (our_ksq != SQ_NONE && dc_candidates.test(our_ksq)) {
        const Bitboard occ_no_king = occ ^ bb::square_bb(our_ksq);
        Bitboard targets = bb::king_attacks(our_ksq) & ~our_pieces & ~bb::line_bb(them_ksq, our_ksq);
        while (targets.any()) {
            const Square to = targets.pop_lsb();
            if (pos.attackers_to(Them, to, occ_no_king).none()) {
                list.push(Move::make_move(our_ksq, to, make_piece(Us, KING), pos.piece_on(to), false));
            }
        }
    }

    Bitboard evasion_targets = ~our_pieces;
    Bitboard drop_targets = pos.empty_bb();
    if (in_check) {
        const Bitboard checkers = pos.checkers();
        if (checkers.more_than_one()) {
            return; // Double check: only king evasions are legal
        }
        const Square checker_sq = checkers.lsb();
        const Bitboard between = bb::between_bb(our_ksq, checker_sq);
        evasion_targets = between | bb::square_bb(checker_sq);
        drop_targets = between;
    }

    // Direct check target squares for each piece type of Us
    Bitboard check_sq[PIECE_TYPE_NB]{};
    check_sq[PAWN]   = bb::pawn_attacks(Them, them_ksq);
    check_sq[LANCE]  = bb::lance_attacks(Them, them_ksq, occ);
    check_sq[KNIGHT] = bb::knight_attacks(Them, them_ksq);
    check_sq[SILVER] = bb::silver_attacks(Them, them_ksq);
    check_sq[GOLD]   = bb::gold_attacks(Them, them_ksq);
    check_sq[BISHOP] = bb::bishop_attacks(them_ksq, occ);
    check_sq[ROOK]   = bb::rook_attacks(them_ksq, occ);
    check_sq[PRO_PAWN]   = check_sq[GOLD];
    check_sq[PRO_LANCE]  = check_sq[GOLD];
    check_sq[PRO_KNIGHT] = check_sq[GOLD];
    check_sq[PRO_SILVER] = check_sq[GOLD];
    check_sq[HORSE]  = bb::horse_attacks(them_ksq, occ);
    check_sq[DRAGON] = bb::dragon_attacks(them_ksq, occ);

    // 2. Non-king board checking moves (direct + discovered)
    const Bitboard movable_mask = in_check ? ~pinned : Bitboard::all();
    const Bitboard promo_zone = bb::promotion_zone_bb(Us);

    auto gen_piece_checks = [&](PieceType pt, auto attack_fn) {
        const bool promotable = can_promote(pt);
        const Piece moved = make_piece(Us, pt);
        const Bitboard direct_unprom = check_sq[pt];
        const Bitboard direct_prom = promotable ? check_sq[promote_piece_type(pt)] : Bitboard::empty();

        Bitboard bb_pieces = pos.pieces(Us, pt) & movable_mask;
        while (bb_pieces.any()) {
            const Square from = bb_pieces.pop_lsb();
            Bitboard att = attack_fn(from) & evasion_targets;
            if (!in_check && pinned.test(from)) {
                att &= bb::line_bb(our_ksq, from);
            }
            if (att.none()) continue;

            if (dc_candidates.test(from)) {
                const Bitboard dc_line = bb::line_bb(them_ksq, from);
                Bitboard dc_targets = att & ~dc_line;
                if (dc_targets.any()) {
                    emit_board_moves<Us>(pos, pt, from, dc_targets, list);
                }
                att &= dc_line;
                if (att.none()) continue;
            }

            if (promotable) {
                const bool from_in_zone = is_promotion_zone(Us, from);
                Bitboard prom_targets = from_in_zone ? (att & direct_prom) : (att & direct_prom & promo_zone);
                while (prom_targets.any()) {
                    const Square to = prom_targets.pop_lsb();
                    list.push(Move::make_move(from, to, moved, pos.piece_on(to), true));
                }
                Bitboard unprom_targets = att & direct_unprom;
                while (unprom_targets.any()) {
                    const Square to = unprom_targets.pop_lsb();
                    if (!must_promote(Us, pt, to)) {
                        list.push(Move::make_move(from, to, moved, pos.piece_on(to), false));
                    }
                }
            } else {
                Bitboard targets = att & direct_unprom;
                while (targets.any()) {
                    const Square to = targets.pop_lsb();
                    list.push(Move::make_move(from, to, moved, pos.piece_on(to), false));
                }
            }
        }
    };

    gen_piece_checks(PAWN,   [&](Square sq) { return bb::pawn_attacks(Us, sq); });
    gen_piece_checks(LANCE,  [&](Square sq) { return bb::lance_attacks(Us, sq, occ); });
    gen_piece_checks(KNIGHT, [&](Square sq) { return bb::knight_attacks(Us, sq); });
    gen_piece_checks(SILVER, [&](Square sq) { return bb::silver_attacks(Us, sq); });
    gen_piece_checks(BISHOP, [&](Square sq) { return bb::bishop_attacks(sq, occ); });
    gen_piece_checks(ROOK,   [&](Square sq) { return bb::rook_attacks(sq, occ); });
    gen_piece_checks(GOLD,       [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece_checks(PRO_PAWN,   [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece_checks(PRO_LANCE,  [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece_checks(PRO_KNIGHT, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece_checks(PRO_SILVER, [&](Square sq) { return bb::gold_attacks(Us, sq); });
    gen_piece_checks(HORSE,      [&](Square sq) { return bb::horse_attacks(sq, occ); });
    gen_piece_checks(DRAGON,     [&](Square sq) { return bb::dragon_attacks(sq, occ); });

    // 3. Drop checks (ordered with high-value / close checks)
    const Hand h = pos.hand(Us);
    if (h.empty() || drop_targets.none()) return;

    const Bitboard rank_last = (Us == BLACK) ? bb::rank_bb(RANK_1) : bb::rank_bb(RANK_9);
    const Bitboard rank_last2 = rank_last | ((Us == BLACK) ? bb::rank_bb(RANK_2) : bb::rank_bb(RANK_8));

    if (h.has(GOLD)) {
        Bitboard targets = drop_targets & check_sq[GOLD];
        while (targets.any()) list.push(Move::make_drop(GOLD, targets.pop_lsb(), Us));
    }
    if (h.has(ROOK)) {
        Bitboard targets = drop_targets & check_sq[ROOK];
        while (targets.any()) list.push(Move::make_drop(ROOK, targets.pop_lsb(), Us));
    }
    if (h.has(SILVER)) {
        Bitboard targets = drop_targets & check_sq[SILVER];
        while (targets.any()) list.push(Move::make_drop(SILVER, targets.pop_lsb(), Us));
    }
    if (h.has(BISHOP)) {
        Bitboard targets = drop_targets & check_sq[BISHOP];
        while (targets.any()) list.push(Move::make_drop(BISHOP, targets.pop_lsb(), Us));
    }
    if (h.has(KNIGHT)) {
        Bitboard targets = drop_targets & check_sq[KNIGHT] & ~rank_last2;
        while (targets.any()) list.push(Move::make_drop(KNIGHT, targets.pop_lsb(), Us));
    }
    if (h.has(LANCE)) {
        Bitboard targets = drop_targets & check_sq[LANCE] & ~rank_last;
        while (targets.any()) list.push(Move::make_drop(LANCE, targets.pop_lsb(), Us));
    }
    if (h.has(PAWN)) {
        Bitboard targets = drop_targets & check_sq[PAWN] & ~rank_last;
        if (targets.any()) {
            const Square to = targets.lsb();
            if ((pos.pieces(Us, PAWN) & bb::file_bb(file_of(to))).none() && !pos.is_pawn_drop_mate(to)) {
                list.push(Move::make_drop(PAWN, to, Us));
            }
        }
    }
}

} // namespace

void generate_checks(const Position& pos, MoveList& list) {
    if (pos.side_to_move() == BLACK) {
        generate_checks_for_color<BLACK>(pos, list);
    } else {
        generate_checks_for_color<WHITE>(pos, list);
    }
}

namespace {

template <Color Us>
Move find_mate_in_1_for_color(const Position& pos) {
    constexpr Color Them = ~Us;
    const Square them_ksq = pos.king_square(Them);
    if (them_ksq == SQ_NONE || pos.in_check()) {
        return Move::none();
    }

    const Square our_ksq = pos.king_square(Us);
    const Bitboard occ = pos.occupied();
    const Bitboard empty = pos.empty_bb();
    const Bitboard king_zone = bb::king_attacks(them_ksq);
    const Bitboard them_pieces = pos.pieces(Them);
    const Bitboard them_pinned = pos.pinned(Them);
    const Bitboard our_pinned = pos.pinned(Us);
    const Bitboard rank_last = (Us == BLACK) ? bb::rank_bb(RANK_1) : bb::rank_bb(RANK_9);
    const Bitboard rank_last2 = rank_last | ((Us == BLACK) ? bb::rank_bb(RANK_2) : bb::rank_bb(RANK_8));

    // Helper: check whether dropping piece `pt` at `to` (which checks `them_ksq` with no interposition)
    // leaves `them` with zero legal responses.
    auto is_contact_drop_mate = [&](PieceType pt, Square to) -> bool {
        // 1. If contact check (not knight), `to` must be defended by `us` so opponent King can't capture it
        if (pt != KNIGHT && pos.attackers_to(Us, to, occ).none()) {
            return false;
        }
        // 2. Can any non-King piece of `them` legally capture `to`?
        Bitboard capturers = pos.attackers_to(Them, to, occ) & ~bb::square_bb(them_ksq);
        while (capturers.any()) {
            const Square csq = capturers.pop_lsb();
            if (!them_pinned.test(csq) || bb::aligned(them_ksq, csq, to)) {
                return false;
            }
        }
        // 3. Can `them_ksq` escape to any adjacent square?
        const Bitboard occ_after = (occ ^ bb::square_bb(them_ksq)) | bb::square_bb(to);
        Bitboard escapes = (king_zone & ~them_pieces) & ~bb::piece_attacks(Us, pt, to, occ_after);
        if (pt != KNIGHT) {
            escapes &= ~bb::square_bb(to); // Already verified defended above
        }
        while (escapes.any()) {
            const Square esq = escapes.pop_lsb();
            if (pos.attackers_to(Us, esq, occ_after).none()) {
                return false;
            }
        }
        return true;
    };

    // --- 1. Fast drop mates (GOLD, ROOK, SILVER, BISHOP, LANCE, KNIGHT; never PAWN = uchifuzume) ---
    const Hand h = pos.hand(Us);
    if (!h.empty()) {
        if (h.has(GOLD)) {
            Bitboard cands = bb::gold_attacks(Them, them_ksq) & empty;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(GOLD, to)) return Move::make_drop(GOLD, to, Us);
            }
        }
        if (h.has(ROOK)) {
            Bitboard cands = bb::rook_attacks(them_ksq, occ) & king_zone & empty;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(ROOK, to)) return Move::make_drop(ROOK, to, Us);
            }
        }
        if (h.has(SILVER)) {
            Bitboard cands = bb::silver_attacks(Them, them_ksq) & empty;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(SILVER, to)) return Move::make_drop(SILVER, to, Us);
            }
        }
        if (h.has(BISHOP)) {
            Bitboard cands = bb::bishop_attacks(them_ksq, occ) & king_zone & empty;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(BISHOP, to)) return Move::make_drop(BISHOP, to, Us);
            }
        }
        if (h.has(LANCE)) {
            Bitboard cands = bb::pawn_attacks(Them, them_ksq) & empty & ~rank_last;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(LANCE, to)) return Move::make_drop(LANCE, to, Us);
            }
        }
        if (h.has(KNIGHT)) {
            Bitboard cands = bb::knight_attacks(Them, them_ksq) & empty & ~rank_last2;
            while (cands.any()) {
                const Square to = cands.pop_lsb();
                if (is_contact_drop_mate(KNIGHT, to)) return Move::make_drop(KNIGHT, to, Us);
            }
        }
    }

    // --- 2. Fast contact board-move mates onto squares adjacent to `them_ksq` ---
    Bitboard adj_targets = king_zone & ~pos.pieces(Us);
    while (adj_targets.any()) {
        const Square to = adj_targets.pop_lsb();
        Bitboard movers = pos.attackers_to(Us, to, occ);
        if (our_ksq != SQ_NONE) {
            movers &= ~bb::square_bb(our_ksq); // King cannot move adjacent to opponent King
        }
        while (movers.any()) {
            const Square from = movers.pop_lsb();
            // Check our own pin constraint
            if (our_pinned.test(from) && !bb::aligned(our_ksq, from, to)) {
                continue;
            }

            const Piece moved = pos.piece_on(from);
            const PieceType pt = type_of(moved);
            const bool can_prom = can_promote(pt) && (is_promotion_zone(Us, from) || is_promotion_zone(Us, to));

            const Bitboard occ_no_from = (occ ^ bb::square_bb(from)) | bb::square_bb(to);

            // Conservative zero-false-positive check: `to` must remain defended by another `us` piece,
            // and no non-King `them` piece (excluding a captured piece at `to`) may attack `to`.
            if ((pos.attackers_to(Us, to, occ_no_from) & ~bb::square_bb(from)).none()) {
                continue;
            }
            if ((pos.attackers_to(Them, to, occ_no_from) & ~bb::square_bb(them_ksq) & ~bb::square_bb(to)).any()) {
                continue;
            }

            const Bitboard occ_king_gone = occ_no_from ^ bb::square_bb(them_ksq);
            const Bitboard base_escapes = king_zone & ~them_pieces & ~bb::square_bb(to);

            auto check_placed = [&](bool promote) -> bool {
                const PieceType placed_pt = promote ? promote_piece_type(pt) : pt;
                if (!bb::piece_attacks(Us, placed_pt, to, occ_no_from).test(them_ksq)) {
                    return false;
                }
                Bitboard escapes = base_escapes & ~bb::piece_attacks(Us, placed_pt, to, occ_king_gone);
                while (escapes.any()) {
                    const Square esq = escapes.pop_lsb();
                    if ((pos.attackers_to(Us, esq, occ_king_gone) & ~bb::square_bb(from)).none()) {
                        return false;
                    }
                }
                return true;
            };

            if (can_prom && check_placed(true)) {
                return Move::make_move(from, to, moved, pos.piece_on(to), true);
            }
            if (!must_promote(Us, pt, to) && check_placed(false)) {
                return Move::make_move(from, to, moved, pos.piece_on(to), false);
            }
        }
    }

    return Move::none();
}

} // namespace

Move find_mate_in_1(const Position& pos) {
    if (pos.side_to_move() == BLACK) {
        return find_mate_in_1_for_color<BLACK>(pos);
    }
    return find_mate_in_1_for_color<WHITE>(pos);
}

bool is_legal_move(const Position& pos, Move m) {
    if (m.is_none()) return false;
    const Square to = m.to();
    if (to >= SQ_NB) return false;

    const Color us = pos.side_to_move();
    const Color them = ~us;
    const Piece moved = m.moved_piece();
    if (moved == NO_PIECE || color_of(moved) != us) return false;

    const Square our_ksq = pos.king_square(us);
    const bool in_check = pos.in_check();
    const Bitboard checkers = pos.checkers();

    if (m.is_drop()) {
        if (m.is_promote() || m.captured_piece() != NO_PIECE) return false;
        const PieceType pt = m.drop_piece_type();
        if (pt < PAWN || pt > GOLD || type_of(moved) != pt) return false;
        if (!pos.hand(us).has(pt)) return false;
        if (pos.piece_on(to) != NO_PIECE) return false;
        if (must_promote(us, pt, to)) return false;

        if (in_check) {
            if (checkers.more_than_one()) return false;
            if (our_ksq == SQ_NONE) return false;
            if (!bb::between_bb(our_ksq, checkers.lsb()).test(to)) return false;
        }
        if (pt == PAWN) {
            if ((pos.pieces(us, PAWN) & bb::file_bb(file_of(to))).any()) return false;
            const Square them_ksq = pos.king_square(them);
            if (them_ksq != SQ_NONE && bb::pawn_attacks(them, them_ksq).test(to)) {
                if (pos.is_pawn_drop_mate(to)) return false;
            }
        }
        return true;
    }

    const Square from = m.from();
    if (from >= SQ_NB || from == to) return false;
    if (pos.piece_on(from) != moved) return false;

    const Piece cap = m.captured_piece();
    if (pos.piece_on(to) != cap) return false;
    if (cap != NO_PIECE && color_of(cap) != them) return false;

    const PieceType pt = type_of(moved);
    if (m.is_promote()) {
        if (!can_promote(pt)) return false;
        if (!is_promotion_zone(us, from) && !is_promotion_zone(us, to)) return false;
    } else {
        if (must_promote(us, pt, to)) return false;
    }

    const Bitboard occ = pos.occupied();
    if (!bb::piece_attacks(us, pt, from, occ).test(to)) return false;

    if (pt == KING) {
        const Bitboard occ_no_king = occ ^ bb::square_bb(from);
        return pos.attackers_to(them, to, occ_no_king).none();
    }

    const Bitboard pinned = pos.pinned(us);
    if (in_check) {
        if (checkers.more_than_one()) return false;
        if (pinned.test(from)) return false;
        if (our_ksq == SQ_NONE) return false;
        const Square csq = checkers.lsb();
        if (to != csq && !bb::between_bb(our_ksq, csq).test(to)) return false;
    } else {
        if (pinned.test(from) && our_ksq != SQ_NONE && !bb::line_bb(our_ksq, from).test(to)) {
            return false;
        }
    }

    return true;
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1;

    MoveList list;
    generate_legal(pos, list);

    if (depth == 1) {
        return static_cast<uint64_t>(list.size());
    }

    uint64_t nodes = 0;
    StateInfo st;
    for (Move m : list) {
        pos.do_move(m, st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

std::vector<std::pair<Move, uint64_t>> perft_divide(Position& pos, int depth) {
    std::vector<std::pair<Move, uint64_t>> results;
    if (depth <= 0) return results;

    MoveList list;
    generate_legal(pos, list);
    results.reserve(list.size());

    StateInfo st;
    for (Move m : list) {
        uint64_t n = 1;
        if (depth > 1) {
            pos.do_move(m, st);
            n = perft(pos, depth - 1);
            pos.undo_move(m);
        }
        results.emplace_back(m, n);
    }
    return results;
}

} // namespace shogi
