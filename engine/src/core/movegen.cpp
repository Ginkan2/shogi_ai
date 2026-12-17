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

bool is_legal_move(const Position& pos, Move m) {
    if (m.is_none()) return false;
    MoveList list;
    generate_legal(pos, list);
    return list.contains(m);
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
