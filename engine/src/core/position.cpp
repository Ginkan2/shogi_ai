#include "shogi/core/position.hpp"
#include "shogi/core/zobrist.hpp"

#include <cassert>
#include <cctype>
#include <sstream>
#include <vector>

namespace shogi {

namespace {

Piece char_to_piece(char ch, bool promoted) {
    Color c = std::isupper(static_cast<unsigned char>(ch)) ? BLACK : WHITE;
    char u = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    PieceType pt = NO_PIECE_TYPE;
    switch (u) {
        case 'P': pt = PAWN; break;
        case 'L': pt = LANCE; break;
        case 'N': pt = KNIGHT; break;
        case 'S': pt = SILVER; break;
        case 'B': pt = BISHOP; break;
        case 'R': pt = ROOK; break;
        case 'G': pt = GOLD; break;
        case 'K': pt = KING; break;
        default: return NO_PIECE;
    }
    if (promoted) {
        if (!can_promote(pt)) return NO_PIECE;
        pt = promote_piece_type(pt);
    }
    return make_piece(c, pt);
}

std::string piece_to_sfen(Piece pc) {
    if (pc == NO_PIECE) return "";
    static constexpr char LETTERS[PIECE_TYPE_NB] = {
        '?', 'P', 'L', 'N', 'S', 'B', 'R', 'G', 'K',
        'P', 'L', 'N', 'S', 'B', 'R'
    };
    const PieceType pt = type_of(pc);
    char ch = LETTERS[pt];
    if (color_of(pc) == WHITE) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (is_promoted(pt)) {
        return std::string("+") + ch;
    }
    return std::string(1, ch);
}

} // namespace

Position::Position() {
    bb::init();
    zobrist::init();
    clear();
}

void Position::clear() {
    for (int sq = 0; sq < SQ_NB; ++sq) {
        board_[sq] = NO_PIECE;
    }
    for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
        by_type_bb_[pt] = Bitboard::empty();
    }
    by_color_bb_[BLACK] = Bitboard::empty();
    by_color_bb_[WHITE] = Bitboard::empty();
    hand_[BLACK] = Hand();
    hand_[WHITE] = Hand();
    king_sq_[BLACK] = SQ_NONE;
    king_sq_[WHITE] = SQ_NONE;
    side_to_move_ = BLACK;
    game_ply_ = 1;
    st_ = nullptr;
}

void Position::put_piece(Piece pc, Square sq) {
    assert(board_[sq] == NO_PIECE);
    board_[sq] = pc;
    const Color c = color_of(pc);
    const PieceType pt = type_of(pc);
    by_color_bb_[c].set(sq);
    by_type_bb_[pt].set(sq);
    if (pt == KING) {
        king_sq_[c] = sq;
    }
}

void Position::remove_piece(Square sq) {
    const Piece pc = board_[sq];
    assert(pc != NO_PIECE);
    const Color c = color_of(pc);
    const PieceType pt = type_of(pc);
    board_[sq] = NO_PIECE;
    by_color_bb_[c].reset(sq);
    by_type_bb_[pt].reset(sq);
    if (pt == KING) {
        king_sq_[c] = SQ_NONE;
    }
}

bool Position::set_sfen(std::string_view sfen, StateInfo& root_state) {
    clear();
    root_state = StateInfo{};

    std::istringstream iss{std::string(sfen)};
    std::string board_str, turn_str, hand_str;
    int ply = 1;

    if (!(iss >> board_str >> turn_str >> hand_str)) {
        return false;
    }
    if (iss >> ply) {
        game_ply_ = ply;
    } else {
        game_ply_ = 1;
    }

    // 1. Parse board (SFEN ranks go RANK_1..RANK_9, files go FILE_9..FILE_1)
    int f = FILE_9;
    int r = RANK_1;
    bool promoted = false;

    for (char ch : board_str) {
        if (ch == '/') {
            if (f != -1 || promoted) return false;
            ++r;
            if (r >= RANK_NB) return false;
            f = FILE_9;
        } else if (ch == '+') {
            if (promoted) return false;
            promoted = true;
        } else if (ch >= '1' && ch <= '9') {
            if (promoted) return false;
            f -= (ch - '0');
            if (f < -1) return false;
        } else {
            if (f < 0) return false;
            Piece pc = char_to_piece(ch, promoted);
            if (pc == NO_PIECE) return false;
            Square sq = make_square(static_cast<File>(f), static_cast<Rank>(r));
            put_piece(pc, sq);
            root_state.board_key ^= zobrist::BOARD_KEY[pc][sq];
            promoted = false;
            --f;
        }
    }
    if (r != RANK_9 || f != -1 || promoted) {
        return false;
    }

    // 2. Parse side to move
    if (turn_str == "b") {
        side_to_move_ = BLACK;
    } else if (turn_str == "w") {
        side_to_move_ = WHITE;
        root_state.board_key ^= zobrist::SIDE_KEY;
    } else {
        return false;
    }

    // 3. Parse hands
    if (hand_str != "-") {
        uint32_t count = 0;
        for (char ch : hand_str) {
            if (std::isdigit(static_cast<unsigned char>(ch))) {
                count = count * 10 + static_cast<uint32_t>(ch - '0');
            } else {
                Piece pc = char_to_piece(ch, false);
                if (pc == NO_PIECE) return false;
                PieceType pt = type_of(pc);
                if (pt < PAWN || pt > GOLD) return false;
                Color c = color_of(pc);
                uint32_t n = (count == 0) ? 1 : count;
                uint32_t prev_n = hand_[c].count(pt);
                if (prev_n + n > 18) return false;
                root_state.hand_key ^= zobrist::HAND_KEY[c][pt][prev_n];
                hand_[c].add(pt, n);
                root_state.hand_key ^= zobrist::HAND_KEY[c][pt][prev_n + n];
                count = 0;
            }
        }
        if (count != 0) return false;
    }

    st_ = &root_state;
    update_check_info(*st_);
    return true;
}

std::string Position::to_sfen() const {
    std::ostringstream oss;

    // 1. Board
    for (int r = RANK_1; r < RANK_NB; ++r) {
        int empty_cnt = 0;
        for (int f = FILE_9; f >= FILE_1; --f) {
            Piece pc = board_[make_square(static_cast<File>(f), static_cast<Rank>(r))];
            if (pc == NO_PIECE) {
                ++empty_cnt;
            } else {
                if (empty_cnt > 0) {
                    oss << empty_cnt;
                    empty_cnt = 0;
                }
                oss << piece_to_sfen(pc);
            }
        }
        if (empty_cnt > 0) {
            oss << empty_cnt;
        }
        if (r != RANK_9) {
            oss << '/';
        }
    }

    // 2. Side to move
    oss << ' ' << (side_to_move_ == BLACK ? 'b' : 'w') << ' ';

    // 3. Hands (standard USI order: R, B, G, S, N, L, P; Black then White)
    static constexpr PieceType HAND_ORDER[7] = {ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN};
    if (hand_[BLACK].empty() && hand_[WHITE].empty()) {
        oss << '-';
    } else {
        for (int c = 0; c < COLOR_NB; ++c) {
            for (PieceType pt : HAND_ORDER) {
                uint32_t n = hand_[c].count(pt);
                if (n > 0) {
                    if (n > 1) oss << n;
                    oss << piece_to_sfen(make_piece(static_cast<Color>(c), pt));
                }
            }
        }
    }

    // 4. Move number
    oss << ' ' << game_ply_;
    return oss.str();
}

std::string Position::pretty() const {
    std::ostringstream oss;
    oss << "  9  8  7  6  5  4  3  2  1\n";
    oss << "+---------------------------+\n";
    for (int r = RANK_1; r < RANK_NB; ++r) {
        oss << '|';
        for (int f = FILE_9; f >= FILE_1; --f) {
            Piece pc = board_[make_square(static_cast<File>(f), static_cast<Rank>(r))];
            if (pc == NO_PIECE) {
                oss << " . ";
            } else {
                std::string s = piece_to_sfen(pc);
                if (s.size() == 1) oss << ' ' << s << ' ';
                else oss << s << ' ';
            }
        }
        oss << "| " << static_cast<char>('a' + r) << '\n';
    }
    oss << "+---------------------------+\n";
    oss << "SFEN: " << to_sfen() << '\n';
    return oss.str();
}

Bitboard Position::attackers_to(Color c, Square sq, const Bitboard& occ) const {
    const Color them = ~c;
    const Bitboard c_pieces = by_color_bb_[c];

    Bitboard res = (bb::pawn_attacks(them, sq) & by_type_bb_[PAWN])
                 | (bb::knight_attacks(them, sq) & by_type_bb_[KNIGHT])
                 | (bb::silver_attacks(them, sq) & (by_type_bb_[SILVER] | by_type_bb_[KING]
                                                    | by_type_bb_[HORSE] | by_type_bb_[DRAGON]))
                 | (bb::gold_attacks(them, sq) & (by_type_bb_[GOLD] | by_type_bb_[PRO_PAWN]
                                                  | by_type_bb_[PRO_LANCE] | by_type_bb_[PRO_KNIGHT]
                                                  | by_type_bb_[PRO_SILVER] | by_type_bb_[KING]
                                                  | by_type_bb_[HORSE] | by_type_bb_[DRAGON]))
                 | (bb::lance_attacks(them, sq, occ) & by_type_bb_[LANCE])
                 | (bb::rook_attacks(sq, occ) & (by_type_bb_[ROOK] | by_type_bb_[DRAGON]))
                 | (bb::bishop_attacks(sq, occ) & (by_type_bb_[BISHOP] | by_type_bb_[HORSE]));

    return res & c_pieces;
}

Bitboard Position::compute_blockers(Color king_color) const {
    const Square ksq = king_sq_[king_color];
    if (ksq == SQ_NONE) return Bitboard::empty();

    const Color opp = ~king_color;
    const Bitboard occ = occupied();

    // All opponent sliding pieces aligned with ksq
    Bitboard snipers = (bb::rook_attacks(ksq, Bitboard::empty()) & pieces(opp, ROOK, DRAGON))
                     | (bb::bishop_attacks(ksq, Bitboard::empty()) & pieces(opp, BISHOP, HORSE))
                     | (bb::lance_attacks(king_color, ksq, Bitboard::empty()) & pieces(opp, LANCE));

    Bitboard blockers = Bitboard::empty();
    while (snipers.any()) {
        Square s = snipers.pop_lsb();
        Bitboard between = bb::between_bb(ksq, s) & occ;
        if (between.any() && !between.more_than_one()) {
            blockers |= between;
        }
    }
    return blockers;
}

void Position::update_check_info(StateInfo& st) const {
    const Color us = side_to_move_;
    const Color them = ~us;
    if (king_sq_[us] != SQ_NONE) {
        st.checkers = attackers_to(them, king_sq_[us]);
    } else {
        st.checkers = Bitboard::empty();
    }
    st.blockers[BLACK] = compute_blockers(BLACK);
    st.blockers[WHITE] = compute_blockers(WHITE);
}

void Position::do_move(Move m, StateInfo& new_st) {
    assert(st_ != nullptr);
    assert(!m.is_none());

    const Color us = side_to_move_;
    const Color them = ~us;

    new_st.board_key = st_->board_key ^ zobrist::SIDE_KEY;
    new_st.hand_key = st_->hand_key;
    new_st.continuous_check[BLACK] = st_->continuous_check[BLACK];
    new_st.continuous_check[WHITE] = st_->continuous_check[WHITE];
    new_st.plies_from_null = st_->plies_from_null + 1;
    new_st.last_move = m;
    new_st.prev = st_;

    const Square to = m.to();

    if (m.is_drop()) {
        const PieceType pt = m.drop_piece_type();
        const Piece pc = make_piece(us, pt);

        const uint32_t prev_cnt = hand_[us].count(pt);
        assert(prev_cnt > 0);
        new_st.hand_key ^= zobrist::HAND_KEY[us][pt][prev_cnt];
        hand_[us].remove(pt);
        new_st.hand_key ^= zobrist::HAND_KEY[us][pt][prev_cnt - 1];

        put_piece(pc, to);
        new_st.board_key ^= zobrist::BOARD_KEY[pc][to];
    } else {
        const Square from = m.from();
        const Piece moved = m.moved_piece();
        const Piece captured = m.captured_piece();
        assert(board_[from] == moved);
        assert(board_[to] == captured);

        // Remove moved piece from source square
        remove_piece(from);
        new_st.board_key ^= zobrist::BOARD_KEY[moved][from];

        // Handle capture
        if (captured != NO_PIECE) {
            remove_piece(to);
            new_st.board_key ^= zobrist::BOARD_KEY[captured][to];

            const PieceType cap_raw = unpromote_piece_type(type_of(captured));
            assert(cap_raw >= PAWN && cap_raw <= GOLD);
            const uint32_t prev_cnt = hand_[us].count(cap_raw);
            new_st.hand_key ^= zobrist::HAND_KEY[us][cap_raw][prev_cnt];
            hand_[us].add(cap_raw);
            new_st.hand_key ^= zobrist::HAND_KEY[us][cap_raw][prev_cnt + 1];
        }

        // Place moved (possibly promoted) piece on destination square
        const Piece placed = m.is_promote() ? promote_piece(moved) : moved;
        put_piece(placed, to);
        new_st.board_key ^= zobrist::BOARD_KEY[placed][to];
    }

    side_to_move_ = them;
    ++game_ply_;
    st_ = &new_st;

    update_check_info(*st_);

    if (st_->checkers.any()) {
        st_->continuous_check[us] += 1;
    } else {
        st_->continuous_check[us] = 0;
    }
}

void Position::undo_move(Move m) {
    assert(st_ != nullptr && st_->prev != nullptr);

    const Color them = side_to_move_;
    const Color us = ~them;
    const Square to = m.to();

    if (m.is_drop()) {
        const PieceType pt = m.drop_piece_type();
        remove_piece(to);
        hand_[us].add(pt);
    } else {
        const Square from = m.from();
        const Piece moved = m.moved_piece();
        const Piece captured = m.captured_piece();

        remove_piece(to);
        put_piece(moved, from);

        if (captured != NO_PIECE) {
            const PieceType cap_raw = unpromote_piece_type(type_of(captured));
            hand_[us].remove(cap_raw);
            put_piece(captured, to);
        }
    }

    side_to_move_ = us;
    --game_ply_;
    st_ = st_->prev;
}

void Position::do_null_move(StateInfo& new_st) {
    assert(st_ != nullptr);
    assert(!in_check());

    new_st.board_key = st_->board_key ^ zobrist::SIDE_KEY;
    new_st.hand_key = st_->hand_key;
    new_st.checkers = Bitboard::empty();
    new_st.blockers[BLACK] = st_->blockers[BLACK];
    new_st.blockers[WHITE] = st_->blockers[WHITE];
    new_st.continuous_check[BLACK] = 0;
    new_st.continuous_check[WHITE] = 0;
    new_st.plies_from_null = 0;
    new_st.last_move = Move::none();
    new_st.prev = st_;

    side_to_move_ = ~side_to_move_;
    ++game_ply_;
    st_ = &new_st;
}

void Position::undo_null_move() {
    assert(st_ != nullptr && st_->prev != nullptr);
    side_to_move_ = ~side_to_move_;
    --game_ply_;
    st_ = st_->prev;
}

bool Position::is_pawn_drop_mate(Square to) const {
    const Color us = side_to_move_;
    const Color them = ~us;
    const Square ksq = king_sq_[them];

    // If opponent has no king or the dropped pawn does not directly check opponent's king, not mate
    if (ksq == SQ_NONE || !bb::pawn_attacks(us, to).test(ksq)) {
        return false;
    }

    // 1. Can any non-King piece of `them` legally capture the dropped pawn at `to`?
    const Bitboard occ = occupied();
    Bitboard capturers = attackers_to(them, to, occ) & ~bb::square_bb(ksq);
    const Bitboard them_pinned = pinned(them);
    while (capturers.any()) {
        const Square from = capturers.pop_lsb();
        if (!them_pinned.test(from) || bb::aligned(ksq, from, to)) {
            return false; // Legal capture exists -> not mate
        }
    }

    // 2. Can `them`'s King escape to any adjacent square (including capturing the dropped pawn at `to`)?
    // Remove `them`'s king from occupancy (sliding rays go through old king square)
    // and add the dropped pawn at `to` (can block `us`'s sliders onto escape squares).
    const Bitboard occ_after = (occ ^ bb::square_bb(ksq)) | bb::square_bb(to);
    Bitboard escapes = bb::king_attacks(ksq) & ~pieces(them);
    while (escapes.any()) {
        const Square escape_sq = escapes.pop_lsb();
        if (attackers_to(us, escape_sq, occ_after).none()) {
            return false; // Safe escape square exists -> not mate
        }
    }

    // No capture and no king escape -> illegal uchifuzume!
    return true;
}

RepetitionState Position::is_repetition(int max_ply) const {
    const int limit = std::min(max_ply, st_->plies_from_null);
    const StateInfo* p = st_;
    int dist = 0;
    int count = 1;

    while (dist + 2 <= limit && p->prev != nullptr && p->prev->prev != nullptr) {
        p = p->prev->prev;
        dist += 2;

        if (p->board_key == st_->board_key && p->hand_key == st_->hand_key) {
            ++count;
            if (count == 4) {
                const Color us = side_to_move_;
                const Color them = ~us;
                const bool us_perpetual = (2 * st_->continuous_check[us] >= dist);
                const bool them_perpetual = (2 * st_->continuous_check[them] >= dist);

                if (us_perpetual && !them_perpetual) return RepetitionState::LOSE;
                if (them_perpetual && !us_perpetual) return RepetitionState::WIN;
                return RepetitionState::DRAW;
            }
        }
    }
    return RepetitionState::NONE;
}

bool Position::see_ge(Move m, Score threshold) const {
    // Capture value in Shogi = opponent's board piece value + our gained hand piece value
    static constexpr Score SEE_CAPTURE_VAL[PIECE_TYPE_NB] = {
        0,      // NO_PIECE_TYPE
        205,    // PAWN       (100 + 105)
        715,    // LANCE      (350 + 365)
        820,    // KNIGHT     (400 + 420)
        1125,   // SILVER     (550 + 575)
        1740,   // BISHOP     (850 + 890)
        2050,   // ROOK       (1000 + 1050)
        1230,   // GOLD       (600 + 630)
        20000,  // KING
        705,    // PRO_PAWN   (600 + 105)
        965,    // PRO_LANCE  (600 + 365)
        1020,   // PRO_KNIGHT (600 + 420)
        1175,   // PRO_SILVER (600 + 575)
        2040,   // HORSE      (1150 + 890)
        2350    // DRAGON     (1300 + 1050)
    };

    static constexpr Score SEE_PROMO_GAIN[PIECE_TYPE_NB] = {
        0, 500, 250, 200, 50, 300, 300, 0, 0, 0, 0, 0, 0, 0, 0
    };

    // Order in which attackers are picked (least valuable first)
    static constexpr PieceType LVA_ORDER[14] = {
        PAWN, PRO_PAWN, LANCE, KNIGHT, PRO_LANCE, PRO_KNIGHT,
        SILVER, PRO_SILVER, GOLD, BISHOP, HORSE, ROOK, DRAGON, KING
    };

    const Color us = side_to_move_;
    const Square to = m.to();

    PieceType next_victim = m.is_drop()
                                ? m.drop_piece_type()
                                : (m.is_promote() ? promote_piece_type(type_of(m.moved_piece()))
                                                  : type_of(m.moved_piece()));

    Score swap = (m.is_capture() ? SEE_CAPTURE_VAL[type_of(m.captured_piece())] : 0)
               + (m.is_promote() ? SEE_PROMO_GAIN[type_of(m.moved_piece())] : 0)
               - threshold;
    if (swap < 0) return false;

    swap = SEE_CAPTURE_VAL[next_victim] - swap - 1;
    if (swap < 0) return true;

    Bitboard occ = occupied();
    if (!m.is_drop()) {
        occ.reset(m.from());
    }
    occ.set(to);

    Bitboard attackers = attackers_to(BLACK, to, occ) | attackers_to(WHITE, to, occ);
    Color stm = ~us;
    int res = 1; // 1 = `us` currently meets threshold

    const Bitboard orth_sliders = by_type_bb_[ROOK] | by_type_bb_[DRAGON];
    const Bitboard diag_sliders = by_type_bb_[BISHOP] | by_type_bb_[HORSE];
    const Bitboard b_lances = pieces(BLACK, LANCE);
    const Bitboard w_lances = pieces(WHITE, LANCE);

    while (true) {
        attackers &= occ;
        const Bitboard stm_att = attackers & by_color_bb_[stm];
        if (stm_att.none()) break;

        // Pick least valuable attacker of `stm`
        PieceType pt = KING;
        Square from = SQ_NONE;
        for (PieceType candidate : LVA_ORDER) {
            Bitboard bb = stm_att & by_type_bb_[candidate];
            if (bb.any()) {
                pt = candidate;
                from = bb.lsb();
                break;
            }
        }

        occ.reset(from);
        res ^= 1;

        swap = SEE_CAPTURE_VAL[pt] - swap - 1;
        if (swap < 0) {
            // If `stm` captured with King while opponent still has an attacker, `stm` cannot legally do so
            if (pt == KING && (attackers & occ & by_color_bb_[~stm]).any()) {
                res ^= 1;
            }
            break;
        }

        // Reveal x-ray sliding attackers behind `from`
        if (pt == PAWN || pt == LANCE || pt == GOLD || pt == PRO_PAWN || pt == PRO_LANCE
            || pt == PRO_KNIGHT || pt == PRO_SILVER || pt == ROOK || pt == DRAGON || pt == KING) {
            attackers |= (bb::rook_attacks(to, occ) & orth_sliders)
                       | (bb::lance_attacks(WHITE, to, occ) & b_lances)
                       | (bb::lance_attacks(BLACK, to, occ) & w_lances);
        }
        if (pt == SILVER || pt == BISHOP || pt == HORSE || pt == GOLD || pt == PRO_PAWN
            || pt == PRO_LANCE || pt == PRO_KNIGHT || pt == PRO_SILVER || pt == KING) {
            attackers |= (bb::bishop_attacks(to, occ) & diag_sliders);
        }

        stm = ~stm;
    }

    return res != 0;
}

Move Position::parse_usi_move(std::string_view s) const {
    if (s.size() < 4 || s.size() > 5) return Move::none();

    auto parse_sq = [](char fc, char rc) -> Square {
        if (fc < '1' || fc > '9' || rc < 'a' || rc > 'i') return SQ_NONE;
        return make_square(static_cast<File>(fc - '1'), static_cast<Rank>(rc - 'a'));
    };

    const Square to = parse_sq(s[2], s[3]);
    if (to == SQ_NONE) return Move::none();

    if (s[1] == '*') {
        if (s.size() != 4) return Move::none();
        PieceType pt = NO_PIECE_TYPE;
        switch (s[0]) {
            case 'P': pt = PAWN; break;
            case 'L': pt = LANCE; break;
            case 'N': pt = KNIGHT; break;
            case 'S': pt = SILVER; break;
            case 'B': pt = BISHOP; break;
            case 'R': pt = ROOK; break;
            case 'G': pt = GOLD; break;
            default: return Move::none();
        }
        return Move::make_drop(pt, to, side_to_move_);
    }

    const Square from = parse_sq(s[0], s[1]);
    if (from == SQ_NONE) return Move::none();

    bool promote = false;
    if (s.size() == 5) {
        if (s[4] != '+') return Move::none();
        promote = true;
    }

    const Piece moved = board_[from];
    if (moved == NO_PIECE || color_of(moved) != side_to_move_) return Move::none();

    return Move::make_move(from, to, moved, board_[to], promote);
}

bool Position::is_consistent() const {
    if (st_ == nullptr) return false;

    Bitboard check_color[COLOR_NB];
    Bitboard check_type[PIECE_TYPE_NB];
    Square check_king[COLOR_NB] = {SQ_NONE, SQ_NONE};
    Key expected_board_key = (side_to_move_ == WHITE) ? zobrist::SIDE_KEY : 0ULL;

    for (int s = 0; s < SQ_NB; ++s) {
        const Square sq = static_cast<Square>(s);
        const Piece pc = board_[s];
        if (pc != NO_PIECE) {
            const Color c = color_of(pc);
            const PieceType pt = type_of(pc);
            check_color[c].set(sq);
            check_type[pt].set(sq);
            if (pt == KING) {
                if (check_king[c] != SQ_NONE) return false;
                check_king[c] = sq;
            }
            expected_board_key ^= zobrist::BOARD_KEY[pc][sq];
        }
    }

    if (check_color[BLACK] != by_color_bb_[BLACK] || check_color[WHITE] != by_color_bb_[WHITE]) {
        return false;
    }
    if ((by_color_bb_[BLACK] & by_color_bb_[WHITE]).any()) {
        return false;
    }
    for (int pt = 1; pt < PIECE_TYPE_NB; ++pt) {
        if (check_type[pt] != by_type_bb_[pt]) return false;
    }
    if (check_king[BLACK] != king_sq_[BLACK] || check_king[WHITE] != king_sq_[WHITE]) {
        return false;
    }

    Key expected_hand_key = 0ULL;
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = PAWN; pt <= GOLD; ++pt) {
            const uint32_t cnt = hand_[c].count(static_cast<PieceType>(pt));
            if (cnt > 18) return false;
            expected_hand_key ^= zobrist::HAND_KEY[c][pt][cnt];
        }
    }

    if (st_->board_key != expected_board_key) return false;
    if (st_->hand_key != expected_hand_key) return false;
    if (st_->blockers[BLACK] != compute_blockers(BLACK)) return false;
    if (st_->blockers[WHITE] != compute_blockers(WHITE)) return false;

    Bitboard expected_checkers = (king_sq_[side_to_move_] != SQ_NONE)
                                     ? attackers_to(~side_to_move_, king_sq_[side_to_move_])
                                     : Bitboard::empty();
    if (st_->checkers != expected_checkers) return false;

    return true;
}

Position Position::clone_with_history(std::deque<StateInfo>& out_history) const {
    Position copy = *this;
    out_history.clear();
    if (st_ == nullptr) {
        copy.st_ = nullptr;
        return copy;
    }

    std::vector<const StateInfo*> chain;
    for (const StateInfo* p = st_; p != nullptr; p = p->prev) {
        chain.push_back(p);
    }

    StateInfo* prev_ptr = nullptr;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        out_history.push_back(**it);
        out_history.back().prev = prev_ptr;
        prev_ptr = &out_history.back();
    }
    copy.st_ = prev_ptr;
    return copy;
}

} // namespace shogi
