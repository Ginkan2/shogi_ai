#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace shogi {

using Key = uint64_t;
using Score = int32_t;

enum Color : uint8_t {
    BLACK = 0, // 先手 (Sente)
    WHITE = 1, // 後手 (Gote)
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(static_cast<uint8_t>(c) ^ 1U);
}

// File: 1筋=0 .. 9筋=8
enum File : uint8_t {
    FILE_1 = 0, FILE_2, FILE_3, FILE_4, FILE_5, FILE_6, FILE_7, FILE_8, FILE_9,
    FILE_NB = 9
};

// Rank: 一段=0 .. 九段=8 (Black promotes on RANK_1..RANK_3, White on RANK_7..RANK_9)
enum Rank : uint8_t {
    RANK_1 = 0, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_9,
    RANK_NB = 9
};

// Square: file * 9 + rank (0..80)
enum Square : uint8_t {
    SQ_11 = 0, SQ_12, SQ_13, SQ_14, SQ_15, SQ_16, SQ_17, SQ_18, SQ_19,
    SQ_21, SQ_22, SQ_23, SQ_24, SQ_25, SQ_26, SQ_27, SQ_28, SQ_29,
    SQ_31, SQ_32, SQ_33, SQ_34, SQ_35, SQ_36, SQ_37, SQ_38, SQ_39,
    SQ_41, SQ_42, SQ_43, SQ_44, SQ_45, SQ_46, SQ_47, SQ_48, SQ_49,
    SQ_51, SQ_52, SQ_53, SQ_54, SQ_55, SQ_56, SQ_57, SQ_58, SQ_59,
    SQ_61, SQ_62, SQ_63, SQ_64, SQ_65, SQ_66, SQ_67, SQ_68, SQ_69,
    SQ_71, SQ_72, SQ_73, SQ_74, SQ_75, SQ_76, SQ_77, SQ_78, SQ_79,
    SQ_81, SQ_82, SQ_83, SQ_84, SQ_85, SQ_86, SQ_87, SQ_88, SQ_89,
    SQ_91, SQ_92, SQ_93, SQ_94, SQ_95, SQ_96, SQ_97, SQ_98, SQ_99,
    SQ_NB = 81,
    SQ_NONE = 81
};

constexpr Square make_square(File f, Rank r) {
    return static_cast<Square>(static_cast<uint8_t>(f) * 9U + static_cast<uint8_t>(r));
}

constexpr File file_of(Square sq) {
    return static_cast<File>(static_cast<uint8_t>(sq) / 9U);
}

constexpr Rank rank_of(Square sq) {
    return static_cast<Rank>(static_cast<uint8_t>(sq) % 9U);
}

constexpr bool is_ok(Square sq) {
    return static_cast<uint8_t>(sq) < SQ_NB;
}

constexpr bool is_promotion_rank(Color c, Rank r) {
    return c == BLACK ? (r <= RANK_3) : (r >= RANK_7);
}

constexpr bool is_promotion_zone(Color c, Square sq) {
    return is_promotion_rank(c, rank_of(sq));
}

constexpr Rank relative_rank(Color c, Rank r) {
    return c == BLACK ? r : static_cast<Rank>(RANK_9 - r);
}

constexpr Rank relative_rank(Color c, Square sq) {
    return relative_rank(c, rank_of(sq));
}

// PieceType: 0=NONE, 1..7=hand/raw pieces (PAWN..ROOK), 8=KING, 9..14=promoted
// Note: Bit 3 (8) cannot simply be promotion bit because KING=8.
// Instead, layout:
//   0: NO_PIECE_TYPE
//   1: PAWN (歩)
//   2: LANCE (香)
//   3: KNIGHT (桂)
//   4: SILVER (銀)
//   5: BISHOP (角)
//   6: ROOK (飛)
//   7: GOLD (金)
//   8: KING (玉)
//   9: PRO_PAWN (と)     = PAWN + 8
//  10: PRO_LANCE (成香)  = LANCE + 8
//  11: PRO_KNIGHT (成桂) = KNIGHT + 8
//  12: PRO_SILVER (成銀) = SILVER + 8
//  13: HORSE (馬)        = BISHOP + 8
//  14: DRAGON (龍)       = ROOK + 8
enum PieceType : uint8_t {
    NO_PIECE_TYPE = 0,
    PAWN = 1,
    LANCE = 2,
    KNIGHT = 3,
    SILVER = 4,
    BISHOP = 5,
    ROOK = 6,
    GOLD = 7,
    KING = 8,
    PRO_PAWN = 9,
    PRO_LANCE = 10,
    PRO_KNIGHT = 11,
    PRO_SILVER = 12,
    HORSE = 13,
    DRAGON = 14,
    PIECE_TYPE_NB = 15,
    PIECE_HAND_NB = 8, // 1..7 are hand piece types (PAWN..GOLD)
    PROMOTE_OFFSET = 8
};

constexpr bool can_promote(PieceType pt) {
    return pt >= PAWN && pt <= ROOK;
}

constexpr bool is_promoted(PieceType pt) {
    return pt >= PRO_PAWN && pt <= DRAGON;
}

constexpr PieceType promote_piece_type(PieceType pt) {
    return static_cast<PieceType>(static_cast<uint8_t>(pt) + PROMOTE_OFFSET);
}

constexpr PieceType unpromote_piece_type(PieceType pt) {
    return is_promoted(pt)
               ? static_cast<PieceType>(static_cast<uint8_t>(pt) - PROMOTE_OFFSET)
               : pt;
}

// Piece: Color in bit 4 (16), PieceType in bits 0..3 (0..14)
// 0 = NO_PIECE
// 1..14 = BLACK pieces
// 17..30 = WHITE pieces
enum Piece : uint8_t {
    NO_PIECE = 0,
    B_PAWN = 1, B_LANCE, B_KNIGHT, B_SILVER, B_BISHOP, B_ROOK, B_GOLD, B_KING,
    B_PRO_PAWN, B_PRO_LANCE, B_PRO_KNIGHT, B_PRO_SILVER, B_HORSE, B_DRAGON,

    W_PAWN = 17, W_LANCE, W_KNIGHT, W_SILVER, W_BISHOP, W_ROOK, W_GOLD, W_KING,
    W_PRO_PAWN, W_PRO_LANCE, W_PRO_KNIGHT, W_PRO_SILVER, W_HORSE, W_DRAGON,

    PIECE_NB = 32
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>((static_cast<uint8_t>(c) << 4) | static_cast<uint8_t>(pt));
}

constexpr PieceType type_of(Piece pc) {
    return static_cast<PieceType>(static_cast<uint8_t>(pc) & 0x0FU);
}

constexpr Color color_of(Piece pc) {
    return static_cast<Color>(static_cast<uint8_t>(pc) >> 4);
}

constexpr Piece promote_piece(Piece pc) {
    return static_cast<Piece>(static_cast<uint8_t>(pc) + PROMOTE_OFFSET);
}

// Hand: compact 32-bit storage for captured pieces (PAWN..GOLD = 1..7)
// Max counts: PAWN=18 (5 bits), LANCE=4 (3 bits), KNIGHT=4 (3 bits),
//             SILVER=4 (3 bits), BISHOP=2 (2 bits), ROOK=2 (2 bits), GOLD=4 (3 bits)
// Using clean 5-bit/4-bit fields with 1 borrow guard bit (total 32 bits):
//   PAWN   : bits  0..4  (max 18)
//   LANCE  : bits  6..8  (max 4)
//   KNIGHT : bits 10..12 (max 4)
//   SILVER : bits 14..16 (max 4)
//   BISHOP : bits 18..19 (max 2)
//   ROOK   : bits 21..22 (max 2)
//   GOLD   : bits 24..26 (max 4)
class Hand {
public:
    constexpr Hand() : value_(0) {}
    constexpr explicit Hand(uint32_t v) : value_(v) {}

    constexpr uint32_t raw() const { return value_; }
    constexpr bool empty() const { return value_ == 0; }

    constexpr uint32_t count(PieceType pt) const {
        return (value_ >> SHIFT[pt]) & MASK[pt];
    }

    constexpr bool has(PieceType pt) const {
        return (value_ & (MASK[pt] << SHIFT[pt])) != 0;
    }

    constexpr void add(PieceType pt, uint32_t n = 1) {
        value_ += n << SHIFT[pt];
    }

    constexpr void remove(PieceType pt, uint32_t n = 1) {
        value_ -= n << SHIFT[pt];
    }

    constexpr bool operator==(const Hand& rhs) const { return value_ == rhs.value_; }
    constexpr bool operator!=(const Hand& rhs) const { return value_ != rhs.value_; }

private:
    static constexpr uint32_t SHIFT[PIECE_HAND_NB] = {0, 0, 6, 10, 14, 18, 21, 24};
    static constexpr uint32_t MASK[PIECE_HAND_NB]  = {0, 0x1F, 0x7, 0x7, 0x7, 0x3, 0x3, 0x7};
    uint32_t value_;
};

// Move: compact 32-bit encoding
// Bits  0..6  (7 bits): to_sq (0..80)
// Bits  7..13 (7 bits): from_sq (0..80) if normal move, OR drop PieceType (1..7) if drop
// Bit  14     (1 bit) : is_drop (1 = drop, 0 = board move)
// Bit  15     (1 bit) : is_promote (1 = promote)
// Bits 16..20 (5 bits): moved Piece (before promotion)
// Bits 21..25 (5 bits): captured Piece (NO_PIECE if quiet/drop)
class Move {
public:
    constexpr Move() : data_(0) {}
    constexpr explicit Move(uint32_t raw) : data_(raw) {}

    static constexpr Move none() { return Move(0); }

    static constexpr Move make_move(Square from, Square to, Piece moved,
                                    Piece captured = NO_PIECE, bool promote = false) {
        return Move(static_cast<uint32_t>(to)
                    | (static_cast<uint32_t>(from) << 7)
                    | (static_cast<uint32_t>(promote) << 15)
                    | (static_cast<uint32_t>(moved) << 16)
                    | (static_cast<uint32_t>(captured) << 21));
    }

    static constexpr Move make_drop(PieceType pt, Square to, Color c) {
        return Move(static_cast<uint32_t>(to)
                    | (static_cast<uint32_t>(pt) << 7)
                    | (1U << 14)
                    | (static_cast<uint32_t>(make_piece(c, pt)) << 16));
    }

    constexpr bool is_none() const { return data_ == 0; }
    constexpr bool is_drop() const { return (data_ & (1U << 14)) != 0; }
    constexpr bool is_promote() const { return (data_ & (1U << 15)) != 0; }

    constexpr Square to() const { return static_cast<Square>(data_ & 0x7FU); }
    constexpr Square from() const { return static_cast<Square>((data_ >> 7) & 0x7FU); }
    constexpr PieceType drop_piece_type() const { return static_cast<PieceType>((data_ >> 7) & 0x7FU); }
    constexpr Piece moved_piece() const { return static_cast<Piece>((data_ >> 16) & 0x1FU); }
    constexpr Piece captured_piece() const { return static_cast<Piece>((data_ >> 21) & 0x1FU); }
    constexpr bool is_capture() const { return captured_piece() != NO_PIECE; }

    constexpr uint32_t raw() const { return data_; }
    // 16-bit move key (from/drop, to, drop flag, promote flag) for TT / comparison
    constexpr uint16_t key16() const { return static_cast<uint16_t>(data_ & 0xFFFFU); }

    constexpr bool operator==(const Move& rhs) const { return data_ == rhs.data_; }
    constexpr bool operator!=(const Move& rhs) const { return data_ != rhs.data_; }

    std::string to_usi() const {
        if (is_none()) return "resign";
        std::string s;
        if (is_drop()) {
            static constexpr char DROP_CHAR[PIECE_HAND_NB] = {'?', 'P', 'L', 'N', 'S', 'B', 'R', 'G'};
            s.push_back(DROP_CHAR[drop_piece_type()]);
            s.push_back('*');
        } else {
            s.push_back(static_cast<char>('1' + file_of(from())));
            s.push_back(static_cast<char>('a' + rank_of(from())));
        }
        s.push_back(static_cast<char>('1' + file_of(to())));
        s.push_back(static_cast<char>('a' + rank_of(to())));
        if (is_promote()) {
            s.push_back('+');
        }
        return s;
    }

private:
    uint32_t data_;
};

// Repetition outcome relative to side to move
enum class RepetitionState : uint8_t {
    NONE = 0,
    DRAW,      // Normal 4-fold repetition (千日手)
    WIN,       // Opponent gave perpetual check 4 times (相手の連続王手の千日手)
    LOSE       // Side to move gave perpetual check 4 times (自分の連続王手の千日手)
};

} // namespace shogi
