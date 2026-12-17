#include "shogi/core/bitboard.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <mutex>
#include <sstream>

namespace shogi {

std::string Bitboard::to_string() const {
    std::ostringstream oss;
    oss << "  9 8 7 6 5 4 3 2 1\n";
    for (int r = RANK_1; r < RANK_NB; ++r) {
        oss << static_cast<char>('a' + r) << ' ';
        for (int f = FILE_9; f >= FILE_1; --f) {
            Square sq = make_square(static_cast<File>(f), static_cast<Rank>(r));
            oss << (test(sq) ? '1' : '.') << ' ';
        }
        oss << '\n';
    }
    return oss.str();
}

namespace bb {

Bitboard SQUARE_BB[SQ_NB];
Bitboard FILE_BB[FILE_NB];
Bitboard RANK_BB[RANK_NB];
Bitboard PROMOTION_ZONE_BB[COLOR_NB];
Bitboard BETWEEN_BB[SQ_NB][SQ_NB];
Bitboard LINE_BB[SQ_NB][SQ_NB];

Bitboard PAWN_ATTACKS[COLOR_NB][SQ_NB];
Bitboard KNIGHT_ATTACKS[COLOR_NB][SQ_NB];
Bitboard SILVER_ATTACKS[COLOR_NB][SQ_NB];
Bitboard GOLD_ATTACKS[COLOR_NB][SQ_NB];
Bitboard KING_ATTACKS[SQ_NB];

Bitboard FILE_ATTACKS[SQ_NB][128];
Bitboard LANCE_FORWARD_MASK[COLOR_NB][SQ_NB];

Bitboard RANK_MASK[RANK_NB];
uint64_t RANK_MERGED_MASK[RANK_NB];
Bitboard RANK_ATTACKS[SQ_NB][128];

Bitboard BISHOP_MASK[SQ_NB];
uint64_t BISHOP_MERGED_MASK[SQ_NB];
uint32_t BISHOP_OFFSET[SQ_NB];
std::vector<Bitboard> BISHOP_ATTACKS;

namespace {

bool in_board(int f, int r) {
    return f >= 0 && f < FILE_NB && r >= 0 && r < RANK_NB;
}

Bitboard compute_ray_attacks(Square sq, const Bitboard& occ,
                             const int df[], const int dr[], int num_dirs) {
    Bitboard res = Bitboard::empty();
    const int f0 = static_cast<int>(file_of(sq));
    const int r0 = static_cast<int>(rank_of(sq));
    for (int d = 0; d < num_dirs; ++d) {
        int f = f0 + df[d];
        int r = r0 + dr[d];
        while (in_board(f, r)) {
            Square s = make_square(static_cast<File>(f), static_cast<Rank>(r));
            res.set(s);
            if (occ.test(s)) break;
            f += df[d];
            r += dr[d];
        }
    }
    return res;
}

void init_impl() {
    // 1. Basic square, file, rank, and promotion zone bitboards
    for (int s = 0; s < SQ_NB; ++s) {
        SQUARE_BB[s] = Bitboard::empty();
        SQUARE_BB[s].set(static_cast<Square>(s));
    }

    for (int f = 0; f < FILE_NB; ++f) {
        FILE_BB[f] = Bitboard::empty();
        for (int r = 0; r < RANK_NB; ++r) {
            FILE_BB[f].set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
        }
    }

    for (int r = 0; r < RANK_NB; ++r) {
        RANK_BB[r] = Bitboard::empty();
        for (int f = 0; f < FILE_NB; ++f) {
            RANK_BB[r].set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
        }
    }

    PROMOTION_ZONE_BB[BLACK] = RANK_BB[RANK_1] | RANK_BB[RANK_2] | RANK_BB[RANK_3];
    PROMOTION_ZONE_BB[WHITE] = RANK_BB[RANK_7] | RANK_BB[RANK_8] | RANK_BB[RANK_9];

    // 2. Step attacks
    for (int s = 0; s < SQ_NB; ++s) {
        const Square sq = static_cast<Square>(s);
        const int f = static_cast<int>(file_of(sq));
        const int r = static_cast<int>(rank_of(sq));

        // King
        KING_ATTACKS[s] = Bitboard::empty();
        for (int df = -1; df <= 1; ++df) {
            for (int dr = -1; dr <= 1; ++dr) {
                if (df == 0 && dr == 0) continue;
                if (in_board(f + df, r + dr)) {
                    KING_ATTACKS[s].set(make_square(static_cast<File>(f + df), static_cast<Rank>(r + dr)));
                }
            }
        }

        for (int c = 0; c < COLOR_NB; ++c) {
            const int fwd = (c == BLACK) ? -1 : 1; // Black moves toward RANK_1 (-1), White toward RANK_9 (+1)

            // Pawn
            PAWN_ATTACKS[c][s] = Bitboard::empty();
            if (in_board(f, r + fwd)) {
                PAWN_ATTACKS[c][s].set(make_square(static_cast<File>(f), static_cast<Rank>(r + fwd)));
            }

            // Knight
            KNIGHT_ATTACKS[c][s] = Bitboard::empty();
            if (in_board(f - 1, r + 2 * fwd)) {
                KNIGHT_ATTACKS[c][s].set(make_square(static_cast<File>(f - 1), static_cast<Rank>(r + 2 * fwd)));
            }
            if (in_board(f + 1, r + 2 * fwd)) {
                KNIGHT_ATTACKS[c][s].set(make_square(static_cast<File>(f + 1), static_cast<Rank>(r + 2 * fwd)));
            }

            // Silver: forward 3 + backward 2 diagonals
            SILVER_ATTACKS[c][s] = Bitboard::empty();
            const int s_df[5] = {-1, 0, 1, -1, 1};
            const int s_dr[5] = {fwd, fwd, fwd, -fwd, -fwd};
            for (int i = 0; i < 5; ++i) {
                if (in_board(f + s_df[i], r + s_dr[i])) {
                    SILVER_ATTACKS[c][s].set(make_square(static_cast<File>(f + s_df[i]), static_cast<Rank>(r + s_dr[i])));
                }
            }

            // Gold: forward 3 + side 2 + backward 1
            GOLD_ATTACKS[c][s] = Bitboard::empty();
            const int g_df[6] = {-1, 0, 1, -1, 1, 0};
            const int g_dr[6] = {fwd, fwd, fwd, 0, 0, -fwd};
            for (int i = 0; i < 6; ++i) {
                if (in_board(f + g_df[i], r + g_dr[i])) {
                    GOLD_ATTACKS[c][s].set(make_square(static_cast<File>(f + g_df[i]), static_cast<Rank>(r + g_dr[i])));
                }
            }

            // Lance forward ray mask (strictly forward along the same file)
            LANCE_FORWARD_MASK[c][s] = Bitboard::empty();
            for (int rr = r + fwd; in_board(f, rr); rr += fwd) {
                LANCE_FORWARD_MASK[c][s].set(make_square(static_cast<File>(f), static_cast<Rank>(rr)));
            }
        }
    }

    // 3. FILE_ATTACKS[sq][128]
    {
        constexpr int df[2] = {0, 0};
        constexpr int dr[2] = {-1, 1};
        for (int s = 0; s < SQ_NB; ++s) {
            const Square sq = static_cast<Square>(s);
            const File f = file_of(sq);
            for (uint32_t idx = 0; idx < 128; ++idx) {
                Bitboard occ = Bitboard::empty();
                for (int r = RANK_2; r <= RANK_8; ++r) {
                    if (idx & (1U << (r - 1))) {
                        occ.set(make_square(f, static_cast<Rank>(r)));
                    }
                }
                FILE_ATTACKS[s][idx] = compute_ray_attacks(sq, occ, df, dr, 2);
            }
        }
    }

    // 4. RANK_ATTACKS[sq][128]
    {
        constexpr int df[2] = {-1, 1};
        constexpr int dr[2] = {0, 0};
        for (int r = 0; r < RANK_NB; ++r) {
            Bitboard mask = Bitboard::empty();
            for (int f = FILE_2; f <= FILE_8; ++f) {
                mask.set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
            }
            assert((mask.p[0] & mask.p[1]) == 0);
            RANK_MASK[r] = mask;
            RANK_MERGED_MASK[r] = mask.p[0] | mask.p[1];
        }

        for (int s = 0; s < SQ_NB; ++s) {
            const Square sq = static_cast<Square>(s);
            const Rank r = rank_of(sq);
            const Bitboard& mask = RANK_MASK[r];
            const uint64_t m = RANK_MERGED_MASK[r];

            uint64_t sub = 0;
            do {
                Bitboard occ(sub & mask.p[0], sub & mask.p[1]);
                const uint64_t idx = pext64(sub, m);
                RANK_ATTACKS[s][idx] = compute_ray_attacks(sq, occ, df, dr, 2);
                sub = (sub - m) & m;
            } while (sub != 0);
        }
    }

    // 5. BISHOP_ATTACKS (disjoint PEXT table)
    {
        constexpr int df[4] = {-1, -1, 1, 1};
        constexpr int dr[4] = {-1, 1, -1, 1};

        uint32_t total_size = 0;
        for (int s = 0; s < SQ_NB; ++s) {
            const Square sq = static_cast<Square>(s);
            const int f0 = static_cast<int>(file_of(sq));
            const int r0 = static_cast<int>(rank_of(sq));
            Bitboard mask = Bitboard::empty();
            for (int d = 0; d < 4; ++d) {
                int f = f0 + df[d];
                int r = r0 + dr[d];
                while (f > FILE_1 && f < FILE_9 && r > RANK_1 && r < RANK_9) {
                    mask.set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
                    f += df[d];
                    r += dr[d];
                }
            }
            assert((mask.p[0] & mask.p[1]) == 0);
            BISHOP_MASK[s] = mask;
            BISHOP_MERGED_MASK[s] = mask.p[0] | mask.p[1];
            BISHOP_OFFSET[s] = total_size;
            total_size += (1U << std::popcount(BISHOP_MERGED_MASK[s]));
        }

        BISHOP_ATTACKS.assign(total_size, Bitboard::empty());
        for (int s = 0; s < SQ_NB; ++s) {
            const Square sq = static_cast<Square>(s);
            const Bitboard& mask = BISHOP_MASK[s];
            const uint64_t m = BISHOP_MERGED_MASK[s];
            const uint32_t offset = BISHOP_OFFSET[s];

            uint64_t sub = 0;
            do {
                Bitboard occ(sub & mask.p[0], sub & mask.p[1]);
                const uint64_t idx = pext64(sub, m);
                BISHOP_ATTACKS[offset + idx] = compute_ray_attacks(sq, occ, df, dr, 4);
                sub = (sub - m) & m;
            } while (sub != 0);
        }
    }

    // 6. BETWEEN_BB and LINE_BB
    for (int s1 = 0; s1 < SQ_NB; ++s1) {
        const Square sq1 = static_cast<Square>(s1);
        const int f1 = static_cast<int>(file_of(sq1));
        const int r1 = static_cast<int>(rank_of(sq1));
        for (int s2 = 0; s2 < SQ_NB; ++s2) {
            BETWEEN_BB[s1][s2] = Bitboard::empty();
            LINE_BB[s1][s2] = Bitboard::empty();
            if (s1 == s2) continue;

            const Square sq2 = static_cast<Square>(s2);
            const int f2 = static_cast<int>(file_of(sq2));
            const int r2 = static_cast<int>(rank_of(sq2));
            const int df = f2 - f1;
            const int dr = r2 - r1;

            int step_f = 0;
            int step_r = 0;
            if (df == 0) {
                step_r = (dr > 0) ? 1 : -1;
            } else if (dr == 0) {
                step_f = (df > 0) ? 1 : -1;
            } else if (std::abs(df) == std::abs(dr)) {
                step_f = (df > 0) ? 1 : -1;
                step_r = (dr > 0) ? 1 : -1;
            } else {
                continue;
            }

            // Fill BETWEEN_BB (strictly between sq1 and sq2)
            for (int f = f1 + step_f, r = r1 + step_r; f != f2 || r != r2; f += step_f, r += step_r) {
                BETWEEN_BB[s1][s2].set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
            }

            // Fill LINE_BB (entire line through sq1 and sq2)
            LINE_BB[s1][s2].set(sq1);
            for (int f = f1 + step_f, r = r1 + step_r; in_board(f, r); f += step_f, r += step_r) {
                LINE_BB[s1][s2].set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
            }
            for (int f = f1 - step_f, r = r1 - step_r; in_board(f, r); f -= step_f, r -= step_r) {
                LINE_BB[s1][s2].set(make_square(static_cast<File>(f), static_cast<Rank>(r)));
            }
        }
    }
}

} // namespace

void init() {
    static std::once_flag flag;
    std::call_once(flag, init_impl);
}

} // namespace bb
} // namespace shogi
