#pragma once

#include "shogi/core/types.hpp"

namespace shogi {
namespace zobrist {

extern Key BOARD_KEY[PIECE_NB][SQ_NB];
extern Key HAND_KEY[COLOR_NB][PIECE_HAND_NB][19];
constexpr Key SIDE_KEY = 1ULL;

void init();

} // namespace zobrist
} // namespace shogi
