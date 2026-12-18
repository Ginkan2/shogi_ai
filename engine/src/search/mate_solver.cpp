#include "shogi/search/mate_solver.hpp"
#include "shogi/core/bitboard.hpp"
#include "shogi/core/movegen.hpp"

#include <algorithm>
#include <array>

namespace shogi {

namespace {

// Partition checking moves so contact checks (adjacent to enemy king) come first.
void order_checks_contact_first(const Position& pos, MoveList& moves) {
    const Square them_ksq = pos.king_square(~pos.side_to_move());
    if (them_ksq == SQ_NONE || moves.size() <= 1) return;

    const Bitboard king_zone = bb::king_attacks(them_ksq);
    size_t front = 0;
    for (size_t i = 0; i < moves.size(); ++i) {
        if (king_zone.test(moves[i].to())) {
            if (i != front) {
                std::swap(moves[i], moves[front]);
            }
            ++front;
        }
    }
}

bool has_any_legal_move(const Position& pos) {
    MoveList list;
    generate_legal(pos, list);
    return !list.empty();
}

Move find_mate_in_1_exact(Position& pos) {
    if (!pos.in_check()) {
        const Move fast = find_mate_in_1(pos);
        if (!fast.is_none()) return fast;
    }

    MoveList checks;
    generate_checks(pos, checks);
    order_checks_contact_first(pos, checks);

    StateInfo st;
    for (Move m : checks) {
        pos.do_move(m, st);
        const bool mated = !has_any_legal_move(pos);
        pos.undo_move(m);
        if (mated) {
            return m;
        }
    }
    return Move::none();
}

} // namespace

Move find_mate_in_3(Position& pos, bool exact_ply3) {
    if (!pos.in_check()) {
        const Move m1 = find_mate_in_1(pos);
        if (!m1.is_none()) {
            return m1;
        }
    }

    MoveList checks;
    generate_checks(pos, checks);
    if (checks.empty()) {
        return Move::none();
    }
    order_checks_contact_first(pos, checks);

    StateInfo st1, st2;
    MoveList evasions;
    for (Move m : checks) {
        pos.do_move(m, st1);
        generate_legal(pos, evasions);
        if (evasions.empty()) {
            pos.undo_move(m);
            return m; // Exact 1-ply mate (including non-contact / discovered / counter-check)
        }

        bool all_mated = true;
        for (Move ev : evasions) {
            pos.do_move(ev, st2);
            Move reply = (!pos.in_check()) ? find_mate_in_1(pos) : Move::none();
            if (reply.is_none() && exact_ply3) {
                reply = find_mate_in_1_exact(pos);
            }
            pos.undo_move(ev);

            if (reply.is_none()) {
                all_mated = false;
                break;
            }
        }

        pos.undo_move(m);
        if (all_mated) {
            return m;
        }
    }
    return Move::none();
}

// ============================================================================
// DfpnSolver (Depth-First Proof-Number Search)
// ============================================================================

DfpnSolver::DfpnSolver(size_t tt_entries_pow2) {
    resize_tt(tt_entries_pow2);
}

void DfpnSolver::resize_tt(size_t tt_entries_pow2) {
    tt_entries_pow2 = std::clamp<size_t>(tt_entries_pow2, 10, 22);
    const size_t n = size_t{1} << tt_entries_pow2;
    table_.assign(n, DfpnEntry{});
    tt_mask_ = n - 1;
    gen_ = 1;
}

void DfpnSolver::clear() {
    ++gen_;
    if (gen_ == 0) {
        std::fill(table_.begin(), table_.end(), DfpnEntry{});
        gen_ = 1;
    }
}

bool DfpnSolver::tt_probe(uint64_t bkey, uint64_t hkey, uint8_t is_or, DfpnEntry& out) const {
    const size_t base = static_cast<size_t>((bkey ^ (hkey * 0x9e3779b97f4a7c15ULL)) & tt_mask_) & ~size_t{1};
    for (size_t s = 0; s < 2; ++s) {
        const DfpnEntry& e = table_[base + s];
        if (e.gen == gen_ && e.board_key == bkey && e.hand_key == hkey && e.is_or == is_or) {
            out = e;
            return true;
        }
    }
    return false;
}

void DfpnSolver::tt_store(uint64_t bkey, uint64_t hkey, uint8_t is_or,
                          uint32_t pn, uint32_t dn, Move best_move) {
    const size_t base = static_cast<size_t>((bkey ^ (hkey * 0x9e3779b97f4a7c15ULL)) & tt_mask_) & ~size_t{1};

    size_t target = base;
    for (size_t s = 0; s < 2; ++s) {
        const DfpnEntry& e = table_[base + s];
        if (e.gen == gen_ && e.board_key == bkey && e.hand_key == hkey && e.is_or == is_or) {
            target = base + s;
            goto write_slot;
        }
    }

    // Prefer stale generation slot
    if (table_[base].gen != gen_) {
        target = base;
    } else if (table_[base + 1].gen != gen_) {
        target = base + 1;
    } else {
        // Preserve proven/disproven entries when possible
        const bool solved0 = (table_[base].pn == 0 || table_[base].dn == 0);
        const bool solved1 = (table_[base + 1].pn == 0 || table_[base + 1].dn == 0);
        if (solved0 && !solved1) {
            target = base + 1;
        } else if (!solved0 && solved1) {
            target = base;
        } else {
            // Evict the entry with smaller (pn + dn)
            const uint64_t w0 = static_cast<uint64_t>(table_[base].pn) + table_[base].dn;
            const uint64_t w1 = static_cast<uint64_t>(table_[base + 1].pn) + table_[base + 1].dn;
            target = (w0 <= w1) ? base : (base + 1);
        }
    }

write_slot:
    DfpnEntry& dst = table_[target];
    dst.board_key = bkey;
    dst.hand_key = hkey;
    dst.pn = pn;
    dst.dn = dn;
    if (!best_move.is_none() || dst.gen != gen_) {
        dst.move_raw = best_move.raw();
    }
    dst.gen = gen_;
    dst.is_or = is_or;
}

bool DfpnSolver::should_abort() {
    if (aborted_) return true;
    if ((nodes_ & 255ULL) != 0) return false;

    if (stop_flag_ && stop_flag_->load(std::memory_order_relaxed)) {
        aborted_ = true;
        return true;
    }
    if (max_nodes_ > 0 && nodes_ >= max_nodes_) {
        aborted_ = true;
        return true;
    }
    if (max_time_ms_ > 0) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - start_time_).count();
        if (elapsed >= max_time_ms_) {
            aborted_ = true;
            return true;
        }
    }
    return false;
}

DfpnSolver::MidResult DfpnSolver::mid(Position& pos, int ply, uint32_t th_pn, uint32_t th_dn, bool is_or) {
    ++nodes_;
    if (should_abort()) {
        return {1, 1, true};
    }

    if (ply >= max_ply_) {
        hit_depth_limit_ = true;
        return {DFPN_INF, 0, true};
    }

    const uint64_t bkey = pos.board_key();
    const uint64_t hkey = pos.hand_key();
    const uint64_t full_key = bkey ^ hkey;

    // Cycle detection along current recursion stack (perpetual check is illegal in Shogi)
    for (int i = 0; i < ply; ++i) {
        if (path_keys_[static_cast<size_t>(i)] == full_key) {
            return {DFPN_INF, 0, true};
        }
    }

    // Pre-root game history repetition guard
    if (ply > 0 && pos.is_repetition() != RepetitionState::NONE) {
        return {DFPN_INF, 0, true};
    }

    const uint8_t or_flag = is_or ? 1 : 0;

    // Check TT before expanding
    DfpnEntry cur_e;
    if (tt_probe(bkey, hkey, or_flag, cur_e)) {
        if (cur_e.pn == 0 || cur_e.dn == 0 || cur_e.pn >= th_pn || cur_e.dn >= th_dn) {
            if (ply == 0 && cur_e.pn == 0 && cur_e.move_raw != 0) {
                root_best_move_ = Move(cur_e.move_raw);
            }
            return {cur_e.pn, cur_e.dn, false};
        }
    }

    // Fast 1-ply mate shortcut at OR-nodes
    if (is_or && !pos.in_check()) {
        const Move m1 = find_mate_in_1(pos);
        if (!m1.is_none()) {
            tt_store(bkey, hkey, 1, 0, DFPN_INF, m1);
            if (ply == 0) {
                root_best_move_ = m1;
            }
            return {0, DFPN_INF, false};
        }
    }

    MoveList moves;
    if (is_or) {
        generate_checks(pos, moves);
        if (moves.empty()) {
            tt_store(bkey, hkey, 1, DFPN_INF, 0, Move::none());
            return {DFPN_INF, 0, false};
        }
        order_checks_contact_first(pos, moves);
    } else {
        generate_legal(pos, moves);
        if (moves.empty()) {
            // Defender has no legal evasions -> CHECKMATE!
            tt_store(bkey, hkey, 0, 0, DFPN_INF, Move::none());
            return {0, DFPN_INF, false};
        }
    }

    path_keys_[static_cast<size_t>(ply)] = full_key;

    const size_t k = moves.size();
    std::array<uint64_t, MAX_MOVES> child_bkey;
    std::array<uint64_t, MAX_MOVES> child_hkey;
    std::array<uint32_t, MAX_MOVES> child_pn;
    std::array<uint32_t, MAX_MOVES> child_dn;
    std::array<bool, MAX_MOVES> child_cycle;

    bool any_cycle = false;
    const uint8_t child_or_flag = is_or ? 0 : 1;

    StateInfo st;
    for (size_t i = 0; i < k; ++i) {
        pos.do_move(moves[i], st);
        const uint64_t cb = pos.board_key();
        const uint64_t ch = pos.hand_key();
        const uint64_t cf = cb ^ ch;
        child_bkey[i] = cb;
        child_hkey[i] = ch;

        bool is_cyc = false;
        for (int p = 0; p <= ply; ++p) {
            if (path_keys_[static_cast<size_t>(p)] == cf) {
                is_cyc = true;
                break;
            }
        }

        if (is_cyc) {
            child_pn[i] = DFPN_INF;
            child_dn[i] = 0;
            child_cycle[i] = true;
            any_cycle = true;
        } else {
            DfpnEntry ce;
            if (tt_probe(cb, ch, child_or_flag, ce)) {
                child_pn[i] = ce.pn;
                child_dn[i] = ce.dn;
            } else {
                child_pn[i] = 1;
                child_dn[i] = 1;
            }
            child_cycle[i] = false;
        }
        pos.undo_move(moves[i]);
    }

    uint32_t pn = 1;
    uint32_t dn = 1;
    size_t best_idx = 0;

    while (true) {
        uint32_t second_val = DFPN_INF;

        if (is_or) {
            pn = DFPN_INF;
            dn = 0;
            best_idx = 0;
            for (size_t i = 0; i < k; ++i) {
                dn = add_sat(dn, child_dn[i]);
                if (child_pn[i] < pn) {
                    second_val = pn;
                    pn = child_pn[i];
                    best_idx = i;
                } else if (child_pn[i] < second_val) {
                    second_val = child_pn[i];
                }
            }
        } else {
            pn = 0;
            dn = DFPN_INF;
            best_idx = 0;
            for (size_t i = 0; i < k; ++i) {
                pn = add_sat(pn, child_pn[i]);
                if (child_dn[i] < dn) {
                    second_val = dn;
                    dn = child_dn[i];
                    best_idx = i;
                } else if (child_dn[i] < second_val) {
                    second_val = child_dn[i];
                }
            }
        }

        if (pn == 0 || dn == 0 || pn >= th_pn || dn >= th_dn || aborted_) {
            break;
        }

        uint32_t c_th_pn = DFPN_INF;
        uint32_t c_th_dn = DFPN_INF;

        if (is_or) {
            c_th_pn = std::min(th_pn, add_sat(second_val, 1));
            const uint32_t others_dn = (dn >= child_dn[best_idx]) ? (dn - child_dn[best_idx]) : 0;
            c_th_dn = (th_dn >= DFPN_INF) ? DFPN_INF
                                          : ((th_dn > others_dn) ? (th_dn - others_dn) : 1U);
        } else {
            const uint32_t others_pn = (pn >= child_pn[best_idx]) ? (pn - child_pn[best_idx]) : 0;
            c_th_pn = (th_pn >= DFPN_INF) ? DFPN_INF
                                          : ((th_pn > others_pn) ? (th_pn - others_pn) : 1U);
            c_th_dn = std::min(th_dn, add_sat(second_val, 1));
        }

        pos.do_move(moves[best_idx], st);
        const MidResult cr = mid(pos, ply + 1, c_th_pn, c_th_dn, !is_or);
        pos.undo_move(moves[best_idx]);

        if (aborted_) {
            return {pn, dn, true};
        }

        child_pn[best_idx] = cr.pn;
        child_dn[best_idx] = cr.dn;
        if (cr.had_cycle) {
            child_cycle[best_idx] = true;
            any_cycle = true;
        }

        // Refresh non-cycle siblings from TT to absorb transpositions immediately
        for (size_t i = 0; i < k; ++i) {
            if (i == best_idx || child_cycle[i]) continue;
            DfpnEntry ce;
            if (tt_probe(child_bkey[i], child_hkey[i], child_or_flag, ce)) {
                child_pn[i] = ce.pn;
                child_dn[i] = ce.dn;
            }
        }
    }

    if (!aborted_) {
        const Move best_m = (is_or && pn == 0) ? moves[best_idx] : Move::none();
        if (ply == 0 && is_or && pn == 0) {
            root_best_move_ = best_m;
        }

        // Soundness / GHI guard:
        //   - Proven mates (pn == 0) NEVER rely on cycles/cutoffs -> always safe to store.
        //   - Disproofs or heuristic bounds are stored only when free of cycle/cutoff dependence.
        if (pn == 0) {
            tt_store(bkey, hkey, or_flag, 0, DFPN_INF, best_m);
        } else if (!any_cycle) {
            tt_store(bkey, hkey, or_flag, pn, dn, Move::none());
        }
    }

    return {pn, dn, any_cycle && (pn != 0)};
}

void DfpnSolver::extract_pv(Position& pos, std::vector<Move>& pv, int max_ply) {
    pv.clear();
    std::vector<StateInfo> states(static_cast<size_t>(max_ply + 2));
    std::vector<uint64_t> visited;
    visited.reserve(static_cast<size_t>(max_ply + 2));

    bool is_or = true;
    int depth = 0;

    while (depth < max_ply) {
        const uint64_t fk = pos.key();
        if (std::find(visited.begin(), visited.end(), fk) != visited.end()) {
            break;
        }
        visited.push_back(fk);

        if (is_or) {
            Move chosen = Move::none();
            if (depth == 0 && !root_best_move_.is_none() && is_legal_move(pos, root_best_move_)) {
                chosen = root_best_move_;
            } else {
                DfpnEntry e;
                if (tt_probe(pos.board_key(), pos.hand_key(), 1, e) && e.pn == 0 && e.move_raw != 0) {
                    const Move cand = Move(e.move_raw);
                    if (is_legal_move(pos, cand)) {
                        chosen = cand;
                    }
                }
            }

            if (chosen.is_none() && !pos.in_check()) {
                chosen = find_mate_in_1(pos);
            }

            if (chosen.is_none()) {
                MoveList checks;
                generate_checks(pos, checks);
                StateInfo tmp_st;
                for (Move m : checks) {
                    pos.do_move(m, tmp_st);
                    if (!has_any_legal_move(pos)) {
                        chosen = m;
                        pos.undo_move(m);
                        break;
                    }
                    DfpnEntry ce;
                    if (tt_probe(pos.board_key(), pos.hand_key(), 0, ce) && ce.pn == 0) {
                        chosen = m;
                        pos.undo_move(m);
                        break;
                    }
                    pos.undo_move(m);
                }
            }

            if (chosen.is_none()) break;

            pv.push_back(chosen);
            pos.do_move(chosen, states[static_cast<size_t>(depth)]);
            is_or = false;
            ++depth;
        } else {
            MoveList evasions;
            generate_legal(pos, evasions);
            if (evasions.empty()) {
                break; // Checkmate reached!
            }
            // Pick a legal evasion (prefer one that is already recorded as proven in TT)
            Move chosen = evasions[0];
            StateInfo tmp_st;
            for (Move ev : evasions) {
                pos.do_move(ev, tmp_st);
                DfpnEntry ce;
                const bool proven = tt_probe(pos.board_key(), pos.hand_key(), 1, ce) && ce.pn == 0;
                pos.undo_move(ev);
                if (proven) {
                    chosen = ev;
                    break;
                }
            }
            pv.push_back(chosen);
            pos.do_move(chosen, states[static_cast<size_t>(depth)]);
            is_or = true;
            ++depth;
        }
    }

    // Restore original position
    for (int i = depth - 1; i >= 0; --i) {
        pos.undo_move(pv[static_cast<size_t>(i)]);
    }
}

MateResult DfpnSolver::solve(Position& pos,
                             uint64_t max_nodes,
                             int64_t max_time_ms,
                             const std::atomic<bool>& stop_flag,
                             int max_ply) {
    MateResult result;
    start_time_ = Clock::now();

    const Square them_ksq = pos.king_square(~pos.side_to_move());
    if (them_ksq == SQ_NONE) {
        result.status = MateStatus::DISPROVEN;
        return result;
    }

    // Instant 1-ply mate fast path
    if (!pos.in_check()) {
        const Move m1 = find_mate_in_1(pos);
        if (!m1.is_none()) {
            result.status = MateStatus::PROVEN;
            result.pv = {m1};
            result.nodes = 1;
            result.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - start_time_).count();
            return result;
        }
    }

    clear();
    nodes_ = 0;
    max_nodes_ = max_nodes;
    max_time_ms_ = max_time_ms;
    max_ply_ = std::clamp(max_ply, 1, MAX_DFPN_PLY - 1);
    stop_flag_ = &stop_flag;
    aborted_ = false;
    hit_depth_limit_ = false;
    root_best_move_ = Move::none();

    const MidResult r = mid(pos, 0, DFPN_INF, DFPN_INF, true);

    result.nodes = nodes_;
    result.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now() - start_time_).count();

    if (aborted_) {
        result.status = MateStatus::UNKNOWN;
    } else if (r.pn == 0) {
        extract_pv(pos, result.pv, max_ply_);
        if (result.pv.empty() && !root_best_move_.is_none()) {
            result.pv.push_back(root_best_move_);
        }
        result.status = !result.pv.empty() ? MateStatus::PROVEN : MateStatus::UNKNOWN;
    } else if (r.dn == 0 && !hit_depth_limit_) {
        result.status = MateStatus::DISPROVEN;
    } else {
        result.status = MateStatus::UNKNOWN;
    }

    return result;
}

} // namespace shogi
