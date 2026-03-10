"""
Numba JIT-compiled Monte Carlo simulation for prop firm evaluation.

Signature-based path (block bootstrap + intraday replay); same logic as
run_monte_carlo_from_daily_signatures. Uses parallel execution (prange).
"""
import numpy as np
from numba import njit, prange
from typing import Optional, Tuple


# ─── Signature-based MC (block bootstrap + intraday replay); same logic as run_monte_carlo_from_daily_signatures ───

@njit(cache=True, fastmath=True)
def _replay_qual_bulenox_one(
    path_row: np.ndarray,
    max_days: int,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    event_is_close: np.ndarray,
    starting_balance: float,
    profit_target: float,
    trailing_drawdown: float,
) -> Tuple[int, int, int, int, int, int, int, float, float, float]:
    """
    Replay one qualification (Bulenox intraday). path_row = path_indices[i, :].
    Returns: (passed, blown, timed_out, days_to_pass, days_to_blow, trades_to_pass, trades_to_blow, peak_dd, worst_dd_survived, final_balance)
    """
    balance = starting_balance
    peak = balance
    target = starting_balance + profit_target
    dd = trailing_drawdown
    trade_count = 0
    worst_dd_survived = 0.0
    for t in range(max_days):
        d = path_row[t]
        day_start = balance
        start_idx = day_event_offset[d]
        end_idx = day_event_offset[d + 1]
        for e in range(start_idx, end_idx):
            val = event_vals[e]
            balance_at = day_start + val
            if event_is_close[e]:
                trade_count += 1
            if balance_at > peak:
                peak = balance_at
            drawdown = peak - balance_at
            if drawdown > worst_dd_survived:
                worst_dd_survived = drawdown
            if balance_at <= peak - dd:
                return (0, 1, 0, 0, t + 1, 0, trade_count, peak - balance_at, worst_dd_survived, balance_at)
            if balance_at >= target:
                return (1, 0, 0, t + 1, 0, trade_count, 0, peak - balance_at, worst_dd_survived, balance_at)
        balance = day_start + day_net[d]
        drawdown = peak - balance
        if drawdown > worst_dd_survived:
            worst_dd_survived = drawdown
    return (0, 0, 1, 0, 0, 0, 0, peak - balance, worst_dd_survived, balance)


@njit(cache=True, fastmath=True)
def _replay_qual_eod_one(
    path_row: np.ndarray,
    max_days: int,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    event_is_close: np.ndarray,
    starting_balance: float,
    profit_target: float,
    max_loss_limit: float,
    dll_cap: float,
) -> Tuple[int, int, int, int, int, int, int, float, float, float]:
    """
    EOD qual: peak updates only at EOD. breach = balance < peak - MLL. dll_cap >= 0 caps daily loss (no blow); use -1 for no cap.
    Returns same as _replay_qual_bulenox_one.
    """
    balance = starting_balance
    peak = balance
    target = starting_balance + profit_target
    mll = max_loss_limit
    trade_count = 0
    worst_dd_survived = 0.0
    for t in range(max_days):
        d = path_row[t]
        day_start = balance
        start_idx = day_event_offset[d]
        end_idx = day_event_offset[d + 1]
        day_balance = day_start
        for e in range(start_idx, end_idx):
            val = event_vals[e]
            balance_at = day_start + val
            if event_is_close[e]:
                trade_count += 1
            drawdown = peak - balance_at
            if drawdown > worst_dd_survived:
                worst_dd_survived = drawdown
            if dll_cap >= 0.0 and (day_start - balance_at) >= dll_cap:
                balance_at = day_start - dll_cap
                day_balance = balance_at
                break
            if balance_at < peak - mll:
                return (0, 1, 0, 0, t + 1, 0, trade_count, peak - balance_at, worst_dd_survived, balance_at)
            if balance_at >= target:
                return (1, 0, 0, t + 1, 0, trade_count, 0, peak - balance_at, worst_dd_survived, balance_at)
            day_balance = balance_at
        balance = day_start + day_net[d]
        drawdown_eod = peak - balance
        if drawdown_eod > worst_dd_survived:
            worst_dd_survived = drawdown_eod
        if balance > peak:
            peak = balance
    return (0, 0, 1, 0, 0, 0, 0, peak - balance, worst_dd_survived, balance)


@njit(cache=True, fastmath=True, parallel=True)
def _run_qual_signatures_bulenox(
    path_indices: np.ndarray,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    event_is_close: np.ndarray,
    starting_balance: float,
    profit_target: float,
    trailing_drawdown: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run qualification Bulenox for all sims. path_indices (num_sims, max_days)."""
    num_sims = path_indices.shape[0]
    max_days = path_indices.shape[1]
    passed = np.zeros(num_sims, dtype=np.int8)
    blown = np.zeros(num_sims, dtype=np.int8)
    timed_out = np.zeros(num_sims, dtype=np.int8)
    days_to_pass = np.zeros(num_sims, dtype=np.int32)
    days_to_blow = np.zeros(num_sims, dtype=np.int32)
    trades_to_pass = np.zeros(num_sims, dtype=np.int32)
    trades_to_blow = np.zeros(num_sims, dtype=np.int32)
    peak_dd = np.zeros(num_sims, dtype=np.float64)
    worst_dd = np.zeros(num_sims, dtype=np.float64)
    final_balance = np.zeros(num_sims, dtype=np.float64)
    for i in prange(num_sims):
        p, b, to, dpass, dblow, tpass, tblow, pd, wd, fb = _replay_qual_bulenox_one(
            path_indices[i], max_days, day_net, day_event_offset, event_vals, event_is_close,
            starting_balance, profit_target, trailing_drawdown,
        )
        passed[i] = p
        blown[i] = b
        timed_out[i] = to
        days_to_pass[i] = dpass
        days_to_blow[i] = dblow
        trades_to_pass[i] = tpass
        trades_to_blow[i] = tblow
        peak_dd[i] = pd
        worst_dd[i] = wd
        final_balance[i] = fb
    return passed, blown, timed_out, days_to_pass, days_to_blow, trades_to_pass, trades_to_blow, peak_dd, worst_dd, final_balance


@njit(cache=True, fastmath=True, parallel=True)
def _run_qual_signatures_eod(
    path_indices: np.ndarray,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    event_is_close: np.ndarray,
    starting_balance: float,
    profit_target: float,
    max_loss_limit: float,
    dll_cap: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run qualification EOD for all sims."""
    num_sims = path_indices.shape[0]
    max_days = path_indices.shape[1]
    passed = np.zeros(num_sims, dtype=np.int8)
    blown = np.zeros(num_sims, dtype=np.int8)
    timed_out = np.zeros(num_sims, dtype=np.int8)
    days_to_pass = np.zeros(num_sims, dtype=np.int32)
    days_to_blow = np.zeros(num_sims, dtype=np.int32)
    trades_to_pass = np.zeros(num_sims, dtype=np.int32)
    trades_to_blow = np.zeros(num_sims, dtype=np.int32)
    peak_dd = np.zeros(num_sims, dtype=np.float64)
    worst_dd = np.zeros(num_sims, dtype=np.float64)
    final_balance = np.zeros(num_sims, dtype=np.float64)
    for i in prange(num_sims):
        p, b, to, dpass, dblow, tpass, tblow, pd, wd, fb = _replay_qual_eod_one(
            path_indices[i], max_days, day_net, day_event_offset, event_vals, event_is_close,
            starting_balance, profit_target, max_loss_limit, dll_cap,
        )
        passed[i] = p
        blown[i] = b
        timed_out[i] = to
        days_to_pass[i] = dpass
        days_to_blow[i] = dblow
        trades_to_pass[i] = tpass
        trades_to_blow[i] = tblow
        peak_dd[i] = pd
        worst_dd[i] = wd
        final_balance[i] = fb
    return passed, blown, timed_out, days_to_pass, days_to_blow, trades_to_pass, trades_to_blow, peak_dd, worst_dd, final_balance


_MAX_PAYOUTS = 10


@njit(cache=True, fastmath=True)
def _replay_master_bulenox_one(
    path_row: np.ndarray,
    max_days: int,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    starting_balance: float,
    trailing_drawdown: float,
    payout_threshold: float,
    locked_trailing_stop: float,
    min_payout: float,
    max_payout_first_3: float,
    consistency_rule_pct: float,
    payout_days_out: np.ndarray,
    payout_amts_out: np.ndarray,
) -> Tuple[int, int, float, float, int, int]:
    """
    Replay one master Bulenox. Fills payout_days_out[:], payout_amts_out[:] (length _MAX_PAYOUTS).
    Returns: (blown_wo, n_payouts, total_withdrawn, final_balance, days_simulated, drawdown_locked).
    """
    for k in range(_MAX_PAYOUTS):
        payout_days_out[k] = 0
        payout_amts_out[k] = 0.0
    balance = starting_balance
    peak = balance
    trailing_locked = False
    total_profit = 0.0
    best_day_profit = 0.0
    last_payout_day = 0
    n_payouts = 0
    total_withdrawn = 0.0
    drawdown_locked = 0
    for t in range(max_days):
        d = path_row[t]
        day_start = balance
        day_pnl = day_net[d]
        start_idx = day_event_offset[d]
        end_idx = day_event_offset[d + 1]
        for e in range(start_idx, end_idx):
            val = event_vals[e]
            balance_at = day_start + val
            if balance_at > peak:
                peak = balance_at
                if not trailing_locked and balance_at >= payout_threshold:
                    trailing_locked = True
                    drawdown_locked = 1
            trailing_stop = locked_trailing_stop if trailing_locked else (peak - trailing_drawdown)
            if balance_at <= trailing_stop:
                blown_wo = 1 if n_payouts == 0 else 0
                return (blown_wo, n_payouts, total_withdrawn, balance_at, t + 1, drawdown_locked)
        balance = day_start + day_pnl
        total_profit += day_pnl
        if day_pnl > best_day_profit:
            best_day_profit = day_pnl
        days_since_payout = (t + 1) - last_payout_day
        if days_since_payout >= 10 and balance > payout_threshold:
            available = balance - payout_threshold
            if available >= min_payout:
                consistency_ok = consistency_rule_pct >= 1.0 or total_profit <= 0 or best_day_profit <= total_profit * consistency_rule_pct
                if consistency_ok:
                    if n_payouts < 3:
                        payout_amt = min(available, max_payout_first_3)
                        if payout_amt >= min_payout:
                            total_withdrawn += payout_amt
                            balance -= payout_amt
                            payout_days_out[n_payouts] = t + 1
                            payout_amts_out[n_payouts] = payout_amt
                            n_payouts += 1
                            last_payout_day = t + 1
                            best_day_profit = 0.0
                            total_profit = 0.0
                    else:
                        payout_amt = available
                        total_withdrawn += payout_amt
                        balance -= payout_amt
                        payout_days_out[n_payouts] = t + 1
                        payout_amts_out[n_payouts] = payout_amt
                        n_payouts += 1
                        last_payout_day = t + 1
                        best_day_profit = 0.0
                        total_profit = 0.0
    return (0, n_payouts, total_withdrawn, balance, max_days, drawdown_locked)


@njit(cache=True, fastmath=True)
def _replay_master_eod_one(
    path_row: np.ndarray,
    max_days: int,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    starting_balance: float,
    max_loss_limit: float,
    initial_trail_balance: float,
    locked_floor: float,
    min_profit_days: int,
    min_profit_per_day: float,
    days_to_payout: int,
    tiers: np.ndarray,
    close_after: int,
    buffer: float,
    min_pay: float,
    consistency_pct: float,
    dll_cap: float,
    payout_days_out: np.ndarray,
    payout_amts_out: np.ndarray,
) -> Tuple[int, int, float, float, int, int, int]:
    """
    EOD master. Fills payout_days_out, payout_amts_out. Returns: (blown_wo, n_payouts, total_withdrawn, final_balance, days_simulated, drawdown_locked, days_to_drawdown_lock).
    """
    for k in range(_MAX_PAYOUTS):
        payout_days_out[k] = 0
        payout_amts_out[k] = 0.0
    balance = starting_balance
    peak = balance
    mll = max_loss_limit
    mll_floor = balance - mll
    above_trail = False
    total_profit = 0.0
    best_day_profit = 0.0
    last_payout_day = 0
    days_with_min_profit = 0
    n_payouts = 0
    total_withdrawn = 0.0
    drawdown_locked = 0
    days_to_dd_lock = 0
    n_tiers = tiers.shape[0]
    for t in range(max_days):
        d = path_row[t]
        day_start = balance
        start_idx = day_event_offset[d]
        end_idx = day_event_offset[d + 1]
        for e in range(start_idx, end_idx):
            val = event_vals[e]
            balance_at = day_start + val
            if dll_cap >= 0.0 and (day_start - balance_at) >= dll_cap:
                balance_at = day_start - dll_cap
                break
            if balance_at < mll_floor:
                blown_wo = 1 if n_payouts == 0 else 0
                return (blown_wo, n_payouts, total_withdrawn, balance_at, t + 1, drawdown_locked, days_to_dd_lock)
        balance = day_start + day_net[d]
        day_pnl = day_net[d]
        total_profit += day_pnl
        if day_pnl > best_day_profit:
            best_day_profit = day_pnl
        if day_pnl >= min_profit_per_day:
            days_with_min_profit += 1
        if balance > peak:
            peak = balance
        if not above_trail and balance >= initial_trail_balance:
            above_trail = True
            drawdown_locked = 1
            days_to_dd_lock = t + 1
        mll_floor = locked_floor if above_trail else max(mll_floor, peak - mll)
        num_payouts = n_payouts
        if num_payouts >= close_after:
            return (0, n_payouts, total_withdrawn, balance, t + 1, drawdown_locked, days_to_dd_lock)
        days_since_payout = (t + 1) - last_payout_day
        if balance < buffer or days_since_payout < days_to_payout:
            pass
        else:
            available = balance - buffer
            if available >= min_pay and days_with_min_profit >= min_profit_days:
                consistency_ok = total_profit <= 0 or consistency_pct >= 1.0 or best_day_profit <= total_profit * consistency_pct
                if consistency_ok:
                    max_for_this = tiers[num_payouts] if num_payouts < n_tiers else available
                    payout_amt = min(available, max_for_this)
                    if payout_amt >= min_pay:
                        total_withdrawn += payout_amt
                        balance -= payout_amt
                        payout_days_out[n_payouts] = t + 1
                        payout_amts_out[n_payouts] = payout_amt
                        n_payouts += 1
                        last_payout_day = t + 1
                        total_profit = 0.0
                        best_day_profit = 0.0
                        days_with_min_profit = 0
    return (0, n_payouts, total_withdrawn, balance, max_days, drawdown_locked, days_to_dd_lock)


@njit(cache=True, fastmath=True, parallel=True)
def _run_master_signatures_bulenox(
    path_indices: np.ndarray,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    starting_balance: float,
    trailing_drawdown: float,
    payout_threshold: float,
    locked_trailing_stop: float,
    min_payout: float,
    max_payout_first_3: float,
    consistency_rule_pct: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_sims = path_indices.shape[0]
    blown_wo = np.zeros(num_sims, dtype=np.int8)
    n_payouts = np.zeros(num_sims, dtype=np.int32)
    payout_days = np.zeros((num_sims, _MAX_PAYOUTS), dtype=np.int32)
    payout_amts = np.zeros((num_sims, _MAX_PAYOUTS), dtype=np.float64)
    total_withdrawn = np.zeros(num_sims, dtype=np.float64)
    final_balance = np.zeros(num_sims, dtype=np.float64)
    days_sim = np.zeros(num_sims, dtype=np.int32)
    dd_locked = np.zeros(num_sims, dtype=np.int8)
    for i in prange(num_sims):
        po_d = np.zeros(_MAX_PAYOUTS, dtype=np.int32)
        po_a = np.zeros(_MAX_PAYOUTS, dtype=np.float64)
        b, n, tw, fb, ds, dd = _replay_master_bulenox_one(
            path_indices[i], path_indices.shape[1], day_net, day_event_offset, event_vals,
            starting_balance, trailing_drawdown, payout_threshold, locked_trailing_stop,
            min_payout, max_payout_first_3, consistency_rule_pct, po_d, po_a,
        )
        blown_wo[i] = b
        n_payouts[i] = n
        total_withdrawn[i] = tw
        final_balance[i] = fb
        days_sim[i] = ds
        dd_locked[i] = dd
        for k in range(_MAX_PAYOUTS):
            payout_days[i, k] = po_d[k]
            payout_amts[i, k] = po_a[k]
    return blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_balance, days_sim, dd_locked


@njit(cache=True, fastmath=True, parallel=True)
def _run_master_signatures_eod(
    path_indices: np.ndarray,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    starting_balance: float,
    max_loss_limit: float,
    initial_trail_balance: float,
    locked_floor: float,
    min_profit_days: int,
    min_profit_per_day: float,
    days_to_payout: int,
    tiers: np.ndarray,
    close_after: int,
    buffer: float,
    min_pay: float,
    consistency_pct: float,
    dll_cap: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_sims = path_indices.shape[0]
    blown_wo = np.zeros(num_sims, dtype=np.int8)
    n_payouts = np.zeros(num_sims, dtype=np.int32)
    payout_days = np.zeros((num_sims, _MAX_PAYOUTS), dtype=np.int32)
    payout_amts = np.zeros((num_sims, _MAX_PAYOUTS), dtype=np.float64)
    total_withdrawn = np.zeros(num_sims, dtype=np.float64)
    final_balance = np.zeros(num_sims, dtype=np.float64)
    days_sim = np.zeros(num_sims, dtype=np.int32)
    dd_locked = np.zeros(num_sims, dtype=np.int8)
    days_to_dd_lock = np.zeros(num_sims, dtype=np.int32)
    for i in prange(num_sims):
        po_d = np.zeros(_MAX_PAYOUTS, dtype=np.int32)
        po_a = np.zeros(_MAX_PAYOUTS, dtype=np.float64)
        b, n, tw, fb, ds, dd, ddl = _replay_master_eod_one(
            path_indices[i], path_indices.shape[1], day_net, day_event_offset, event_vals,
            starting_balance, max_loss_limit, initial_trail_balance, locked_floor,
            min_profit_days, min_profit_per_day, days_to_payout, tiers, close_after,
            buffer, min_pay, consistency_pct, dll_cap, po_d, po_a,
        )
        blown_wo[i] = b
        n_payouts[i] = n
        total_withdrawn[i] = tw
        final_balance[i] = fb
        days_sim[i] = ds
        dd_locked[i] = dd
        days_to_dd_lock[i] = ddl
        for k in range(_MAX_PAYOUTS):
            payout_days[i, k] = po_d[k]
            payout_amts[i, k] = po_a[k]
    return blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_balance, days_sim, dd_locked, days_to_dd_lock


def run_monte_carlo_signatures_fast(
    qual_path_indices: np.ndarray,
    day_net: np.ndarray,
    day_event_offset: np.ndarray,
    event_vals: np.ndarray,
    event_is_close: np.ndarray,
    params_dict: dict,
    template_id: str,
    master_path_indices: Optional[np.ndarray] = None,
    master_day_net: Optional[np.ndarray] = None,
    master_day_event_offset: Optional[np.ndarray] = None,
    master_event_vals: Optional[np.ndarray] = None,
) -> Tuple[list, Optional[list]]:
    """
    Run signature-based MC using Numba (qual + optional master).
    If master_* are provided, runs master for passed accounts and returns (qual_results, master_results).
    Otherwise returns (qual_results, None). Results are lists of dicts for building QualificationResult / MasterAccountResult.
    """
    num_sims = qual_path_indices.shape[0]
    if template_id == "bulenox50k":
        passed, blown, timed_out, days_to_pass, days_to_blow, trades_to_pass, trades_to_blow, peak_dd, worst_dd, final_bal = _run_qual_signatures_bulenox(
            qual_path_indices, day_net, day_event_offset, event_vals, event_is_close,
            params_dict["starting_balance"], params_dict["profit_target"], params_dict["trailing_drawdown"],
        )
    else:
        dll = params_dict.get("dll_cap", -1.0)
        if dll is None:
            dll = -1.0
        passed, blown, timed_out, days_to_pass, days_to_blow, trades_to_pass, trades_to_blow, peak_dd, worst_dd, final_bal = _run_qual_signatures_eod(
            qual_path_indices, day_net, day_event_offset, event_vals, event_is_close,
            params_dict["starting_balance"], params_dict["profit_target"],
            params_dict.get("max_loss_limit", 2000.0), float(dll),
        )
    qual_results = []
    for i in range(num_sims):
        qual_results.append({
            "passed": bool(passed[i]),
            "blown": bool(blown[i]),
            "timed_out": bool(timed_out[i]),
            "days_to_pass": int(days_to_pass[i]) if passed[i] else None,
            "days_to_blow": int(days_to_blow[i]) if blown[i] else None,
            "trades_to_pass": int(trades_to_pass[i]) if passed[i] else None,
            "trades_to_blow": int(trades_to_blow[i]) if blown[i] else None,
            "peak_drawdown": float(peak_dd[i]),
            "worst_drawdown_survived": float(worst_dd[i]),
            "final_balance": float(final_bal[i]),
            "balance_history": [],
            "balance_by_trade": [],
        })
    n_passed = int(np.sum(passed))
    if n_passed == 0 or master_path_indices is None or master_day_net is None:
        return qual_results, None

    # Run master (same template, master arrays)
    if template_id == "bulenox50k":
        blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_bal, days_sim, dd_locked = _run_master_signatures_bulenox(
            master_path_indices, master_day_net, master_day_event_offset, master_event_vals,
            params_dict["starting_balance"], params_dict["trailing_drawdown"], params_dict["payout_threshold"],
            params_dict["locked_trailing_stop"], params_dict["min_payout"], params_dict["max_payout_first_3"],
            params_dict["consistency_rule_pct"],
        )
        master_results = []
        for i in range(n_passed):
            n = int(n_payouts[i])
            payouts = []
            cum = 0.0
            bal = params_dict["starting_balance"]
            for j in range(n):
                cum += payout_amts[i, j]
                bal -= payout_amts[i, j]
                payouts.append({
                    "payout_number": j + 1,
                    "day": int(payout_days[i, j]),
                    "amount": float(payout_amts[i, j]),
                    "cumulative_withdrawn": cum,
                    "balance_after": bal,
                })
            master_results.append({
                "blown_without_payout": bool(blown_wo[i]),
                "drawdown_locked": bool(dd_locked[i]),
                "days_to_drawdown_lock": None,
                "days_simulated": int(days_sim[i]),
                "payouts": payouts,
                "consistency_blocks": [],
                "final_balance": float(final_bal[i]),
                "balance_history": [],
            })
    else:
        dll = params_dict.get("dll_cap", -1.0)
        if dll is None:
            dll = -1.0
        tiers = np.array(params_dict.get("max_payout_tiers") or [1500.0, 1500.0, 2000.0, 2500.0, 2500.0, 3000.0], dtype=np.float64)
        blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_bal, days_sim, dd_locked, days_to_dd_lock = _run_master_signatures_eod(
            master_path_indices, master_day_net, master_day_event_offset, master_event_vals,
            params_dict["starting_balance"], params_dict.get("max_loss_limit", 2000.0),
            params_dict.get("initial_trail_balance", 52100.0), params_dict.get("locked_trailing_stop", 50100.0),
            params_dict.get("min_profit_days", 5), params_dict.get("min_profit_per_day", 250.0),
            params_dict.get("days_to_payout", 5), tiers, params_dict.get("close_after_payout_number", 6),
            params_dict.get("payout_threshold", 52600.0), params_dict.get("min_payout", 500.0),
            params_dict.get("consistency_rule_pct", 0.50), float(dll),
        )
        master_results = []
        for i in range(n_passed):
            n = int(n_payouts[i])
            payouts = []
            cum = 0.0
            bal = params_dict["starting_balance"]
            for j in range(n):
                cum += payout_amts[i, j]
                bal -= payout_amts[i, j]
                payouts.append({
                    "payout_number": j + 1,
                    "day": int(payout_days[i, j]),
                    "amount": float(payout_amts[i, j]),
                    "cumulative_withdrawn": cum,
                    "balance_after": bal,
                })
            master_results.append({
                "blown_without_payout": bool(blown_wo[i]),
                "drawdown_locked": bool(dd_locked[i]),
                "days_to_drawdown_lock": int(days_to_dd_lock[i]) if dd_locked[i] else None,
                "days_simulated": int(days_sim[i]),
                "payouts": payouts,
                "consistency_blocks": [],
                "final_balance": float(final_bal[i]),
                "balance_history": [],
            })
    return qual_results, master_results


def run_master_signatures_fast(
    master_path_indices: np.ndarray,
    master_day_net: np.ndarray,
    master_day_event_offset: np.ndarray,
    master_event_vals: np.ndarray,
    params_dict: dict,
    template_id: str,
) -> list:
    """
    Run only the master-account phase (Numba). Returns list of master result dicts.
    """
    n_passed = master_path_indices.shape[0]
    if n_passed == 0:
        return []
    if template_id == "bulenox50k":
        blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_bal, days_sim, dd_locked = _run_master_signatures_bulenox(
            master_path_indices, master_day_net, master_day_event_offset, master_event_vals,
            params_dict["starting_balance"], params_dict["trailing_drawdown"], params_dict["payout_threshold"],
            params_dict["locked_trailing_stop"], params_dict["min_payout"], params_dict["max_payout_first_3"],
            params_dict["consistency_rule_pct"],
        )
        master_results = []
        for i in range(n_passed):
            n = int(n_payouts[i])
            payouts = []
            cum = 0.0
            bal = params_dict["starting_balance"]
            for j in range(n):
                cum += payout_amts[i, j]
                bal -= payout_amts[i, j]
                payouts.append({
                    "payout_number": j + 1,
                    "day": int(payout_days[i, j]),
                    "amount": float(payout_amts[i, j]),
                    "cumulative_withdrawn": cum,
                    "balance_after": bal,
                })
            master_results.append({
                "blown_without_payout": bool(blown_wo[i]),
                "drawdown_locked": bool(dd_locked[i]),
                "days_to_drawdown_lock": None,
                "days_simulated": int(days_sim[i]),
                "payouts": payouts,
                "consistency_blocks": [],
                "final_balance": float(final_bal[i]),
                "balance_history": [],
            })
        return master_results
    dll = params_dict.get("dll_cap", -1.0)
    if dll is None:
        dll = -1.0
    tiers = np.array(params_dict.get("max_payout_tiers") or [1500.0, 1500.0, 2000.0, 2500.0, 2500.0, 3000.0], dtype=np.float64)
    blown_wo, n_payouts, payout_days, payout_amts, total_withdrawn, final_bal, days_sim, dd_locked, days_to_dd_lock = _run_master_signatures_eod(
        master_path_indices, master_day_net, master_day_event_offset, master_event_vals,
        params_dict["starting_balance"], params_dict.get("max_loss_limit", 2000.0),
        params_dict.get("initial_trail_balance", 52100.0), params_dict.get("locked_trailing_stop", 50100.0),
        params_dict.get("min_profit_days", 5), params_dict.get("min_profit_per_day", 250.0),
        params_dict.get("days_to_payout", 5), tiers, params_dict.get("close_after_payout_number", 6),
        params_dict.get("payout_threshold", 52600.0), params_dict.get("min_payout", 500.0),
        params_dict.get("consistency_rule_pct", 0.50), float(dll),
    )
    master_results = []
    for i in range(n_passed):
        n = int(n_payouts[i])
        payouts = []
        cum = 0.0
        bal = params_dict["starting_balance"]
        for j in range(n):
            cum += payout_amts[i, j]
            bal -= payout_amts[i, j]
            payouts.append({
                "payout_number": j + 1,
                "day": int(payout_days[i, j]),
                "amount": float(payout_amts[i, j]),
                "cumulative_withdrawn": cum,
                "balance_after": bal,
            })
        master_results.append({
            "blown_without_payout": bool(blown_wo[i]),
            "drawdown_locked": bool(dd_locked[i]),
            "days_to_drawdown_lock": int(days_to_dd_lock[i]) if dd_locked[i] else None,
            "days_simulated": int(days_sim[i]),
            "payouts": payouts,
            "consistency_blocks": [],
            "final_balance": float(final_bal[i]),
            "balance_history": [],
        })
    return master_results
