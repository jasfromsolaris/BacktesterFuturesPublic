"""
Numba JIT-compiled Monte Carlo simulation for prop firm evaluation.

Provides 10-50x speedup over Python implementation when used for optimizer
objectives. Uses parallel execution (prange) for additional speedup.
"""
import numpy as np
from numba import njit, prange
from typing import Dict, Optional, Tuple

# Type-compatible constants
_INT32 = np.int32
_FLOAT64 = np.float64


@njit(cache=True, fastmath=True)
def _simulate_qualification_one(
    daily_pnl_arr: np.ndarray,
    n_days: int,
    starting_balance: float,
    trailing_drawdown: float,
    profit_target: float,
    seed: int,
) -> Tuple[int, int, int, int, float, float, float]:
    """
    Simulate one qualification attempt (Bulenox-style).
    Uses all-time-peak trailing stop so blown = balance <= (peak - trailing_drawdown).
    Returns: (passed, blown, timed_out, days_to_pass_or_blow, peak_dd, worst_dd_survived, final_balance)
    """
    if len(daily_pnl_arr) == 0:
        return (0, 0, 1, 0, 0.0, 0.0, starting_balance)

    np.random.seed(seed)
    balance = starting_balance
    peak_balance = balance
    target_balance = starting_balance + profit_target
    worst_dd_survived = 0.0

    for day in range(1, n_days + 1):
        idx = np.random.randint(0, len(daily_pnl_arr))
        day_pnl = daily_pnl_arr[idx]
        balance += day_pnl

        if balance > peak_balance:
            peak_balance = balance

        # Trailing drawdown from all-time peak (same as Python Bulenox sim)
        trailing_stop = peak_balance - trailing_drawdown
        if balance <= trailing_stop:
            return (0, 1, 0, day, peak_balance - balance, worst_dd_survived, balance)

        if balance >= target_balance:
            return (1, 0, 0, day, peak_balance - balance, worst_dd_survived, balance)

        dd = peak_balance - balance
        if dd > worst_dd_survived:
            worst_dd_survived = dd

    return (0, 0, 1, n_days, peak_balance - balance, worst_dd_survived, balance)


@njit(cache=True, fastmath=True, parallel=True)
def _run_qualification_parallel(
    daily_pnl_arr: np.ndarray,
    n_sims: int,
    max_qual_days: int,
    starting_balance: float,
    trailing_drawdown: float,
    profit_target: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run qualification simulations in parallel.
    Returns: (passed_arr, blown_arr, days_arr, peak_dd_arr, final_balance_arr)
    """
    passed = np.zeros(n_sims, dtype=np.int8)
    blown = np.zeros(n_sims, dtype=np.int8)
    days_result = np.zeros(n_sims, dtype=np.int32)
    peak_dd = np.zeros(n_sims, dtype=np.float64)
    final_balance = np.zeros(n_sims, dtype=np.float64)

    for i in prange(n_sims):
        p, b, _, d, pd, _, fb = _simulate_qualification_one(
            daily_pnl_arr, max_qual_days,
            starting_balance, trailing_drawdown, profit_target,
            i,
        )
        passed[i] = p
        blown[i] = b
        days_result[i] = d
        peak_dd[i] = pd
        final_balance[i] = fb

    return passed, blown, days_result, peak_dd, final_balance


@njit(cache=True, fastmath=True)
def _simulate_master_one(
    daily_pnl_arr: np.ndarray,
    max_days: int,
    starting_balance: float,
    trailing_drawdown: float,
    payout_threshold: float,
    locked_trailing_stop: float,
    min_payout: float,
    max_payout_first_3: float,
    consistency_rule_pct: float,
    pass_fee: float,
    seed: int,
) -> Tuple[int, int, float, int, int, float, int, int]:
    """
    Simulate one master account (simplified for optimizer metrics).
    Returns: (blown_without_payout, n_payouts, first_payout_amt, first_payout_day, fourth_payout_day, total_withdrawn, days_simulated, drawdown_locked)
    """
    if len(daily_pnl_arr) == 0:
        return (0, 0, 0.0, 0, 0.0, 0, 0)

    np.random.seed(seed)
    balance = starting_balance
    peak_balance = balance
    trailing_locked = False
    total_profit = 0.0
    best_day_profit = 0.0
    last_payout_day = 0
    first_payout_day = 0
    fourth_payout_day = 0
    n_payouts = 0
    first_payout_amt = 0.0
    total_withdrawn = 0.0
    drawdown_locked = 0

    for day in range(1, max_days + 1):
        balance_start = balance
        idx = np.random.randint(0, len(daily_pnl_arr))
        day_pnl = daily_pnl_arr[idx]
        balance += day_pnl
        total_profit += day_pnl

        if day_pnl > best_day_profit:
            best_day_profit = day_pnl

        if balance > peak_balance:
            peak_balance = balance
            if not trailing_locked and balance >= payout_threshold:
                trailing_locked = True
                drawdown_locked = 1

        # Intraday trailing before lock; fixed floor after lock
        if trailing_locked:
            trailing_stop = locked_trailing_stop
        else:
            day_high = max(balance_start, balance)
            trailing_stop = day_high - trailing_drawdown

        if balance <= trailing_stop:
            blown_wo = 1 if n_payouts == 0 else 0
            return (blown_wo, n_payouts, first_payout_amt, first_payout_day, fourth_payout_day, total_withdrawn, day, drawdown_locked)

        # Consistency check (skip when 100% = no restriction)
        max_allowed = total_profit * consistency_rule_pct
        consistency_block = total_profit > 0 and consistency_rule_pct < 1.0 and best_day_profit > max_allowed

        days_since_payout = day - last_payout_day
        if days_since_payout >= 10 and balance > payout_threshold and not consistency_block:
            available = balance - payout_threshold
            if available >= min_payout:
                if n_payouts < 3:
                    payout_amt = min(available, max_payout_first_3)
                    if payout_amt < min_payout:
                        pass  # skip this payout
                    else:
                        total_withdrawn += payout_amt
                        balance -= payout_amt
                        n_payouts += 1
                        if n_payouts == 1:
                            first_payout_amt = payout_amt
                            first_payout_day = day
                        if n_payouts == 4:
                            fourth_payout_day = day
                        last_payout_day = day
                        best_day_profit = 0.0
                        total_profit = 0.0
                else:
                    payout_amt = available
                    total_withdrawn += payout_amt
                    balance -= payout_amt
                    n_payouts += 1
                    if n_payouts == 1:
                        first_payout_day = day
                    if n_payouts == 4:
                        fourth_payout_day = day
                    last_payout_day = day
                    best_day_profit = 0.0
                    total_profit = 0.0

    return (0, n_payouts, first_payout_amt, first_payout_day, fourth_payout_day, total_withdrawn, max_days, drawdown_locked)


@njit(cache=True, fastmath=True, parallel=True)
def _run_master_parallel(
    daily_pnl_arr: np.ndarray,
    n_accounts: int,
    max_days: int,
    starting_balance: float,
    trailing_drawdown: float,
    payout_threshold: float,
    locked_trailing_stop: float,
    min_payout: float,
    max_payout_first_3: float,
    consistency_rule_pct: float,
    pass_fee: float,
    seed_offset: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run master account simulations in parallel."""
    blown_wo = np.zeros(n_accounts, dtype=np.int8)
    n_payouts_arr = np.zeros(n_accounts, dtype=np.int32)
    first_payout = np.zeros(n_accounts, dtype=np.float64)
    first_payout_day = np.zeros(n_accounts, dtype=np.int32)
    fourth_payout_day = np.zeros(n_accounts, dtype=np.int32)
    total_withdrawn = np.zeros(n_accounts, dtype=np.float64)
    days_sim = np.zeros(n_accounts, dtype=np.int32)
    dd_locked = np.zeros(n_accounts, dtype=np.int8)

    for i in prange(n_accounts):
        b, n, f, fpd, f4pd, t, d, dd = _simulate_master_one(
            daily_pnl_arr, max_days, starting_balance, trailing_drawdown,
            payout_threshold, locked_trailing_stop, min_payout, max_payout_first_3,
            consistency_rule_pct, pass_fee, seed_offset + i,
        )
        blown_wo[i] = b
        n_payouts_arr[i] = n
        first_payout[i] = f
        first_payout_day[i] = fpd
        fourth_payout_day[i] = f4pd
        total_withdrawn[i] = t
        days_sim[i] = d
        dd_locked[i] = dd

    return blown_wo, n_payouts_arr, first_payout, first_payout_day, fourth_payout_day, total_withdrawn, days_sim, dd_locked


def run_monte_carlo_fast(
    daily_pnl: Dict[str, float],
    num_simulations: int,
    max_qualification_days: int,
    master_account_sim_length_days: int,
    starting_balance: float,
    trailing_drawdown: float,
    profit_target: float,
    payout_threshold: float,
    locked_trailing_stop: float,
    min_payout: float,
    max_payout_first_3: float,
    consistency_rule_pct: float,
    eval_cost: float,
    pass_fee: float,
    funded_daily_pnl: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Fast Numba-based Monte Carlo. Returns dict with optimizer metrics only.
    Use this for optimizer scoring; use full run_monte_carlo_from_daily_pnl for UI.
    """
    if not daily_pnl:
        return {}

    pnl_arr = np.array(list(daily_pnl.values()), dtype=np.float64)
    if funded_daily_pnl:
        funded_arr = np.array(list(funded_daily_pnl.values()), dtype=np.float64)
    else:
        funded_arr = pnl_arr

    # Qualification phase
    passed, blown, days_pass, peak_dd, final_bal = _run_qualification_parallel(
        pnl_arr, num_simulations, max_qualification_days,
        starting_balance, trailing_drawdown, profit_target,
    )

    n_passed = int(np.sum(passed))
    n_blown = int(np.sum(blown))

    # Master phase (only for those who passed)
    if n_passed > 0:
        blown_wo, n_payouts, first_payout, first_payout_day, fourth_payout_day, total_wd, days_sim, dd_locked = _run_master_parallel(
            funded_arr, n_passed, master_account_sim_length_days,
            starting_balance, trailing_drawdown, payout_threshold, locked_trailing_stop,
            min_payout, max_payout_first_3, consistency_rule_pct, pass_fee,
            num_simulations,  # seed offset
        )
    else:
        blown_wo = np.zeros(0)
        n_payouts = np.zeros(0)
        first_payout = np.zeros(0)
        first_payout_day = np.zeros(0)
        fourth_payout_day = np.zeros(0)
        total_wd = np.zeros(0)
        dd_locked = np.zeros(0)

    # Aggregate
    pass_rate = n_passed / num_simulations * 100
    blow_rate = n_blown / num_simulations * 100

    passed_mask = passed.astype(bool)
    avg_days = float(np.mean(days_pass[passed_mask])) if n_passed > 0 else 0

    # Master stats (per passed account)
    pct_with_payout = (np.sum(n_payouts > 0) / n_passed * 100) if n_passed > 0 else 0
    pct_with_4_payouts = (np.sum(n_payouts >= 4) / n_passed * 100) if n_passed > 0 else 0
    avg_first = float(np.mean(first_payout[n_payouts > 0])) if np.any(n_payouts > 0) else 0
    avg_days_to_1_payout = float(np.mean(first_payout_day[n_payouts > 0])) if np.any(n_payouts > 0) else 0
    avg_days_to_4_payout = float(np.mean(fourth_payout_day[n_payouts >= 4])) if np.any(n_payouts >= 4) else 0
    avg_gross = float(np.mean(total_wd)) if n_passed > 0 else 0
    avg_net = float(np.mean(total_wd - pass_fee)) if n_passed > 0 else 0
    survival_rate = 100 - (np.sum(blown_wo) / n_passed * 100) if n_passed > 0 else 0
    dd_lock_rate = float(np.mean(dd_locked) * 100) if n_passed > 0 else 0

    cost_to_fund = eval_cost / (pass_rate / 100) if pass_rate > 0 else float('inf')
    ctf = eval_cost / (pass_rate / 100) if pass_rate > 0 else eval_cost + pass_fee
    cost_to_fund_with_fee = ctf + pass_fee
    cost_per_payout = cost_to_fund_with_fee / (pct_with_payout / 100) if pct_with_payout > 0 else 9999
    # First payout ROI = avg first payout amount - cost to first payout
    first_roi = avg_first - cost_per_payout if (avg_first > 0 and cost_per_payout != 9999) else 0
    cost_efficiency = cost_per_payout / (pct_with_payout / 100) if pct_with_payout > 0 else 9999
    blow_wo = np.sum(blown_wo) / n_passed * 100 if n_passed > 0 else 0

    # Return structure compatible with SimulationResults (qualification, payouts, master_survival)
    return {
        "qualification": {
            "pass_rate": pass_rate,
            "blow_rate": blow_rate,
            "avg_days_to_pass": avg_days,
        },
        "payouts": {
            "pct_accounts_with_1_payouts": pct_with_payout,
            "pct_accounts_with_4_payouts": pct_with_4_payouts,
            "avg_amount_1_payout": avg_first,
            "avg_days_to_1_payout": avg_days_to_1_payout,
            "avg_days_to_4_payout": avg_days_to_4_payout,
            "total_avg_gross_payouts": avg_gross,
            "total_avg_net_to_trader": avg_net,
            "first_payout_roi": first_roi,
            "cost_to_first_payout": cost_per_payout,
        },
        "master_survival": {
            "survival_rate": survival_rate,
            "drawdown_lock_rate": dd_lock_rate,
            "blow_rate_without_payout": blow_wo,
        },
        "cost_efficiency": cost_efficiency,
    }
