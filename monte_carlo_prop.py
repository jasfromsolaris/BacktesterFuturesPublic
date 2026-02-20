"""
Monte Carlo Simulation for Bulenox 50K Prop Firm Account

Simulates qualification and master account phases based on backtest trade data.
"""
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from collections import defaultdict


@dataclass
class PropFirmParams:
    """Parameters for prop firm simulation."""
    num_simulations: int = 10000
    max_qualification_days: int = 30
    master_account_sim_length_days: int = 365
    eval_cost: float = 40.0
    pass_fee: float = 150.0
    starting_balance: float = 50000.0
    trailing_drawdown: float = 2500.0  # 5% of 50k
    profit_target: float = 3000.0  # 6% of 50k
    payout_threshold: float = 52600.0  # Balance needed to take payout (starting + $2,600)
    locked_trailing_stop: float = 50100.0  # Where trailing locks permanently after hitting payout threshold
    min_payout: float = 1000.0  # Minimum payout amount
    max_payout_first_3: float = 1500.0  # Maximum for first 3 payouts
    consistency_rule_pct: float = 0.40  # 40% max from single day
    max_simulation_days: Optional[int] = None  # Filter for long-lived accounts


@dataclass
class QualificationResult:
    """Result of a single qualification attempt."""
    passed: bool = False
    blown: bool = False
    timed_out: bool = False
    days_to_pass: Optional[int] = None
    days_to_blow: Optional[int] = None
    peak_drawdown: float = 0.0
    worst_drawdown_survived: float = 0.0
    final_balance: float = 0.0
    balance_history: List[float] = field(default_factory=list)  # Daily balance for visualization


@dataclass
class MasterAccountResult:
    """Result of a master account simulation."""
    blown_without_payout: bool = False
    drawdown_locked: bool = False
    days_to_drawdown_lock: Optional[int] = None
    days_simulated: int = 0
    payouts: List[Dict] = field(default_factory=list)  # List of payout dicts with day, amount, etc.
    consistency_blocks: List[Dict] = field(default_factory=list)  # List of consistency rule blocks
    final_balance: float = 0.0
    balance_history: List[float] = field(default_factory=list)  # Daily balance for visualization


@dataclass
class SimulationResults:
    """Aggregated results from all simulations."""
    qualification: Dict = field(default_factory=dict)
    eval_curves: List[Dict] = field(default_factory=list)  # Top 25 qualification/eval equity curves
    breakeven_roi: Dict = field(default_factory=dict)
    master_survival: Dict = field(default_factory=dict)
    payouts: Dict = field(default_factory=dict)
    payout_smoothness: Dict = field(default_factory=dict)
    success_stories: List[Dict] = field(default_factory=list)  # Top 25 success stories for visualization


def aggregate_daily_pnl(trades: List) -> Dict[str, float]:
    """
    Aggregate trades into daily PnL.
    
    Args:
        trades: List of CompletedTrade objects with exit_time and total_pnl
    
    Returns:
        Dict mapping date string (YYYY-MM-DD) to total PnL for that day
    """
    daily = defaultdict(float)
    for trade in trades:
        if trade.exit_time:
            date_str = trade.exit_time.strftime("%Y-%m-%d")
            daily[date_str] += trade.total_pnl
    return dict(daily)


def simulate_qualification(
    daily_pnl: Dict[str, float],
    params: PropFirmParams,
    random_seed: Optional[int] = None
) -> QualificationResult:
    """
    Simulate a single qualification attempt.
    
    Rules:
    - Start with starting_balance
    - Trailing drawdown: balance can't drop below (peak_balance - trailing_drawdown)
    - Profit target: must reach starting_balance + profit_target
    - Max days: max_qualification_days
    """
    if random_seed is not None:
        random.seed(random_seed)
    
    result = QualificationResult()
    balance = params.starting_balance
    peak_balance = balance
    trailing_stop = balance - params.trailing_drawdown
    
    # Get list of daily PnLs (randomly sample with replacement)
    daily_pnl_list = list(daily_pnl.values())
    if not daily_pnl_list:
        result.timed_out = True
        return result
    
    target_balance = params.starting_balance + params.profit_target
    
    # Record starting balance so chart "Trading Day 0" shows $50k
    result.balance_history.append(balance)
    
    for day in range(1, params.max_qualification_days + 1):
        # Sample a random day's PnL
        day_pnl = random.choice(daily_pnl_list)
        balance += day_pnl
        
        # Track balance history for visualization
        result.balance_history.append(balance)
        
        # Update peak and trailing stop
        if balance > peak_balance:
            peak_balance = balance
            trailing_stop = peak_balance - params.trailing_drawdown
        
        # Check trailing drawdown violation
        if balance < trailing_stop:
            result.blown = True
            result.days_to_blow = day
            result.final_balance = balance
            result.peak_drawdown = peak_balance - balance
            return result
        
        # Check profit target
        if balance >= target_balance:
            result.passed = True
            result.days_to_pass = day
            result.final_balance = balance
            result.peak_drawdown = peak_balance - balance
            return result
        
        # Track worst drawdown survived
        drawdown = peak_balance - balance
        if drawdown > result.worst_drawdown_survived:
            result.worst_drawdown_survived = drawdown
    
    # Timed out
    result.timed_out = True
    result.final_balance = balance
    result.peak_drawdown = peak_balance - balance
    return result


def simulate_master_account(
    daily_pnl: Dict[str, float],
    params: PropFirmParams,
    random_seed: Optional[int] = None
) -> MasterAccountResult:
    """
    Simulate a master account after passing qualification.
    
    Bulenox Rules (50K Account, Option 1):
    - Start with $50,000
    - Trailing drawdown: $2,500 (follows balance until it locks)
    - Once balance reaches $52,600, trailing stop LOCKS at $50,100 permanently
    - Payouts only when balance > $52,600
    - First 3 payouts: min $1,000, max $1,500
    - After 3rd payout: min $1,000, no maximum
    - Consistency rule: no single day > 30% of total profit since last payout
    - Account blown if balance <= trailing stop at any time
    """
    if random_seed is not None:
        random.seed(random_seed)
    
    result = MasterAccountResult()
    balance = params.starting_balance  # $50,000
    peak_balance = balance
    trailing_stop = balance - params.trailing_drawdown  # $47,500 initially
    trailing_locked = False
    
    # Get list of daily PnLs
    daily_pnl_list = list(daily_pnl.values())
    if not daily_pnl_list:
        return result
    
    total_profit = 0.0  # Profit since last payout (for consistency rule)
    total_withdrawn = 0.0
    last_payout_day = 0
    consistency_block_active = False
    consistency_block_start_day = None
    
    # Track best day profit for consistency rule (since last payout)
    best_day_profit = 0.0
    
    max_days = params.max_simulation_days or params.master_account_sim_length_days
    
    # Record starting balance so chart day 0 shows starting equity
    result.balance_history.append(balance)
    
    for day in range(1, max_days + 1):
        # Sample a random day's PnL
        day_pnl = random.choice(daily_pnl_list)
        balance += day_pnl
        total_profit += day_pnl
        
        # Track balance history for visualization
        result.balance_history.append(balance)
        
        # Track best day
        if day_pnl > best_day_profit:
            best_day_profit = day_pnl
        
        # Update peak and trailing stop (only if not locked)
        if balance > peak_balance:
            peak_balance = balance
            if not trailing_locked:
                trailing_stop = peak_balance - params.trailing_drawdown
                
                # Check if we hit the lock threshold ($52,600)
                if balance >= params.payout_threshold:
                    trailing_locked = True
                    trailing_stop = params.locked_trailing_stop  # $50,100
        
        # Check trailing drawdown violation (balance <= trailing stop)
        if balance <= trailing_stop:
            if len(result.payouts) == 0:
                result.blown_without_payout = True
            result.days_simulated = day
            result.final_balance = balance
            return result
        
        # Check consistency rule
        if total_profit > 0:
            max_allowed_from_best_day = total_profit * params.consistency_rule_pct
            if best_day_profit > max_allowed_from_best_day:
                if not consistency_block_active:
                    consistency_block_active = True
                    consistency_block_start_day = day
                    result.consistency_blocks.append({
                        "start_day": day,
                        "best_day_profit": best_day_profit,
                        "total_profit": total_profit,
                        "max_allowed": max_allowed_from_best_day,
                    })
            else:
                if consistency_block_active:
                    # Block resolved
                    result.consistency_blocks[-1]["end_day"] = day
                    result.consistency_blocks[-1]["days_blocked"] = day - consistency_block_start_day
                    consistency_block_active = False
        
        # Check for payout (every 10 days, starting from day 10)
        days_since_payout = day - last_payout_day
        if days_since_payout >= 10:
            # Can only take payout if balance > $52,600
            if balance > params.payout_threshold:
                # Available profit = how much above $52,600
                available_profit = balance - params.payout_threshold
                
                # Must have at least $1,000 available to be eligible
                if available_profit >= params.min_payout:
                    # Determine payout amount based on number of payouts
                    if len(result.payouts) < 3:
                        # First 3 payouts: between $1,000 and $1,500
                        payout_amount = min(available_profit, params.max_payout_first_3)
                        
                        # Ensure minimum
                        if payout_amount < params.min_payout:
                            continue  # Not enough for minimum payout
                    else:
                        # After 3rd payout: take all available (no maximum)
                        payout_amount = available_profit
                    
                    # Check consistency rule for payout
                    if total_profit > 0:
                        max_allowed_from_best_day = total_profit * params.consistency_rule_pct
                        if best_day_profit > max_allowed_from_best_day:
                            # Payout delayed due to consistency
                            continue
                    
                    # Execute payout
                    total_withdrawn += payout_amount
                    balance -= payout_amount
                    # Balance should now be back at payout_threshold ($52,600) or close to it
                    
                    # Reset best day after payout (fresh start for consistency rule)
                    best_day_profit = 0.0
                    # Reset total_profit tracking for consistency rule (fresh start after payout)
                    total_profit = 0.0
                    
                    result.payouts.append({
                        "payout_number": len(result.payouts) + 1,
                        "day": day,
                        "amount": payout_amount,
                        "cumulative_withdrawn": total_withdrawn,
                        "balance_after": balance,
                    })
                    
                    last_payout_day = day
                    
                    # Reset consistency block if active
                    if consistency_block_active:
                        result.consistency_blocks[-1]["end_day"] = day
                        result.consistency_blocks[-1]["days_blocked"] = day - consistency_block_start_day
                        consistency_block_active = False
    
    result.days_simulated = max_days
    result.final_balance = balance
    
    # Close any open consistency blocks
    if consistency_block_active:
        result.consistency_blocks[-1]["end_day"] = max_days
        result.consistency_blocks[-1]["days_blocked"] = max_days - consistency_block_start_day
    
    return result


def run_monte_carlo(
    trades: List,
    params: PropFirmParams
) -> SimulationResults:
    """
    Run Monte Carlo simulation for prop firm account.
    
    Args:
        trades: List of CompletedTrade objects from backtest
        params: PropFirmParams configuration
    
    Returns:
        SimulationResults with aggregated statistics
    """
    # Aggregate trades into daily PnL
    daily_pnl = aggregate_daily_pnl(trades)
    return run_monte_carlo_from_daily_pnl(daily_pnl, params)


def run_monte_carlo_from_daily_pnl_fast(
    daily_pnl: Dict[str, float],
    params: PropFirmParams,
    funded_daily_pnl: Optional[Dict[str, float]] = None
) -> Optional[SimulationResults]:
    """
    Fast Numba path for optimizer (metrics only, no curves).
    Returns SimulationResults-like object or None if Numba unavailable.
    """
    try:
        from monte_carlo_numba import run_monte_carlo_fast
        fast = run_monte_carlo_fast(
            daily_pnl, params.num_simulations, params.max_qualification_days,
            params.master_account_sim_length_days or 365, params.starting_balance,
            params.trailing_drawdown, params.profit_target, params.payout_threshold,
            params.locked_trailing_stop, params.min_payout, params.max_payout_first_3,
            params.consistency_rule_pct, params.eval_cost, params.pass_fee,
            funded_daily_pnl,
        )
        out = SimulationResults()
        out.qualification = fast["qualification"]
        out.payouts = fast["payouts"]
        out.master_survival = fast["master_survival"]
        return out
    except (ImportError, Exception):
        return None


def run_monte_carlo_from_daily_pnl(
    daily_pnl: Dict[str, float],
    params: PropFirmParams,
    funded_daily_pnl: Optional[Dict[str, float]] = None
) -> SimulationResults:
    """
    Run Monte Carlo simulation using pre-computed daily PnL data.
    
    Supports using different trade data for the eval (qualification) phase
    vs the funded (master account) phase. If funded_daily_pnl is not provided,
    the same daily_pnl is used for both phases.
    
    Args:
        daily_pnl: Dict mapping date (YYYY-MM-DD) to PnL — used for qualification phase
        params: PropFirmParams configuration
        funded_daily_pnl: Optional separate daily PnL for the master account phase.
                          If None, daily_pnl is used for both phases.
    
    Returns:
        SimulationResults with aggregated statistics
    """
    if not daily_pnl:
        return SimulationResults()
    
    # Use separate funded PnL if provided, otherwise same as eval
    master_pnl = funded_daily_pnl if funded_daily_pnl else daily_pnl
    
    # Run qualification simulations (using eval trades)
    qual_results = []
    for i in range(params.num_simulations):
        result = simulate_qualification(daily_pnl, params, random_seed=i)
        qual_results.append(result)
    
    # Run master account simulations (using funded trades)
    passed_count = sum(1 for r in qual_results if r.passed)
    master_results = []
    for i in range(passed_count):
        result = simulate_master_account(master_pnl, params, random_seed=params.num_simulations + i)
        master_results.append(result)
    
    # Calculate statistics
    return calculate_statistics(qual_results, master_results, params)


def calculate_statistics(
    qual_results: List[QualificationResult],
    master_results: List[MasterAccountResult],
    params: PropFirmParams
) -> SimulationResults:
    """Calculate all aggregated statistics from simulation results."""
    results = SimulationResults()
    
    # ── Section 1: Qualification Stats ──
    passed = [r for r in qual_results if r.passed]
    blown = [r for r in qual_results if r.blown]
    timed_out = [r for r in qual_results if r.timed_out]
    
    results.qualification = {
        "pass_rate": len(passed) / len(qual_results) * 100 if qual_results else 0,
        "blow_rate": len(blown) / len(qual_results) * 100 if qual_results else 0,
        "timeout_rate": len(timed_out) / len(qual_results) * 100 if qual_results else 0,
        "avg_days_to_pass": sum(r.days_to_pass for r in passed) / len(passed) if passed else 0,
        "median_days_to_pass": sorted([r.days_to_pass for r in passed])[len(passed)//2] if passed else 0,
        "days_to_pass_distribution": _calculate_distribution([r.days_to_pass for r in passed if r.days_to_pass]),
        "avg_peak_drawdown_during_eval": sum(r.peak_drawdown for r in qual_results) / len(qual_results) if qual_results else 0,
        "worst_drawdown_survived": max((r.worst_drawdown_survived for r in qual_results), default=0),
    }
    
    # ── Section 1.5: Eval Equity Curves (All attempts) ──
    # Separate by outcome
    results.eval_curves = {
        "passed": [],
        "blown": [],
        "timed_out": [],
        "profit_target": params.profit_target,
        "starting_balance": params.starting_balance,
        "trailing_drawdown": params.trailing_drawdown,
        "max_days": params.max_qualification_days,
        "max_days_reached": 0,
    }
    
    # Limit to reasonable number for visualization (e.g., 500 each category)
    max_per_category = 500
    max_length = 0
    
    for result in passed[:max_per_category]:
        results.eval_curves["passed"].append(result.balance_history)
        max_length = max(max_length, len(result.balance_history))
    
    for result in blown[:max_per_category]:
        results.eval_curves["blown"].append(result.balance_history)
        max_length = max(max_length, len(result.balance_history))
    
    for result in timed_out[:max_per_category]:
        results.eval_curves["timed_out"].append(result.balance_history)
        max_length = max(max_length, len(result.balance_history))
    
    results.eval_curves["max_days_reached"] = max_length
    
    # ── Section 2: Breakeven & ROI Analysis ──
    total_investment = params.eval_cost * len(qual_results)
    cost_to_fund = params.eval_cost / (len(passed) / len(qual_results)) if passed else float('inf')
    pass_fee_total = params.pass_fee * len(passed)
    
    # First payout stats
    first_payout_accounts = [r for r in master_results if r.payouts]
    first_payout_amounts = [r.payouts[0]["amount"] for r in first_payout_accounts if r.payouts]
    avg_first_payout = sum(first_payout_amounts) / len(first_payout_amounts) if first_payout_amounts else 0
    
    # Calculate cost to first payout (accounts for accounts that blow out before payout)
    pct_with_payout = len(first_payout_accounts) / len(master_results) * 100 if master_results else 0
    cost_to_fund_with_fee = cost_to_fund + params.pass_fee
    cost_to_first_payout = cost_to_fund_with_fee / (pct_with_payout / 100) if pct_with_payout > 0 else float('inf')
    
    # First payout ROI = avg first payout amount - cost to first payout
    first_payout_roi = avg_first_payout - cost_to_first_payout if avg_first_payout > 0 and cost_to_first_payout != float('inf') else 0
    
    # Expected net profit per attempt
    total_net_profit = 0
    for r in master_results:
        total_withdrawn = sum(p["amount"] for p in r.payouts)
        total_net_profit += total_withdrawn - params.pass_fee

    num_attempts = len(qual_results)
    expected_per_attempt = total_net_profit / num_attempts if num_attempts else 0

    results.breakeven_roi = {
        "cost_to_fund_avg": cost_to_fund,
        "total_investment": total_investment,
        "first_payout_roi": first_payout_roi,
        "expected_net_profit_per_attempt": expected_per_attempt,
        "total_net_profit": total_net_profit,
        "num_qualification_attempts": num_attempts,
    }
    
    # ── Section 3: Master Account Survival ──
    blown_without_payout = [r for r in master_results if r.blown_without_payout]
    drawdown_locked = [r for r in master_results if r.drawdown_locked]
    
    results.master_survival = {
        "blow_rate_without_payout": len(blown_without_payout) / len(master_results) * 100 if master_results else 0,
        "drawdown_lock_rate": len(drawdown_locked) / len(master_results) * 100 if master_results else 0,
        "avg_days_to_drawdown_lock": sum(r.days_to_drawdown_lock for r in drawdown_locked) / len(drawdown_locked) if drawdown_locked else 0,
    }
    
    # ── Section 4: Payout Statistics ──
    payout_stats = {}
    for n in range(1, 10):  # 1st through 9th payout
        accounts_with_n = [r for r in master_results if len(r.payouts) >= n]
        if accounts_with_n:
            payout_stats[f"pct_accounts_with_{n}_payouts"] = len(accounts_with_n) / len(master_results) * 100 if master_results else 0
            payout_stats[f"avg_days_to_{n}_payout"] = sum(r.payouts[n-1]["day"] for r in accounts_with_n) / len(accounts_with_n)
            payout_stats[f"avg_amount_{n}_payout"] = sum(r.payouts[n-1]["amount"] for r in accounts_with_n) / len(accounts_with_n)
            cumulative = sum(sum(p["amount"] for p in r.payouts[:n]) for r in accounts_with_n)
            payout_stats[f"avg_cumulative_withdrawn_{n}_payout"] = cumulative / len(accounts_with_n)
            net_to_trader = sum(sum(p["amount"] for p in r.payouts[:n]) - params.pass_fee for r in accounts_with_n)
            payout_stats[f"avg_net_to_trader_{n}_payout"] = net_to_trader / len(accounts_with_n)
    
    # Total averages
    total_gross = sum(sum(p["amount"] for p in r.payouts) for r in master_results)
    total_net = sum(sum(p["amount"] for p in r.payouts) - params.pass_fee for r in master_results)
    
    payout_stats["total_avg_gross_payouts"] = total_gross / len(master_results) if master_results else 0
    payout_stats["total_avg_net_to_trader"] = total_net / len(master_results) if master_results else 0
    
    results.payouts = payout_stats
    
    # ── Section 5: Payout Smoothness Factor ──
    # Calculate gaps between payouts
    all_gaps = []
    profit_delays = []
    consistency_delays = []
    mixed_delays = []
    
    for r in master_results:
        if len(r.payouts) < 2:
            continue
        
        for i in range(1, len(r.payouts)):
            gap = r.payouts[i]["day"] - r.payouts[i-1]["day"]
            all_gaps.append(gap)
            
            # Determine delay reason (simplified - would need more context)
            if gap > 10:
                extra_days = gap - 10
                # Check if consistency block was active
                block_active = any(
                    b["start_day"] <= r.payouts[i]["day"] <= b.get("end_day", r.days_simulated)
                    for b in r.consistency_blocks
                )
                if block_active:
                    consistency_delays.append(extra_days)
                else:
                    profit_delays.append(extra_days)
    
    # PSF calculation: ideal is 1.0 (every 10 days)
    avg_gap = sum(all_gaps) / len(all_gaps) if all_gaps else 10
    psf_score = 10.0 / avg_gap if avg_gap > 0 else 1.0
    
    # Consistency stats
    total_consistency_blocks = sum(len(r.consistency_blocks) for r in master_results)
    total_days_wasted = sum(
        sum(b.get("days_blocked", 0) for b in r.consistency_blocks)
        for r in master_results
    )
    
    results.payout_smoothness = {
        "psf_score": psf_score,
        "avg_days_between_payouts": avg_gap,
        "median_days_between_payouts": sorted(all_gaps)[len(all_gaps)//2] if all_gaps else 10,
        "pct_gaps_on_time": len([g for g in all_gaps if g == 10]) / len(all_gaps) * 100 if all_gaps else 0,
        "pct_gaps_profit_delay": len(profit_delays) / len(all_gaps) * 100 if all_gaps else 0,
        "pct_gaps_consistency_delay": len(consistency_delays) / len(all_gaps) * 100 if all_gaps else 0,
        "pct_gaps_mixed_delay": len(mixed_delays) / len(all_gaps) * 100 if all_gaps else 0,
        "avg_extra_days_profit_delay": sum(profit_delays) / len(profit_delays) if profit_delays else 0,
        "avg_extra_days_consistency_delay": sum(consistency_delays) / len(consistency_delays) if consistency_delays else 0,
        "consistency_block_rate": total_consistency_blocks / len(master_results) * 100 if master_results else 0,
        "avg_times_blocked_per_account": total_consistency_blocks / len(master_results) if master_results else 0,
        "total_days_wasted_by_consistency_avg": total_days_wasted / len(master_results) if master_results else 0,
    }
    
    # ── Section 6: Payout Distribution Stories ──
    # Group accounts by number of payouts received (0, 1, 2, 3, …)
    # and show a representative example from each bucket with its %.
    
    from collections import defaultdict
    payout_buckets = defaultdict(list)
    for r in master_results:
        num_payouts = len(r.payouts)
        total = sum(p["amount"] for p in r.payouts) if r.payouts else 0
        payout_buckets[num_payouts].append((r, total))
    
    total_accounts = len(master_results)
    results.success_stories = []
    
    if total_accounts:
        import random as _rand
        max_examples = 10  # store up to 10 alternatives per bucket for frontend refresh
        
        # Sort bucket keys (0, 1, 2, 3, …) so they appear in order
        for num_payouts in sorted(payout_buckets.keys()):
            bucket = payout_buckets[num_payouts]
            pct = len(bucket) / total_accounts * 100
            
            label = "0 Payouts (Blown)" if num_payouts == 0 else f"{num_payouts} Payout{'s' if num_payouts > 1 else ''}"
            
            # Pick up to max_examples spread across the bucket
            _rand.shuffle(bucket)
            samples = bucket[:max_examples]
            
            alternatives = []
            for rep_result, rep_total in samples:
                alternatives.append({
                    "balance_history": rep_result.balance_history,
                    "payouts": rep_result.payouts,
                    "total_payouts": rep_total,
                    "num_payouts": num_payouts,
                    "days_simulated": rep_result.days_simulated,
                })
            
            results.success_stories.append({
                "percentile_label": label,
                "pct_of_accounts": round(pct, 1),
                "num_payouts": num_payouts,
                "alternatives": alternatives,
            })
    
    return results


def _calculate_distribution(values: List[float]) -> Dict[str, int]:
    """Calculate distribution buckets for days to pass."""
    if not values:
        return {}
    
    buckets = {
        "1-5": 0,
        "6-10": 0,
        "11-15": 0,
        "16-20": 0,
        "21-25": 0,
        "26-30": 0,
    }
    
    for v in values:
        if 1 <= v <= 5:
            buckets["1-5"] += 1
        elif 6 <= v <= 10:
            buckets["6-10"] += 1
        elif 11 <= v <= 15:
            buckets["11-15"] += 1
        elif 16 <= v <= 20:
            buckets["16-20"] += 1
        elif 21 <= v <= 25:
            buckets["21-25"] += 1
        elif 26 <= v <= 30:
            buckets["26-30"] += 1
    
    return buckets
