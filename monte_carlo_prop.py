"""
Monte Carlo Simulation for Prop Firm Accounts (e.g. Bulenox 50K, LucidPro 50K).

Bulenox: intraday trailing drawdown; breach = balance <= day_high - trailing_drawdown.
LucidPro: EOD drawdown (MLL), daily loss limit (DLL), optional LucidScale DLL above trail;
  min profit days, days-to-payout, tiered max payouts, close after N payouts.
"""
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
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
    trailing_drawdown: float = 2500.0  # 5% of 50k (Bulenox intraday)
    profit_target: float = 3000.0  # 6% of 50k
    payout_threshold: float = 52600.0  # Balance needed to take payout (starting + $2,600)
    locked_trailing_stop: float = 50100.0  # Where trailing locks permanently after hitting payout threshold
    min_payout: float = 1000.0  # Minimum payout amount
    max_payout_first_3: float = 1500.0  # Bulenox: max for 1st/2nd/3rd payout only; after 3rd payout no maximum
    consistency_rule_pct: float = 0.40  # 40% max from single day
    max_simulation_days: Optional[int] = None  # Filter for long-lived accounts
    # LucidPro / EOD rule set (when template_id == "lucidpro50k")
    template_id: Optional[str] = None  # "bulenox50k" | "lucidpro50k" | None => Bulenox
    drawdown_type: Optional[str] = None  # "intraday" | "eod"
    max_loss_limit: Optional[float] = None  # EOD MLL amount (e.g. 2000)
    daily_loss_limit: Optional[float] = None  # DLL (e.g. 1200)
    initial_trail_balance: Optional[float] = None  # Above this use LucidScale DLL (e.g. 52100)
    lucid_scale_dll_pct: Optional[float] = None  # e.g. 0.60
    min_profit_days: Optional[int] = None  # Min days with >= min_profit_per_day in payout cycle (e.g. 5)
    min_profit_per_day: Optional[float] = None  # e.g. 100
    days_to_payout: Optional[int] = None  # Min days between payouts (e.g. 5)
    max_payout_tiers: Optional[List[float]] = None  # Max per payout number, e.g. [1500,1500,2000,2000,2500,2500]
    close_after_payout_number: Optional[int] = None  # Close account after this payout (e.g. 6)
    # LucidBlack: profit-goal per cycle (no buffer), bonus goal for payouts 2-4, eval consistency
    profit_goal_per_cycle: Optional[float] = None  # e.g. 3000 (min profit since last payout to be eligible)
    bonus_profit_goal: Optional[float] = None  # e.g. 5000 (unlocks bonus max for that cycle)
    bonus_payout_from_payout: Optional[int] = None  # Bonus available from this payout number (e.g. 2)
    bonus_payout_through_payout: Optional[int] = None  # Bonus available through this payout number (e.g. 4)
    max_standard_payout: Optional[float] = None  # e.g. 1500
    max_payout_with_bonus: Optional[float] = None  # e.g. 3000 (when bonus goal met on payouts 2-4)
    use_profit_goal_instead_of_buffer: Optional[bool] = None  # True = eligibility by profit in cycle, no buffer
    eval_consistency_rule_pct: Optional[float] = None  # e.g. 0.60 (eval pass only if best day <= this of total)
    # LucidFlex: 50% of profit up to max_payout_dollar; no buffer; min profit days reset each cycle
    max_payout_pct_of_profit: Optional[float] = None  # e.g. 0.50 (max payout = min(pct * cycle_profit, max_payout_dollar))
    max_payout_dollar: Optional[float] = None  # e.g. 2000
    # Tradeify Select: eval has EOD MLL but no lock; Flex = 50% of total profit cap; Daily = 2× cycle cap, 90% to trader
    use_total_profit_for_payout: Optional[bool] = None  # True = Flex: payout from (balance - starting), not cycle
    trader_payout_pct: Optional[float] = None  # e.g. 0.90 (Daily: trader receives this fraction of requested payout)
    payout_multiplier_of_cycle: Optional[float] = None  # e.g. 2.0 (Daily: can request up to this × cycle profit, capped)


@dataclass
class QualificationResult:
    """Result of a single qualification attempt."""
    passed: bool = False
    blown: bool = False
    timed_out: bool = False
    days_to_pass: Optional[int] = None
    days_to_blow: Optional[int] = None
    trades_to_pass: Optional[int] = None
    trades_to_blow: Optional[int] = None
    peak_drawdown: float = 0.0
    worst_drawdown_survived: float = 0.0
    final_balance: float = 0.0
    balance_history: List[float] = field(default_factory=list)  # Daily balance for visualization
    balance_by_trade: List[float] = field(default_factory=list)  # Equity after each trade (index 0 = start) for by-trade chart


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
    eval_curves_by_trade: Dict = field(default_factory=dict)  # Same by trade number (when available)
    breakeven_roi: Dict = field(default_factory=dict)
    master_survival: Dict = field(default_factory=dict)
    payouts: Dict = field(default_factory=dict)
    payout_smoothness: Dict = field(default_factory=dict)
    success_stories: List[Dict] = field(default_factory=list)  # Top 25 success stories for visualization


# ── Daily Signature (condensed intraday events for accurate MC breach checking) ──

def _parse_ts(ts: Any) -> Optional[datetime]:
    """Parse timestamp from datetime or 'YYYY-MM-DD HH:MM' string."""
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, str):
        try:
            if len(ts) >= 16:
                return datetime.strptime(ts[:16], "%Y-%m-%d %H:%M")
            if len(ts) >= 10:
                return datetime.strptime(ts[:10], "%Y-%m-%d")
        except ValueError:
            pass
    return None


def _time_str(dt: Optional[datetime]) -> str:
    """Format datetime as 'HH:MM' for event 't' field."""
    if dt is None:
        return "00:00"
    return dt.strftime("%H:%M")


def build_daily_signatures_from_trades_json(trades_json: list) -> List[Dict[str, Any]]:
    """
    Build list of Daily Signatures from trade list (JSON or dict shape).
    Each signature: {"date": str, "open_pnl": float, "events": [{"t": str, "type": str, "val": float, "meta": str}], "day_net": float}.
    Events are ordered by time; val = cumulative day PnL at that moment (for replay breach checking).
    Trades may include: exit_time, pnl (or total_pnl), fills [{time, pnl, reason}], mae, mfe, mae_time, mfe_time.
    """
    if not isinstance(trades_json, list):
        return []
    # Group events by date: date -> list of (time, type, val, trade_total_pnl for CLOSE)
    by_date: Dict[str, List[tuple]] = defaultdict(list)

    for t in trades_json:
        exit_time = t.get("exit_time")
        pnl = t.get("pnl") if "pnl" in t else t.get("total_pnl", 0.0)
        if pnl is None:
            pnl = 0.0
        pnl = float(pnl)
        exit_dt = _parse_ts(exit_time)
        if not exit_dt:
            continue
        date_str = exit_dt.strftime("%Y-%m-%d")

        mae = t.get("mae")
        mfe = t.get("mfe")
        mae_time = _parse_ts(t.get("mae_time"))
        mfe_time = _parse_ts(t.get("mfe_time"))
        fills = t.get("fills") or []

        # Per-trade events: (time, type, cumulative_pnl_within_trade, trade_total_pnl)
        trade_events: List[tuple] = []
        if mae is not None and mae_time is not None:
            mae_date = mae_time.strftime("%Y-%m-%d")
            if mae_date == date_str:
                trade_events.append((mae_time, "EXTREME", float(mae), pnl, "MAE"))
        if mfe is not None and mfe_time is not None:
            mfe_date = mfe_time.strftime("%Y-%m-%d")
            if mfe_date == date_str:
                trade_events.append((mfe_time, "EXTREME", float(mfe), pnl, "MFE"))

        fill_cumul = 0.0
        for f in fills:
            ft = f.get("time") or f.get("t")
            fp = f.get("pnl") if "pnl" in f else f.get("val", 0.0)
            if fp is None:
                fp = 0.0
            fp = float(fp)
            fill_cumul += fp
            fill_dt = _parse_ts(ft)
            if fill_dt:
                fill_date = fill_dt.strftime("%Y-%m-%d")
                if fill_date == date_str:
                    meta = (f.get("reason") or f.get("meta") or "FILL")[:20]
                    trade_events.append((fill_dt, "FILL", fill_cumul, pnl, meta))

        trade_events.append((exit_dt, "CLOSE", pnl, pnl, "EOD"))

        trade_events.sort(key=lambda x: (x[0], {"EXTREME": 0, "FILL": 1, "CLOSE": 2}.get(x[1], 1)))
        for ev in trade_events:
            by_date[date_str].append(ev)

    out: List[Dict[str, Any]] = []
    for date_str in sorted(by_date.keys()):
        events_raw = by_date[date_str]
        events_raw.sort(key=lambda x: (x[0], {"EXTREME": 0, "FILL": 1, "CLOSE": 2}.get(x[1], 1)))

        completed_sum = 0.0
        events_final: List[Dict[str, Any]] = []
        for ev in events_raw:
            _, etype, val, trade_total, meta = ev
            day_cumul = completed_sum + val
            events_final.append({
                "t": _time_str(ev[0]),
                "type": etype,
                "val": round(day_cumul, 2),
                "meta": meta,
            })
            if etype == "CLOSE":
                completed_sum += trade_total

        day_net = completed_sum
        out.append({
            "date": date_str,
            "open_pnl": 0.0,
            "events": events_final,
            "day_net": round(day_net, 2),
        })

    return out


# ── Intraday replay (Daily Signatures) for accurate breach checking ──

def _replay_qualification_intraday_bulenox(
    path_signatures: List[Dict[str, Any]],
    params: PropFirmParams,
) -> QualificationResult:
    """Replay qualification with intraday events. Live trailing: peak updates after every event."""
    result = QualificationResult()
    balance = params.starting_balance
    peak = balance
    target = params.starting_balance + params.profit_target
    dd = params.trailing_drawdown
    max_days = min(len(path_signatures), params.max_qualification_days or 30)
    result.balance_history.append(balance)
    trade_count = 0
    result.balance_by_trade.append(balance)
    for day_idx in range(max_days):
        sig = path_signatures[day_idx]
        day_start = balance
        events = sig.get("events") or []
        for ev in events:
            val = float(ev.get("val", 0))
            balance_at = day_start + val
            if ev.get("type") == "CLOSE":
                trade_count += 1
                result.balance_by_trade.append(balance_at)
            if balance_at > peak:
                peak = balance_at
            drawdown = peak - balance_at
            if drawdown > result.worst_drawdown_survived:
                result.worst_drawdown_survived = drawdown
            if balance_at <= peak - dd:
                result.blown = True
                result.days_to_blow = day_idx + 1
                result.trades_to_blow = trade_count
                result.final_balance = balance_at
                result.peak_drawdown = peak - balance_at
                result.balance_history.append(balance_at)  # so by-day chart shows final balance at blow
                if ev.get("type") != "CLOSE":
                    result.balance_by_trade.append(balance_at)  # blow on FILL/EXTREME: by-trade curve must end at final balance
                return result
            if balance_at >= target:
                # Pass when equity reaches target (intratrade or on close); blow already checked first so we didn't breach dd
                result.passed = True
                result.days_to_pass = day_idx + 1
                result.trades_to_pass = trade_count
                result.final_balance = balance_at
                result.peak_drawdown = peak - balance_at
                result.balance_history.append(balance_at)  # by-day chart shows final balance at pass
                if ev.get("type") != "CLOSE":
                    result.balance_by_trade.append(balance_at)  # pass intratrade: by-trade curve must end at ≥ target
                return result
        balance = day_start + float(sig.get("day_net", 0))
        result.balance_history.append(balance)
        drawdown = peak - balance
        if drawdown > result.worst_drawdown_survived:
            result.worst_drawdown_survived = drawdown
    result.timed_out = True
    result.final_balance = balance
    result.peak_drawdown = peak - balance
    return result


def _replay_qualification_intraday_eod(
    path_signatures: List[Dict[str, Any]],
    params: PropFirmParams,
    dll_cap: Optional[float] = None,
) -> QualificationResult:
    """Replay qualification EOD-style: peak updates only at EOD; breach = balance < peak - MLL. Optional DLL cap (pause day, no blow)."""
    result = QualificationResult()
    balance = params.starting_balance
    peak = balance
    target = params.starting_balance + params.profit_target
    mll = params.max_loss_limit or 2000.0
    max_days = min(len(path_signatures), params.max_qualification_days or 30)
    result.balance_history.append(balance)
    trade_count = 0
    result.balance_by_trade.append(balance)
    for day_idx in range(max_days):
        sig = path_signatures[day_idx]
        day_start = balance
        events = sig.get("events") or []
        day_balance = day_start
        for ev in events:
            val = float(ev.get("val", 0))
            balance_at = day_start + val
            if ev.get("type") == "CLOSE":
                trade_count += 1
                result.balance_by_trade.append(balance_at)
            drawdown = peak - balance_at
            if drawdown > result.worst_drawdown_survived:
                result.worst_drawdown_survived = drawdown
            if dll_cap is not None and (day_start - balance_at) >= dll_cap:
                balance_at = day_start - dll_cap
                day_balance = balance_at
                break
            if balance_at < peak - mll:
                result.blown = True
                result.days_to_blow = day_idx + 1
                result.trades_to_blow = trade_count
                result.final_balance = balance_at
                result.peak_drawdown = peak - balance_at
                result.balance_history.append(balance_at)  # so by-day chart shows final balance at blow
                if ev.get("type") != "CLOSE":
                    result.balance_by_trade.append(balance_at)  # blow on FILL/EXTREME: by-trade curve must end at final balance
                return result
            if balance_at >= target:
                # Pass when equity reaches target (intratrade or on close); blow already checked first
                result.passed = True
                result.days_to_pass = day_idx + 1
                result.trades_to_pass = trade_count
                result.final_balance = balance_at
                result.peak_drawdown = peak - balance_at
                result.balance_history.append(balance_at)  # by-day chart shows final balance at pass
                if ev.get("type") != "CLOSE":
                    result.balance_by_trade.append(balance_at)  # pass intratrade: by-trade curve must end at ≥ target
                return result
            day_balance = balance_at
        balance = day_start + float(sig.get("day_net", 0))
        drawdown_eod = peak - balance
        if drawdown_eod > result.worst_drawdown_survived:
            result.worst_drawdown_survived = drawdown_eod
        if balance > peak:
            peak = balance
        result.balance_history.append(balance)
    result.timed_out = True
    result.final_balance = balance
    result.peak_drawdown = peak - balance
    return result


def _replay_master_intraday_bulenox(
    path_signatures: List[Dict[str, Any]],
    params: PropFirmParams,
) -> MasterAccountResult:
    """Replay master account Bulenox with intraday events (live trailing)."""
    result = MasterAccountResult()
    balance = params.starting_balance
    peak = balance
    trailing_locked = False
    total_profit = 0.0
    best_day_profit = 0.0
    last_payout_day = 0
    max_days = min(len(path_signatures), params.master_account_sim_length_days or 365)
    if params.max_simulation_days is not None:
        max_days = min(max_days, params.max_simulation_days)
    result.balance_history.append(balance)
    for day_idx in range(max_days):
        sig = path_signatures[day_idx]
        day_start = balance
        day_pnl = float(sig.get("day_net", 0))
        events = sig.get("events") or []
        blown_this_day = False
        for ev in events:
            val = float(ev.get("val", 0))
            balance_at = day_start + val
            if balance_at > peak:
                peak = balance_at
                if not trailing_locked and balance_at >= params.payout_threshold:
                    trailing_locked = True
            trailing_stop = params.locked_trailing_stop if trailing_locked else (peak - params.trailing_drawdown)
            if balance_at <= trailing_stop:
                if len(result.payouts) == 0:
                    result.blown_without_payout = True
                result.days_simulated = day_idx + 1
                result.final_balance = balance_at
                return result
        balance = day_start + day_pnl
        total_profit += day_pnl
        if day_pnl > best_day_profit:
            best_day_profit = day_pnl
        result.balance_history.append(balance)
        days_since_payout = (day_idx + 1) - last_payout_day
        if days_since_payout >= 10 and balance > params.payout_threshold:
            available = balance - params.payout_threshold
            if available >= params.min_payout:
                payout_amt = min(available, params.max_payout_first_3) if len(result.payouts) < 3 else available
                if payout_amt >= params.min_payout and (params.consistency_rule_pct >= 1.0 or total_profit <= 0 or best_day_profit <= total_profit * params.consistency_rule_pct):
                    balance -= payout_amt
                    last_payout_day = day_idx + 1
                    best_day_profit = 0.0
                    total_profit = 0.0
                    result.payouts.append({
                        "payout_number": len(result.payouts) + 1,
                        "day": day_idx + 1,
                        "amount": payout_amt,
                        "cumulative_withdrawn": sum(p["amount"] for p in result.payouts) + payout_amt,
                        "balance_after": balance,
                    })
    result.days_simulated = max_days
    result.final_balance = balance
    return result


def _replay_master_intraday_eod(
    path_signatures: List[Dict[str, Any]],
    params: PropFirmParams,
    dll_cap: Optional[float] = None,
) -> MasterAccountResult:
    """Replay master account EOD-style (APEX/Lucid etc.): peak at EOD, optional DLL cap."""
    result = MasterAccountResult()
    balance = params.starting_balance
    peak = balance
    mll = params.max_loss_limit or 2000.0
    initial_trail = params.initial_trail_balance or 52100.0
    locked_floor = params.locked_trailing_stop or 50100.0
    min_days_profit = params.min_profit_days or 5
    min_profit_per_day = params.min_profit_per_day or 250.0
    days_to_payout = params.days_to_payout or 5
    tiers = params.max_payout_tiers or [1500.0, 1500.0, 2000.0, 2500.0, 2500.0, 3000.0]
    close_after = params.close_after_payout_number or 6
    buffer = params.payout_threshold or 52600.0
    min_pay = params.min_payout or 500.0
    consistency_pct = params.consistency_rule_pct or 0.50
    max_days = min(len(path_signatures), params.master_account_sim_length_days or 365)
    if params.max_simulation_days is not None:
        max_days = min(max_days, params.max_simulation_days)
    above_trail = False
    mll_floor = balance - mll
    total_profit = 0.0
    best_day_profit = 0.0
    last_payout_day = 0
    days_with_min_profit = 0
    result.balance_history.append(balance)
    for day_idx in range(max_days):
        sig = path_signatures[day_idx]
        day_start = balance
        events = sig.get("events") or []
        for ev in events:
            val = float(ev.get("val", 0))
            balance_at = day_start + val
            if dll_cap is not None and (day_start - balance_at) >= dll_cap:
                balance_at = day_start - dll_cap
                break
            if balance_at < mll_floor:
                if len(result.payouts) == 0:
                    result.blown_without_payout = True
                result.days_simulated = day_idx + 1
                result.final_balance = balance_at
                return result
        balance = day_start + float(sig.get("day_net", 0))
        day_pnl = float(sig.get("day_net", 0))
        total_profit += day_pnl
        if day_pnl > best_day_profit:
            best_day_profit = day_pnl
        if day_pnl >= min_profit_per_day:
            days_with_min_profit += 1
        if balance > peak:
            peak = balance
        if not above_trail and balance >= initial_trail:
            above_trail = True
            result.drawdown_locked = True
            result.days_to_drawdown_lock = day_idx + 1
        mll_floor = locked_floor if above_trail else max(mll_floor, peak - mll)
        result.balance_history.append(balance)
        num_payouts = len(result.payouts)
        if num_payouts >= close_after:
            result.days_simulated = day_idx + 1
            result.final_balance = balance
            return result
        days_since_payout = (day_idx + 1) - last_payout_day
        if balance < buffer or days_since_payout < days_to_payout:
            continue
        available = balance - buffer
        if available < min_pay or days_with_min_profit < min_days_profit:
            continue
        if total_profit > 0 and consistency_pct < 1.0 and best_day_profit > total_profit * consistency_pct:
            continue
        max_for_this = tiers[num_payouts] if num_payouts < len(tiers) else available
        payout_amount = min(available, max_for_this)
        if payout_amount < min_pay:
            continue
        balance -= payout_amount
        last_payout_day = day_idx + 1
        total_profit = 0.0
        best_day_profit = 0.0
        days_with_min_profit = 0
        result.payouts.append({
            "payout_number": num_payouts + 1,
            "day": day_idx + 1,
            "amount": payout_amount,
            "cumulative_withdrawn": sum(p["amount"] for p in result.payouts) + payout_amount,
            "balance_after": balance,
        })
    result.days_simulated = max_days
    result.final_balance = balance
    return result


def _signatures_to_flat_arrays(
    ordered_signatures: List[Dict[str, Any]],
):
    """
    Flatten daily signatures to Numba-friendly arrays.
    Returns: (day_net, day_event_offset, event_vals, event_is_close) where
    - day_net[i] = day PnL for day i
    - day_event_offset[i] = start index into event_vals for day i (day_event_offset[n_days] = total events)
    - event_vals[k] = cumulative intraday PnL at event k (for breach/pass checks)
    - event_is_close[k] = 1 if event is CLOSE (trade end), else 0 (for trade count)
    """
    import numpy as np
    n_days = len(ordered_signatures)
    if n_days == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int8)
    day_net = np.zeros(n_days, dtype=np.float64)
    event_vals_list = []
    event_is_close_list = []
    day_event_offset = [0]
    for i, sig in enumerate(ordered_signatures):
        day_net[i] = float(sig.get("day_net", 0.0))
        events = sig.get("events") or []
        for ev in events:
            event_vals_list.append(float(ev.get("val", 0.0)))
            event_is_close_list.append(1 if (ev.get("type") or "").strip().upper() == "CLOSE" else 0)
        day_event_offset.append(len(event_vals_list))
    day_event_offset_arr = np.array(day_event_offset, dtype=np.int32)
    event_vals = np.array(event_vals_list, dtype=np.float64)
    event_is_close = np.array(event_is_close_list, dtype=np.int8)
    return day_net, day_event_offset_arr, event_vals, event_is_close


def _block_bootstrap_indices(
    n_days: int,
    num_sims: int,
    max_days: int,
    block_len: int,
    seed_offset: int = 0,
) -> List[List[int]]:
    """Same RNG as _block_bootstrap_signatures but returns path of day indices (0..n_days-1)."""
    if n_days == 0:
        return []
    block_len = min(block_len, n_days)
    n_blocks = max(1, n_days - block_len + 1)
    blocks = [list(range(i, i + block_len)) for i in range(n_blocks)]
    paths = []
    for i in range(num_sims):
        random.seed(seed_offset + i)
        path = []
        while len(path) < max_days:
            path.extend(random.choice(blocks))
        paths.append(path[:max_days])
    return paths


def _block_bootstrap_signatures(
    ordered_signatures: List[Dict[str, Any]],
    num_sims: int,
    max_days: int,
    block_len: int,
    seed_offset: int = 0,
) -> List[List[Dict[str, Any]]]:
    """Sample blocks of consecutive daily signatures to build num_sims paths of up to max_days each."""
    if not ordered_signatures:
        return []
    n = len(ordered_signatures)
    block_len = min(block_len, n)
    n_blocks = max(1, n - block_len + 1)
    blocks = [ordered_signatures[i:i + block_len] for i in range(n_blocks)]
    paths = []
    for i in range(num_sims):
        random.seed(seed_offset + i)
        path = []
        while len(path) < max_days:
            path.extend(random.choice(blocks))
        paths.append(path[:max_days])
    return paths


def _params_to_numba_dict(params: PropFirmParams, dll_cap: Optional[float] = None) -> dict:
    """Build flat dict for Numba run_monte_carlo_signatures_fast."""
    from dataclasses import asdict
    d = asdict(params)
    if dll_cap is not None:
        d["dll_cap"] = dll_cap
    return d


def _numba_qual_dict_to_result(d: dict) -> QualificationResult:
    """Build QualificationResult from Numba qual result dict."""
    r = QualificationResult()
    r.passed = d.get("passed", False)
    r.blown = d.get("blown", False)
    r.timed_out = d.get("timed_out", False)
    r.days_to_pass = d.get("days_to_pass")
    r.days_to_blow = d.get("days_to_blow")
    r.trades_to_pass = d.get("trades_to_pass")
    r.trades_to_blow = d.get("trades_to_blow")
    r.peak_drawdown = d.get("peak_drawdown", 0.0)
    r.worst_drawdown_survived = d.get("worst_drawdown_survived", 0.0)
    r.final_balance = d.get("final_balance", 0.0)
    r.balance_history = d.get("balance_history") or []
    r.balance_by_trade = d.get("balance_by_trade") or []
    return r


def _numba_master_dict_to_result(d: dict) -> MasterAccountResult:
    """Build MasterAccountResult from Numba master result dict."""
    r = MasterAccountResult()
    r.blown_without_payout = d.get("blown_without_payout", False)
    r.drawdown_locked = d.get("drawdown_locked", False)
    r.days_to_drawdown_lock = d.get("days_to_drawdown_lock")
    r.days_simulated = d.get("days_simulated", 0)
    r.payouts = d.get("payouts") or []
    r.consistency_blocks = d.get("consistency_blocks") or []
    r.final_balance = d.get("final_balance", 0.0)
    r.balance_history = d.get("balance_history") or []
    return r


def run_monte_carlo_from_daily_signatures(
    ordered_signatures: List[Dict[str, Any]],
    params: PropFirmParams,
    funded_signatures: Optional[List[Dict[str, Any]]] = None,
    eval_block_len: int = 1,
    funded_block_len: int = 5,
    force_python: bool = False,
) -> SimulationResults:
    """
    Run Monte Carlo using Daily Signatures (intraday events) and block bootstrap.
    eval_block_len=1, funded_block_len=5 per design. When no signatures, returns empty SimulationResults.
    When force_python=True (e.g. Funded Stats page), uses pure Python only. Otherwise tries Numba first, then Python fallback.
    """
    if not ordered_signatures:
        return SimulationResults()
    template_id = (params.template_id or "").strip().lower()
    if not template_id and not params.max_payout_tiers and params.close_after_payout_number is None:
        template_id = "bulenox50k"
    max_qual_days = params.max_qualification_days or 30
    max_master_days = params.master_account_sim_length_days or 365
    dll = (params.daily_loss_limit or 1000.0) if _is_apex_eod_50k(params) else None

    use_numba = False
    qual_results_dicts = None
    master_results_dicts = None
    qual_path_indices = None
    if not force_python:
        try:
            from monte_carlo_numba import run_monte_carlo_signatures_fast, run_master_signatures_fast
            import numpy as np
            day_net, day_event_offset, event_vals, event_is_close = _signatures_to_flat_arrays(ordered_signatures)
            n_days = len(ordered_signatures)
            qual_path_indices = _block_bootstrap_indices(
                n_days, params.num_simulations, max_qual_days, eval_block_len, seed_offset=0
            )
            qual_path_arr = np.array(qual_path_indices, dtype=np.int32)
            params_dict = _params_to_numba_dict(params, dll)
            master_sigs = funded_signatures if funded_signatures else ordered_signatures
            qual_results_dicts, _ = run_monte_carlo_signatures_fast(
                qual_path_arr, day_net, day_event_offset, event_vals, event_is_close,
                params_dict, template_id,
                master_path_indices=None, master_day_net=None, master_day_event_offset=None, master_event_vals=None,
            )
            passed_count = sum(1 for q in qual_results_dicts if q.get("passed"))
            if passed_count > 0 and master_sigs:
                master_n_days = len(master_sigs)
                master_path_indices = _block_bootstrap_indices(
                    master_n_days, passed_count, max_master_days, funded_block_len, seed_offset=params.num_simulations
                )
                master_day_net, master_day_event_offset, master_event_vals, _ = _signatures_to_flat_arrays(master_sigs)
                master_path_arr = np.array(master_path_indices, dtype=np.int32)
                master_results_dicts = run_master_signatures_fast(
                    master_path_arr, master_day_net, master_day_event_offset, master_event_vals,
                    params_dict, template_id,
                )
            else:
                master_results_dicts = []
            use_numba = True
        except Exception:
            use_numba = False

    if use_numba and qual_results_dicts is not None:
        qual_results = [_numba_qual_dict_to_result(q) for q in qual_results_dicts]
        master_results = [_numba_master_dict_to_result(m) for m in (master_results_dicts or [])]
        # Fill eval curves for a subset via Python replay (same RNG: paths from qual_path_indices)
        max_curve = 500
        passed_idx = [i for i, q in enumerate(qual_results) if q.passed][:max_curve]
        blown_idx = [i for i, q in enumerate(qual_results) if q.blown][:max_curve]
        timeout_idx = [i for i, q in enumerate(qual_results) if q.timed_out][:max_curve]
        for i in passed_idx + blown_idx + timeout_idx:
            path = [ordered_signatures[j] for j in qual_path_indices[i]]
            if template_id == "bulenox50k":
                full = _replay_qualification_intraday_bulenox(path, params)
            else:
                full = _replay_qualification_intraday_eod(path, params, dll_cap=dll)
            qual_results[i] = full
        return calculate_statistics(qual_results, master_results, params)

    # Python fallback (original path)
    qual_paths = _block_bootstrap_signatures(
        ordered_signatures, params.num_simulations, max_qual_days, eval_block_len, seed_offset=0
    )
    if template_id == "bulenox50k":
        qual_results = [_replay_qualification_intraday_bulenox(p, params) for p in qual_paths]
    else:
        qual_results = [_replay_qualification_intraday_eod(p, params, dll_cap=dll) for p in qual_paths]
    passed_count = sum(1 for r in qual_results if r.passed)
    master_sigs = funded_signatures if funded_signatures else ordered_signatures
    master_paths = _block_bootstrap_signatures(
        master_sigs, passed_count, max_master_days, funded_block_len, seed_offset=params.num_simulations
    )
    if template_id == "bulenox50k":
        master_results = [_replay_master_intraday_bulenox(p, params) for p in master_paths]
    else:
        master_results = [_replay_master_intraday_eod(p, params, dll_cap=dll) for p in master_paths]
    return calculate_statistics(qual_results, master_results, params)


def _is_lucidpro(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "lucidpro50k"


def _is_lucidblack(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "lucidblack50k"


def _is_lucidflex(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "lucidflex50k"


def _is_tradeify_flex(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "tradeifyselect50kflex"


def _is_tradeify_daily(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "tradeifyselect50kdaily"


def _is_tradeify_growth(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "tradeifygrowth50k"


def _is_apex_eod_50k(params: PropFirmParams) -> bool:
    return (params.template_id or "").lower() == "apexeod50k"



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
    
    passed_with_trades = [r for r in passed if r.trades_to_pass is not None]
    blown_with_trades = [r for r in blown if r.trades_to_blow is not None]

    def _median(vals: List[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        n = len(s)
        mid = n // 2
        return (s[mid - 1] + s[mid]) / 2.0 if n % 2 == 0 else float(s[mid])

    days_to_pass_list = [r.days_to_pass for r in passed] if passed else []
    passed_trades_list = [r.trades_to_pass for r in passed_with_trades] if passed_with_trades else []
    blown_trades_list = [r.trades_to_blow for r in blown_with_trades] if blown_with_trades else []

    results.qualification = {
        "pass_rate": len(passed) / len(qual_results) * 100 if qual_results else 0,
        "blow_rate": len(blown) / len(qual_results) * 100 if qual_results else 0,
        "timeout_rate": len(timed_out) / len(qual_results) * 100 if qual_results else 0,
        "avg_days_to_pass": sum(days_to_pass_list) / len(days_to_pass_list) if days_to_pass_list else 0,
        "median_days_to_pass": _median(days_to_pass_list),
        "days_to_pass_distribution": _calculate_distribution([r.days_to_pass for r in passed if r.days_to_pass]),
        "avg_trades_to_pass": sum(passed_trades_list) / len(passed_trades_list) if passed_trades_list else None,
        "median_trades_to_pass": _median(passed_trades_list) if passed_trades_list else None,
        "avg_trades_to_blow": sum(blown_trades_list) / len(blown_trades_list) if blown_trades_list else None,
        "median_trades_to_blow": _median(blown_trades_list) if blown_trades_list else None,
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
    
    # ── Section 1.6: Eval Equity Curves by Trade (when available from intraday replay) ──
    results.eval_curves_by_trade = {
        "passed": [],
        "blown": [],
        "timed_out": [],
        "profit_target": params.profit_target,
        "starting_balance": params.starting_balance,
        "trailing_drawdown": params.trailing_drawdown,
        "max_trades_reached": 0,
    }
    max_trades = 0
    for result in passed[:max_per_category]:
        if result.balance_by_trade:
            results.eval_curves_by_trade["passed"].append(result.balance_by_trade)
            max_trades = max(max_trades, len(result.balance_by_trade))
    for result in blown[:max_per_category]:
        if result.balance_by_trade:
            results.eval_curves_by_trade["blown"].append(result.balance_by_trade)
            max_trades = max(max_trades, len(result.balance_by_trade))
    for result in timed_out[:max_per_category]:
        if result.balance_by_trade:
            results.eval_curves_by_trade["timed_out"].append(result.balance_by_trade)
            max_trades = max(max_trades, len(result.balance_by_trade))
    results.eval_curves_by_trade["max_trades_reached"] = max_trades
    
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
        "eval_cost": params.eval_cost,
        "pass_fee": params.pass_fee,
    }
    
    # ── Section 3: Master Account Survival ──
    blown_without_payout = [r for r in master_results if r.blown_without_payout]
    drawdown_locked = [r for r in master_results if r.drawdown_locked]
    
    results.master_survival = {
        "blow_rate_without_payout": len(blown_without_payout) / len(master_results) * 100 if master_results else 0,
        "drawdown_lock_rate": len(drawdown_locked) / len(master_results) * 100 if master_results else 0,
        "avg_days_to_drawdown_lock": sum((r.days_to_drawdown_lock or 0) for r in drawdown_locked) / len(drawdown_locked) if drawdown_locked else 0,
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
            
            # Determine delay reason: consistency denial(s) between payouts, or profit delay
            if gap > 10:
                extra_days = gap - 10
                # Consistency block = denied payout attempt; gap is consistency delay if denial occurred between these payouts
                block_active = any(
                    r.payouts[i - 1]["day"] < b["start_day"] < r.payouts[i]["day"]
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
    accounts_with_at_least_one_block = sum(1 for r in master_results if len(r.consistency_blocks) >= 1)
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
        "consistency_block_rate": accounts_with_at_least_one_block / len(master_results) * 100 if master_results else 0,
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
