"""
BananaAlgo — Numba JIT-compiled Backtest Kernel

This is a high-performance reimplementation of BananaBacktester.run()
using only NumPy arrays and scalar state, compiled to machine code via
Numba's @njit decorator.

Performance: ~50-100x faster than the pure-Python backtester.

The logic is identical to backtester.py — same entry/exit rules, same
TP/SL management, same session handling. The difference is purely in
data representation:
  - Bars: struct-of-arrays (6 float64 arrays + 2 int32 arrays)
  - Indicators: 8 float64 arrays
  - Position state: fixed-size arrays (MAX_TP=5) instead of dicts
  - Results: pre-allocated arrays instead of dataclass lists
"""
import numpy as np
import math as _math
import os
import warnings
from numba import njit, types, cuda
from numba.core.errors import NumbaPerformanceWarning
from numba.typed import List as NumbaList
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta

# GPU availability check
try:
    from numba import cuda
    _gpu_available = len(cuda.gpus) > 0
except:
    _gpu_available = False

# ═══════════════════════════════════════════════════════════════
# Data conversion: Python objects → NumPy arrays
# ═══════════════════════════════════════════════════════════════

def bars_to_arrays(bars):
    """Convert list of Bar objects to struct-of-arrays (NumPy).
    
    Call this ONCE at data load time. The arrays are read-only and
    shared across all backtest evaluations.
    
    Returns dict of numpy arrays.
    """
    n = len(bars)
    bar_open = np.empty(n, dtype=np.float64)
    bar_high = np.empty(n, dtype=np.float64)
    bar_low = np.empty(n, dtype=np.float64)
    bar_close = np.empty(n, dtype=np.float64)
    bar_volume = np.empty(n, dtype=np.float64)
    bar_hour = np.empty(n, dtype=np.int32)
    bar_minute = np.empty(n, dtype=np.int32)
    bar_second = np.empty(n, dtype=np.int32)
    # For session detection: encode date as YYYYMMDD integer
    bar_date_int = np.empty(n, dtype=np.int32)
    # For epoch timestamps (for duration calculations)
    bar_epoch = np.empty(n, dtype=np.float64)
    
    for i, b in enumerate(bars):
        bar_open[i] = b.open
        bar_high[i] = b.high
        bar_low[i] = b.low
        bar_close[i] = b.close
        bar_volume[i] = b.volume
        bar_hour[i] = b.dt.hour
        bar_minute[i] = b.dt.minute
        bar_second[i] = b.dt.second
        bar_date_int[i] = b.dt.year * 10000 + b.dt.month * 100 + b.dt.day
        bar_epoch[i] = b.dt.timestamp()
    
    # Pre-compute session IDs (which trading day each bar belongs to)
    # CME futures: 17:00 CT → next day. Before 17:00 → current day.
    session_id = np.empty(n, dtype=np.int32)
    for i in range(n):
        if bar_hour[i] >= 17:
            # After 5 PM: belongs to next calendar day's session
            # Encode as next day's date int
            # Simple: add 1 to date_int (handles month/year boundaries approximately)
            # For exact correctness, we use a different approach:
            session_id[i] = bar_date_int[i] + 1
        else:
            session_id[i] = bar_date_int[i]
    
    return {
        'open': bar_open, 'high': bar_high, 'low': bar_low,
        'close': bar_close, 'volume': bar_volume,
        'hour': bar_hour, 'minute': bar_minute, 'second': bar_second,
        'date_int': bar_date_int, 'session_id': session_id,
        'epoch': bar_epoch,
    }


def indicators_to_arrays(ind):
    """Convert Indicators dataclass to dict of numpy arrays."""
    return {
        'fast_ema': np.array(ind.fast_ema, dtype=np.float64),
        'slow_ema': np.array(ind.slow_ema, dtype=np.float64),
        'range_ema': np.array(ind.range_ema, dtype=np.float64),
        'atr': np.array(ind.atr, dtype=np.float64),
        'atr_smooth': np.array(ind.atr_smooth, dtype=np.float64),
        'adx': np.array(ind.adx, dtype=np.float64),
        'adx_smooth': np.array(ind.adx_smooth, dtype=np.float64),
        'rsi': np.array(ind.rsi, dtype=np.float64),
    }


def precompute_vwap_arrays(bar_close, bar_high, bar_low, bar_volume,
                           bar_hour, bar_minute, bar_second, session_id,
                           start_hour_ct, start_minute):
    """Pre-compute VWAP + 2-std bands for all bars.
    
    This replaces the incremental VWAPCalculator.update() calls.
    Args:
        start_hour_ct: Session start hour in Central Time
        start_minute: Session start minute
    
    Returns: (vwap, vwap_upper2, vwap_lower2) — three float64 arrays
    """
    n = len(bar_close)
    vwap = np.full(n, np.nan, dtype=np.float64)
    vwap_upper2 = np.full(n, np.nan, dtype=np.float64)
    vwap_lower2 = np.full(n, np.nan, dtype=np.float64)
    
    return _precompute_vwap_kernel(
        bar_close, bar_high, bar_low, bar_volume,
        bar_hour, bar_minute, bar_second, session_id,
        start_hour_ct, start_minute,
        vwap, vwap_upper2, vwap_lower2,
    )


@njit(cache=True)
def _precompute_vwap_kernel(bar_close, bar_high, bar_low, bar_volume,
                            bar_hour, bar_minute, bar_second, session_id,
                            start_hour_ct, start_minute,
                            vwap_out, upper2_out, lower2_out):
    """Numba-compiled VWAP pre-computation."""
    n = len(bar_close)
    
    # VWAP accumulators
    cum_pv = 0.0
    cum_vol = 0.0
    cum_pv_sq = 0.0
    current_session = -1
    
    # Start time as minutes-from-midnight for comparison
    start_tod = start_hour_ct * 60 + start_minute
    
    for i in range(n):
        h = bar_hour[i]
        m = bar_minute[i]
        current_tod = h * 60 + m
        
        sid = session_id[i]
        
        # Detect session start: new session ID
        if sid != current_session:
            current_session = sid
            cum_pv = 0.0
            cum_vol = 0.0
            cum_pv_sq = 0.0
        
        # Typical price
        tp = (bar_high[i] + bar_low[i] + bar_close[i]) / 3.0
        vol = bar_volume[i]
        
        if vol > 0:
            cum_pv += tp * vol
            cum_vol += vol
            cum_pv_sq += tp * tp * vol
        
        if cum_vol > 0:
            v = cum_pv / cum_vol
            vwap_out[i] = v
            
            # Variance = E[X^2] - E[X]^2
            variance = (cum_pv_sq / cum_vol) - v * v
            if variance > 0:
                std = variance ** 0.5
                upper2_out[i] = v + 2.0 * std
                lower2_out[i] = v - 2.0 * std
            else:
                upper2_out[i] = v
                lower2_out[i] = v
    
    return vwap_out, upper2_out, lower2_out


# ═══════════════════════════════════════════════════════════════
# Parameters as a flat array for Numba
# ═══════════════════════════════════════════════════════════════

# Parameter indices into the flat params array
# Integer params
P_FAST_EMA = 0
P_SLOW_EMA = 1
P_ATR_PERIOD = 2
P_ATR_SMOOTH = 3
P_RANGE_EMA = 4
P_CONTRACTS = 5
P_NUM_TP = 6
P_START_HOUR_CT = 7      # Already converted to CT
P_START_MIN = 8
P_RANGE_MINUTES = 9
P_END_HOUR_CT = 10       # Already converted to CT
P_END_MIN = 11
P_LAST_ENTRY_HOUR_CT = 12  # Already converted to CT
P_LAST_ENTRY_MIN = 13
P_TRAILING_TP_LEVEL = 14
P_BE_CUSHION_TICKS = 15
P_MAX_CONSEC_LOSSES = 16
P_SLIPPAGE_TICKS = 17
P_ADX_PERIOD = 18
P_ADX_SMOOTH_PERIOD = 19
P_RSI_PERIOD = 20
P_DELAY_AFTER_LOSS_MIN = 21
N_INT_PARAMS = 22

# Float params
F_ATR_MULT_TP1 = 0
F_ATR_MULT_TP2 = 1
F_ATR_MULT_TP3 = 2
F_ATR_MULT_TP4 = 3
F_ATR_MULT_TP5 = 4
F_ATR_MULT_SL = 5
F_TRAILING_ATR_MULT = 6
F_MAX_DAILY_DD = 7
F_STOP_AFTER_PROFIT = 8
F_EMA_SLOPE_THRESH = 9
F_TICK_SIZE = 10
F_POINT_VALUE = 11
F_COMMISSION = 12
F_ADX_MINIMUM = 13
F_LONG_MIN_RSI = 14
F_SHORT_MAX_RSI = 15
F_VIX_MIN = 16
F_VIX_MAX = 17
N_FLOAT_PARAMS = 18

# Bool params (as int8: 0/1)
B_ALLOW_TRADE_IN_RANGE = 0
B_ENABLE_BE = 1
B_ALLOW_REVERSAL = 2
B_ENABLE_TRAILING = 3
B_REQUIRE_ORB = 4
B_REVERSE_ON_OPPOSITE = 5
B_ENABLE_VWAP_EARLY_EXIT = 6
B_USE_VWAP_STDDEV_FILTER = 7
B_USE_ADX_FILTER = 8
B_USE_RSI_FILTER = 9
B_ENABLE_CONSEC_LOSS_STOP = 10
B_USE_VIX_FILTER = 11
N_BOOL_PARAMS = 12


def params_to_arrays(p):
    """Convert StrategyParams dataclass to flat Numba-compatible arrays.
    
    Also handles EST→CT conversion for session times.
    """
    int_p = np.zeros(N_INT_PARAMS, dtype=np.int64)
    float_p = np.zeros(N_FLOAT_PARAMS, dtype=np.float64)
    bool_p = np.zeros(N_BOOL_PARAMS, dtype=np.int8)
    
    # EST → CT: subtract 1 hour
    ct_start = (p.StartHour - 1) % 24
    ct_end = (p.EndHour - 1) % 24
    ct_last_entry = (p.LastEntryHour - 1) % 24
    
    int_p[P_FAST_EMA] = p.FastEMAPeriod
    int_p[P_SLOW_EMA] = p.SlowEMAPeriod
    int_p[P_ATR_PERIOD] = p.ATRPeriod
    int_p[P_ATR_SMOOTH] = p.ATRSmoothPeriod
    int_p[P_RANGE_EMA] = p.RangeEMAPeriod
    int_p[P_CONTRACTS] = p.Contracts
    int_p[P_NUM_TP] = p.NumTPLevels
    int_p[P_START_HOUR_CT] = ct_start
    int_p[P_START_MIN] = p.StartMinute
    int_p[P_RANGE_MINUTES] = p.RangeMinutes
    int_p[P_END_HOUR_CT] = ct_end
    int_p[P_END_MIN] = p.EndMinute
    int_p[P_LAST_ENTRY_HOUR_CT] = ct_last_entry
    int_p[P_LAST_ENTRY_MIN] = p.LastEntryMinute
    int_p[P_TRAILING_TP_LEVEL] = p.TrailingSLAtTPLevel
    int_p[P_BE_CUSHION_TICKS] = p.BreakEvenCushionTicks
    int_p[P_MAX_CONSEC_LOSSES] = p.MaxConsecutiveLosses
    int_p[P_SLIPPAGE_TICKS] = p.SlippageTicks
    int_p[P_ADX_PERIOD] = p.ADXPeriod
    int_p[P_ADX_SMOOTH_PERIOD] = p.ADXSmoothPeriod
    int_p[P_RSI_PERIOD] = p.RSIPeriod
    int_p[P_DELAY_AFTER_LOSS_MIN] = p.DelayAfterLossMinutes
    
    float_p[F_ATR_MULT_TP1] = p.ATRMultiplierTP1
    float_p[F_ATR_MULT_TP2] = p.ATRMultiplierTP2
    float_p[F_ATR_MULT_TP3] = p.ATRMultiplierTP3
    float_p[F_ATR_MULT_TP4] = p.ATRMultiplierTP4
    float_p[F_ATR_MULT_TP5] = p.ATRMultiplierTP5
    float_p[F_ATR_MULT_SL] = p.ATRMultiplierSL
    float_p[F_TRAILING_ATR_MULT] = p.TrailingSLATRMultiplier
    float_p[F_MAX_DAILY_DD] = p.MaxDailyDrawdown
    float_p[F_STOP_AFTER_PROFIT] = p.StopAfterProfitReached
    float_p[F_EMA_SLOPE_THRESH] = p.EMASlopeThreshold
    float_p[F_TICK_SIZE] = p.TickSize
    float_p[F_POINT_VALUE] = p.PointValue
    float_p[F_COMMISSION] = p.CommissionPerContract
    float_p[F_ADX_MINIMUM] = p.ADXMinimum
    float_p[F_LONG_MIN_RSI] = p.LongMinimumRSI
    float_p[F_SHORT_MAX_RSI] = p.ShortMaximumRSI
    float_p[F_VIX_MIN] = p.VIXMin
    float_p[F_VIX_MAX] = p.VIXMax
    
    bool_p[B_ALLOW_TRADE_IN_RANGE] = int(p.AllowTradingInRangeAfterBreak)
    bool_p[B_ENABLE_BE] = int(p.EnableBreakEvenSL)
    bool_p[B_ALLOW_REVERSAL] = int(p.AllowReversalTrades)
    bool_p[B_ENABLE_TRAILING] = int(p.EnableTrailingSL)
    bool_p[B_REQUIRE_ORB] = int(p.RequireORB)
    bool_p[B_REVERSE_ON_OPPOSITE] = int(p.ReverseOnOppositeSignal)
    bool_p[B_ENABLE_VWAP_EARLY_EXIT] = int(p.EnableVWAPEarlyExit)
    bool_p[B_USE_VWAP_STDDEV_FILTER] = int(p.UseVWAPStdDevFilter)
    bool_p[B_USE_ADX_FILTER] = int(p.UseADXFilter)
    bool_p[B_USE_RSI_FILTER] = int(p.UseRSIFilter)
    bool_p[B_ENABLE_CONSEC_LOSS_STOP] = int(p.EnableConsecutiveLossStop)
    bool_p[B_USE_VIX_FILTER] = int(p.UseVIXFilter)
    
    return int_p, float_p, bool_p


# ═══════════════════════════════════════════════════════════════
# The main Numba-compiled backtest kernel
# ═══════════════════════════════════════════════════════════════

MAX_TP = 5  # Maximum TP levels

@njit(cache=True)
def _round_to_tick(price, tick_size):
    """Round price to nearest tick boundary."""
    if tick_size <= 0:
        return price
    return round(price / tick_size) * tick_size


@njit(cache=True)
def _calc_trade_pnl(entry_price, exit_price, quantity, is_long, point_value, commission):
    """Calculate PnL for a single sub-trade (one TP level)."""
    if is_long:
        raw = (exit_price - entry_price) * quantity * point_value
    else:
        raw = (entry_price - exit_price) * quantity * point_value
    return raw - 2.0 * commission * quantity


@njit(cache=False)
def backtest_kernel(
    # ── Bar data (struct-of-arrays, read-only) ──
    bar_open, bar_high, bar_low, bar_close, bar_volume,
    bar_hour, bar_minute, bar_second, bar_date_int, session_id, bar_epoch,
    # ── Optional VIX per bar (NaN = no data, skip filter when no data) ──
    bar_vix,
    # ── Indicator arrays (read-only) ──
    ind_fast_ema, ind_slow_ema, ind_range_ema,
    ind_atr, ind_atr_smooth, ind_adx, ind_adx_smooth, ind_rsi,
    # ── Parameters (flat arrays) ──
    int_p, float_p, bool_p,
    # ── Min bars required (pre-computed) ──
    min_bars,
):
    """
    Numba-compiled backtest kernel — 1:1 logic match with BananaBacktester.run().
    
    Returns:
        trade_pnls: array of per-trade PnL values
        trade_epochs: array of exit epoch timestamps
        trade_is_long: array of trade directions
        n_trades: number of completed trades
        realized_pnl: total realized PnL
        max_drawdown: maximum drawdown
    """
    n = len(bar_open)
    
    # ── Extract parameters ──
    contracts = int(int_p[P_CONTRACTS])
    num_tp = int(int_p[P_NUM_TP])
    start_hour_ct = int(int_p[P_START_HOUR_CT])
    start_min = int(int_p[P_START_MIN])
    range_minutes = int(int_p[P_RANGE_MINUTES])
    end_hour_ct = int(int_p[P_END_HOUR_CT])
    end_min = int(int_p[P_END_MIN])
    last_entry_hour_ct = int(int_p[P_LAST_ENTRY_HOUR_CT])
    last_entry_min = int(int_p[P_LAST_ENTRY_MIN])
    trailing_tp_level = int(int_p[P_TRAILING_TP_LEVEL])
    be_cushion_ticks = int(int_p[P_BE_CUSHION_TICKS])
    max_consec_losses = int(int_p[P_MAX_CONSEC_LOSSES])
    slippage_ticks = int(int_p[P_SLIPPAGE_TICKS])
    delay_after_loss_min = int(int_p[P_DELAY_AFTER_LOSS_MIN])
    
    tp_mults = np.empty(5, dtype=np.float64)
    tp_mults[0] = float_p[F_ATR_MULT_TP1]
    tp_mults[1] = float_p[F_ATR_MULT_TP2]
    tp_mults[2] = float_p[F_ATR_MULT_TP3]
    tp_mults[3] = float_p[F_ATR_MULT_TP4]
    tp_mults[4] = float_p[F_ATR_MULT_TP5]
    atr_mult_sl = float_p[F_ATR_MULT_SL]
    trailing_atr_mult = float_p[F_TRAILING_ATR_MULT]
    max_daily_dd = float_p[F_MAX_DAILY_DD]
    stop_after_profit = float_p[F_STOP_AFTER_PROFIT]
    ema_slope_thresh = float_p[F_EMA_SLOPE_THRESH]
    tick_size = float_p[F_TICK_SIZE]
    point_value = float_p[F_POINT_VALUE]
    commission = float_p[F_COMMISSION]
    adx_minimum = float_p[F_ADX_MINIMUM]
    long_min_rsi = float_p[F_LONG_MIN_RSI]
    short_max_rsi = float_p[F_SHORT_MAX_RSI]
    
    allow_trade_in_range = bool_p[B_ALLOW_TRADE_IN_RANGE] != 0
    enable_be = bool_p[B_ENABLE_BE] != 0
    allow_reversal = bool_p[B_ALLOW_REVERSAL] != 0
    enable_trailing = bool_p[B_ENABLE_TRAILING] != 0
    require_orb = bool_p[B_REQUIRE_ORB] != 0
    reverse_on_opposite = bool_p[B_REVERSE_ON_OPPOSITE] != 0
    enable_vwap_early_exit = bool_p[B_ENABLE_VWAP_EARLY_EXIT] != 0
    use_vwap_stddev = bool_p[B_USE_VWAP_STDDEV_FILTER] != 0
    use_adx_filter = bool_p[B_USE_ADX_FILTER] != 0
    use_rsi_filter = bool_p[B_USE_RSI_FILTER] != 0
    enable_consec_loss_stop = bool_p[B_ENABLE_CONSEC_LOSS_STOP] != 0
    use_vix_filter = False  # VIX filter removed; VIX data kept for analysis only
    vix_min = float_p[F_VIX_MIN]
    vix_max = float_p[F_VIX_MAX]
    
    # Time as minutes from midnight
    start_tod = start_hour_ct * 60 + start_min
    end_tod = end_hour_ct * 60 + end_min
    last_entry_tod = last_entry_hour_ct * 60 + last_entry_min
    build_end_tod = start_tod + range_minutes
    
    slip = slippage_ticks * tick_size
    slope_threshold = ema_slope_thresh * tick_size
    size_each = contracts // num_tp
    
    # ── Position state ──
    position = 0       # 0=flat, 1=long, -1=short
    position_qty = 0
    realized_pnl = 0.0
    entry_price = 0.0
    stop_price = 0.0
    entry_atr = 0.0
    is_trailing_active = False
    daily_pnl_start = 0.0
    daily_dd_breached = False
    profit_target_reached = False
    prev_macd = 0.0
    macd = 0.0
    consec_losses = 0
    consec_loss_stop = False
    current_trade_lost = False
    break_even_applied = False
    last_loss_epoch = -1e18   # epoch of last loss (for delay)
    
    # ORB state
    range_high = -1e18
    range_low = 1e18
    range_active = False
    range_locked = False
    range_start_bar = -1
    has_broken_out = False
    
    # ── Inline VWAP state (matches VWAPCalculator exactly) ──
    vwap_cum_pv = 0.0
    vwap_cum_vol = 0.0
    vwap_cum_pv_sq = 0.0
    vwap_val = np.nan
    vwap_u2 = np.nan   # 2-std upper
    vwap_l2 = np.nan   # 2-std lower
    vwap_session_date = -1  # encoded date of current VWAP session start
    
    # Per-TP-level arrays (fixed size MAX_TP=5)
    tp_entry = np.zeros(MAX_TP, dtype=np.float64)     # fill price per level
    tp_target = np.zeros(MAX_TP, dtype=np.float64)     # TP target price
    tp_sl = np.zeros(MAX_TP, dtype=np.float64)         # SL price per level
    tp_qty = np.zeros(MAX_TP, dtype=np.int64)          # contracts per level
    tp_filled = np.zeros(MAX_TP, dtype=np.int8)        # 1=filled/closed
    tp_is_initial_sl = np.ones(MAX_TP, dtype=np.int8)  # 1=initial SL, 0=BE/trailing
    
    # Tracking which TP levels have been hit as wins (for trailing activation)
    tp_hit_as_win = np.zeros(MAX_TP, dtype=np.int8)
    
    # Has any level been "reversed" (for consecutive loss logic)
    any_reversed = False
    
    # Track cumulative PnL for the current trade set (across multiple bars)
    trade_entry_realized_pnl = 0.0  # realized_pnl at time of entry
    
    # ── Results accumulator ──
    max_trades = max(n // 3, 1000)
    trade_pnls = np.empty(max_trades, dtype=np.float64)
    trade_epochs = np.empty(max_trades, dtype=np.float64)
    trade_is_long = np.empty(max_trades, dtype=np.int8)
    n_trades = 0
    
    # For max drawdown
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    
    # Session tracking
    prev_session = -1
    
    # ═════════════════════════════════════════════
    # MAIN BAR LOOP
    # ═════════════════════════════════════════════
    DBG_START = -1
    DBG_END = -1
    for i in range(n):
        h = bar_hour[i]
        m = bar_minute[i]
        now_tod = h * 60 + m  # time of day as minutes from midnight
        
        # ── Detect session boundary ──
        sid = session_id[i]
        is_new_session = (sid != prev_session)
        prev_session = sid
        
        if i >= DBG_START and i <= DBG_END:
            print("== BAR", i, "h:m=", h, m, "pos=", position, "dd=", daily_dd_breached, "new_sess=", is_new_session)
        
        # ── Check TP/SL fills BEFORE OnBarUpdate (matches NT) ──
        if position != 0 and i > 0:
            bar_h = bar_high[i]
            bar_l = bar_low[i]
            bar_o = bar_open[i]
            bar_c = bar_close[i]
            
            # Two-pass fill: determine fills first, then execute
            # Pass 1: determine what hit
            fill_type = np.zeros(MAX_TP, dtype=np.int8)  # 0=none, 1=sl, 2=tp
            fill_price = np.zeros(MAX_TP, dtype=np.float64)
            
            for j in range(num_tp):
                if tp_filled[j] != 0:
                    continue
                
                tp_p = tp_target[j]
                sl_p = tp_sl[j]
                sl_hit = False
                tp_hit = False
                
                if position == 1:  # long
                    if bar_l <= sl_p:
                        sl_hit = True
                    if bar_h >= tp_p:
                        tp_hit = True
                else:  # short
                    if bar_h >= sl_p:
                        sl_hit = True
                    if bar_l <= tp_p:
                        tp_hit = True
                
                # Both hit same bar: OHLC heuristic
                if sl_hit and tp_hit:
                    if position == 1:
                        if bar_o <= sl_p:
                            tp_hit = False
                        elif bar_o >= tp_p:
                            sl_hit = False
                        else:
                            tp_hit = False  # SL wins (conservative)
                    else:
                        if bar_o >= sl_p:
                            tp_hit = False
                        elif bar_o <= tp_p:
                            sl_hit = False
                        else:
                            tp_hit = False  # SL wins
                
                if sl_hit:
                    fill_type[j] = 1
                    # Slippage on stop fills
                    if position == 1:
                        fill_price[j] = sl_p - slip
                    else:
                        fill_price[j] = sl_p + slip
                elif tp_hit:
                    fill_type[j] = 2
                    fill_price[j] = tp_p  # No slippage on limit fills
            
            # Pass 2: Execute SL fills first, then TP fills
            for j in range(num_tp):
                if fill_type[j] == 1:  # SL fill
                    pnl = _calc_trade_pnl(tp_entry[j], fill_price[j], tp_qty[j],
                                          position == 1, point_value, commission)
                    realized_pnl += pnl
                    tp_filled[j] = 1
                    position_qty -= tp_qty[j]
                    
                    if pnl < 0:
                        last_loss_epoch = bar_epoch[i]
                    
                    # Mark remaining as non-initial SL
                    if enable_trailing and is_trailing_active:
                        for k in range(num_tp):
                            if tp_filled[k] == 0:
                                tp_is_initial_sl[k] = 0
            
            for j in range(num_tp):
                if fill_type[j] == 2:  # TP fill
                    pnl = _calc_trade_pnl(tp_entry[j], fill_price[j], tp_qty[j],
                                          position == 1, point_value, commission)
                    realized_pnl += pnl
                    tp_filled[j] = 1
                    tp_hit_as_win[j] = 1
                    position_qty -= tp_qty[j]
                    
                    tp_level = j + 1  # 1-based
                    
                    # Apply break-even to remaining contracts
                    if enable_be:
                        cushion = be_cushion_ticks * tick_size
                        for k in range(num_tp):
                            if k == j or tp_filled[k] != 0:
                                continue
                            ep = tp_entry[k]
                            if position == 1:
                                be_price = _round_to_tick(ep + cushion, tick_size)
                                current_sl_k = tp_sl[k]
                                be_is_better = be_price > current_sl_k
                                is_valid = be_price > 0.0 and be_price < bar_c
                            else:
                                be_price = _round_to_tick(ep - cushion, tick_size)
                                current_sl_k = tp_sl[k]
                                be_is_better = be_price < current_sl_k
                                is_valid = be_price > 0.0 and be_price > bar_c
                            
                            if is_valid and be_is_better:
                                tp_sl[k] = be_price
                                tp_is_initial_sl[k] = 0
                                break_even_applied = True
                    
                    # Activate trailing SL if TP level reached
                    if enable_trailing and trailing_tp_level > 0:
                        if tp_level >= trailing_tp_level:
                            is_trailing_active = True
                    
                    # Mark remaining as non-initial
                    if enable_trailing and is_trailing_active:
                        for k in range(num_tp):
                            if tp_filled[k] == 0:
                                tp_is_initial_sl[k] = 0
            
            # Check if position fully closed
            all_filled = True
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    all_filled = False
                    break
            
            if all_filled and position != 0:
                # Total trade PnL = all fills accumulated since entry
                act_pnl = realized_pnl - trade_entry_realized_pnl
                
                # Check for initial SL losses (for consecutive loss tracking)
                # When trailing is active, Python's _fill_stop_loss marks ALL tags
                # (including the just-filled one) as non-initial. This means
                # any_initial_sl is always False when trailing is active.
                any_initial_sl_loss = False
                if not (enable_trailing and is_trailing_active):
                    for j in range(num_tp):
                        sub_pnl = _calc_trade_pnl(tp_entry[j],
                                                  fill_price[j] if fill_type[j] != 0 else tp_sl[j],
                                                  tp_qty[j],
                                                  position == 1, point_value, commission)
                        if sub_pnl < 0 and tp_is_initial_sl[j] != 0:
                            any_initial_sl_loss = True
                
                # Record trade
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    
                    # Update equity tracking
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                
                # Consecutive loss tracking
                if act_pnl > 0:
                    if consec_losses > 0:
                        consec_losses = 0
                elif act_pnl < 0 and (any_initial_sl_loss or any_reversed):
                    if enable_consec_loss_stop and not current_trade_lost:
                        consec_losses += 1
                        current_trade_lost = True
                        if consec_losses >= max_consec_losses:
                            consec_loss_stop = True
                
                position = 0
                position_qty = 0
                current_trade_lost = False
                any_reversed = False
        
        # ── Realtime drawdown check ──
        if position != 0 and i > 0:
            bar_c = bar_close[i]
            realized_d = realized_pnl - daily_pnl_start
            # Unrealized PnL
            unrl = 0.0
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * tp_qty[j] * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * tp_qty[j] * point_value
            total_d = realized_d + unrl
            
            # Daily drawdown
            daily_loss = -min(0.0, total_d)
            if daily_loss >= max_daily_dd and not daily_dd_breached:
                daily_dd_breached = True
                # Exit position (force close)
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                
                # Record completed trade (total PnL including partial fills)
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                
                position = 0
                position_qty = 0
            
            # Profit target (realtime)
            elif stop_after_profit > 0 and not profit_target_reached:
                total_profit = max(0.0, total_d)
                if total_profit >= stop_after_profit:
                    profit_target_reached = True
                    # Exit position
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            if position == 1:
                                ep = bar_c - slip
                            else:
                                ep = bar_c + slip
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_pnls[n_trades] = act_pnl
                        trade_epochs[n_trades] = bar_epoch[i]
                        trade_is_long[n_trades] = 1 if position == 1 else 0
                        n_trades += 1
                        cum_pnl += act_pnl
                        if cum_pnl > peak_pnl:
                            peak_pnl = cum_pnl
                        dd = peak_pnl - cum_pnl
                        if dd > max_dd:
                            max_dd = dd
                    position = 0
                    position_qty = 0
        
        # ── Phase 1 session reset ──
        if is_new_session:
            # Safety close any open position
            if position != 0:
                bar_c = bar_close[i]
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                position = 0
                position_qty = 0
            
            daily_dd_breached = False
            profit_target_reached = False
        
        # ── If drawdown/profit breached, skip ──
        if daily_dd_breached:
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: daily_dd_breached")
            continue
        if stop_after_profit > 0 and profit_target_reached:
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: profit_target_reached")
            continue
        
        # ── Min bars check ──
        if i < min_bars:
            continue
        
        # ── Check indicators valid ──
        if (np.isnan(ind_fast_ema[i]) or np.isnan(ind_slow_ema[i])
                or np.isnan(ind_atr[i]) or np.isnan(ind_atr_smooth[i])
                or np.isnan(ind_adx[i]) or np.isnan(ind_adx_smooth[i])):
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: indicators NaN")
            continue
        
        # ── Inline VWAP update (matches VWAPCalculator.update() exactly) ──
        # Determine expected session start based on start_tod
        bar_tod = now_tod  # minutes from midnight
        if bar_tod >= start_tod:
            # Session started today — encode as today's date
            expected_session = bar_date_int[i]
        else:
            # Session started yesterday — encode as (today-1)
            expected_session = bar_date_int[i] - 1
        
        # Reset VWAP on new session
        if expected_session != vwap_session_date:
            vwap_session_date = expected_session
            vwap_cum_pv = 0.0
            vwap_cum_vol = 0.0
            vwap_cum_pv_sq = 0.0
        
        typical = (bar_high[i] + bar_low[i] + bar_close[i]) / 3.0
        vol = bar_volume[i] if bar_volume[i] > 0 else 1.0
        
        vwap_cum_pv += typical * vol
        vwap_cum_vol += vol
        vwap_cum_pv_sq += typical * typical * vol
        
        if vwap_cum_vol > 0:
            v = vwap_cum_pv / vwap_cum_vol
            ex2 = vwap_cum_pv_sq / vwap_cum_vol
            variance = ex2 - v * v
            if variance < 0:
                variance = 0.0
            std = variance ** 0.5
            vwap_val = v
            vwap_u2 = v + 2.0 * std
            vwap_l2 = v - 2.0 * std
        
        if np.isnan(vwap_val) or np.isnan(vwap_u2) or np.isnan(vwap_l2):
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: VWAP NaN, vwap=", vwap_val, "u2=", vwap_u2, "l2=", vwap_l2)
            continue
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP1: past VWAP")
        
        # ── Trailing stops (update before session full reset) ──
        if position != 0:
            bar_c = bar_close[i]
            
            if i >= DBG_START and i <= DBG_END:
                print("  TRAILING_SECTION: pos=", position, "stop=", stop_price,
                      "trailing_active=", is_trailing_active, "vwap_exit=", enable_vwap_early_exit,
                      "tp_sl0=", tp_sl[0], "tp_sl1=", tp_sl[1], "tp_sl2=", tp_sl[2],
                      "filled=", tp_filled[0], tp_filled[1], tp_filled[2])
            # VWAP early exit trailing
            if enable_vwap_early_exit:
                for j in range(num_tp):
                    if tp_filled[j] != 0:
                        continue
                    current_sl_j = tp_sl[j]
                    is_long_pos = position == 1
                    
                    if is_long_pos:
                        has_be = tp_is_initial_sl[j] == 0
                        if has_be:
                            be_p = tp_entry[j] + be_cushion_ticks * tick_size
                            should_update = vwap_val > be_p and vwap_val < bar_c
                        else:
                            should_update = vwap_val > current_sl_j and vwap_val < bar_c
                        if should_update:
                            tp_sl[j] = _round_to_tick(vwap_val, tick_size)
                            tp_is_initial_sl[j] = 0
                    else:
                        has_be = tp_is_initial_sl[j] == 0
                        if has_be:
                            be_p = _round_to_tick(tp_entry[j] - be_cushion_ticks * tick_size, tick_size)
                            should_update = vwap_val < be_p and vwap_val > bar_c
                        else:
                            should_update = vwap_val < current_sl_j and vwap_val > bar_c
                        if should_update:
                            tp_sl[j] = _round_to_tick(vwap_val, tick_size)
                            tp_is_initial_sl[j] = 0
            
            # ATR trailing stop
            if enable_trailing and is_trailing_active:
                # Mark all unfilled levels as non-initial SL (matches Python backtester
                # which unconditionally sets order_stop_loss_type = False when trailing
                # is active, regardless of whether the stop price actually moves)
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        tp_is_initial_sl[j] = 0
                
                required_tp_hit = False
                if trailing_tp_level == 0:
                    required_tp_hit = True
                else:
                    for j in range(num_tp):
                        if tp_hit_as_win[j] != 0 and (j + 1) >= trailing_tp_level:
                            required_tp_hit = True
                            break
                
                if required_tp_hit:
                    atr_val = ind_atr[i] * trailing_atr_mult
                    if position == 1:
                        new_stop = _round_to_tick(max(stop_price, bar_c - atr_val), tick_size)
                        is_valid = new_stop < bar_c
                    else:
                        new_stop = _round_to_tick(min(stop_price, bar_c + atr_val), tick_size)
                        is_valid = new_stop > bar_c
                    
                    if i >= DBG_START and i <= DBG_END:
                        print("  TRAIL: pos=", position, "stop=", stop_price, "close=", bar_c,
                              "atr=", ind_atr[i], "atr_val=", atr_val, "new_stop=", new_stop,
                              "valid=", is_valid, "changed=", new_stop != stop_price)
                    
                    if new_stop != stop_price and is_valid:
                        stop_price = new_stop
                        for j in range(num_tp):
                            if tp_filled[j] == 0:
                                tp_sl[j] = stop_price
        
        # ── Phase 2 session reset (full state reset) ──
        if is_new_session:
            daily_pnl_start = realized_pnl
            
            if require_orb:
                range_high = -1e18
                range_low = 1e18
                range_active = False
                range_locked = False
                range_start_bar = -1
                has_broken_out = False
            
            is_trailing_active = enable_trailing and trailing_tp_level == 0
            consec_losses = 0
            last_loss_epoch = -1e18
            consec_loss_stop = False
            profit_target_reached = False
            break_even_applied = False
            for j in range(MAX_TP):
                tp_filled[j] = 0
                tp_is_initial_sl[j] = 1
                tp_hit_as_win[j] = 0
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP2: past trailing/reset")
        # ── Consecutive loss check ──
        if enable_consec_loss_stop and consec_loss_stop:
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: consec_loss_stop")
            continue
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP3: past consec loss check")
        
        # ── Profit target check ──
        if stop_after_profit > 0 and profit_target_reached:
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: profit_target_reached (bar-level)")
            continue
        
        # ── Bar-level daily drawdown check ──
        real_t = realized_pnl - daily_pnl_start
        bar_c = bar_close[i]
        unrl = 0.0
        if position != 0:
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * tp_qty[j] * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * tp_qty[j] * point_value
        total_session = real_t + unrl
        
        loss_d = -min(0.0, total_session)
        profit_d = max(0.0, total_session)
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP4: DD check, loss_d=", loss_d, "max_dd=", max_daily_dd, "profit_d=", profit_d, "stop_after=", stop_after_profit)
        
        if loss_d >= max_daily_dd:
            daily_dd_breached = True
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: bar-level DD breached, loss_d=", loss_d, "max=", max_daily_dd)
            if position != 0:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        if stop_after_profit > 0 and profit_d >= stop_after_profit and not profit_target_reached:
            profit_target_reached = True
            if position != 0:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        # ── Time window check ──
        if start_tod < end_tod:
            in_time_window = now_tod >= start_tod and now_tod < end_tod
        else:
            in_time_window = now_tod >= start_tod or now_tod < end_tod
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP5: time_window=", in_time_window, "now=", now_tod, "start=", start_tod, "end=", end_tod)
        
        if not in_time_window:
            if position != 0:
                # Time exit
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_pnls[n_trades] = act_pnl
                    trade_epochs[n_trades] = bar_epoch[i]
                    trade_is_long[n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        if i >= DBG_START and i <= DBG_END:
            print("  CP6: past time window check")
        
        # ── MACD update ──
        prev_macd = macd
        macd = ind_fast_ema[i] - ind_slow_ema[i]
        
        # ── ORB range building ──
        if require_orb and not range_locked:
            if now_tod >= start_tod and now_tod < build_end_tod:
                if not range_active:
                    range_start_bar = i
                range_active = True
                if bar_high[i] > range_high:
                    range_high = bar_high[i]
                if bar_low[i] < range_low:
                    range_low = bar_low[i]
                continue
            if range_active and now_tod >= build_end_tod:
                range_locked = True
                # Fallback: recalculate range from bars
                if range_high <= -1e17 or range_low >= 1e17:
                    range_high = -1e18
                    range_low = 1e18
                    for k in range(range_start_bar, i + 1):
                        if bar_high[k] > range_high:
                            range_high = bar_high[k]
                        if bar_low[k] < range_low:
                            range_low = bar_low[k]
            continue
        
        # ── Yellow candle / breakout detection ──
        if require_orb:
            range_ema_cross_long = ind_range_ema[i] > range_high
            range_ema_cross_short = ind_range_ema[i] < range_low
            if (range_ema_cross_long or range_ema_cross_short) and range_locked and not has_broken_out:
                has_broken_out = True
        
        # ═════════════════════════════════════════════
        # ENTRY / REVERSAL SIGNAL EVALUATION
        # ═════════════════════════════════════════════
        price = bar_close[i]
        
        # ORB gate
        if require_orb and not range_locked:
            continue
        
        orb_ok = (range_locked and has_broken_out) if require_orb else True
        
        # LastEntry check
        if start_tod < end_tod:
            within_last_entry = now_tod <= last_entry_tod
        else:
            if now_tod >= start_tod:
                within_last_entry = (last_entry_tod >= start_tod and now_tod <= last_entry_tod) or (last_entry_tod < start_tod)
            else:
                within_last_entry = now_tod <= last_entry_tod
        
        # Delay after loss
        can_enter_after_loss = True
        if delay_after_loss_min > 0 and last_loss_epoch > -1e17:
            if (bar_epoch[i] - last_loss_epoch) / 60.0 < delay_after_loss_min:
                can_enter_after_loss = False
        
        # Indicator values
        fast_ema_slope = ind_fast_ema[i] - ind_fast_ema[i - 1]
        slow_ema_slope = ind_slow_ema[i] - ind_slow_ema[i - 1]
        
        within_vwap_2std = True
        if use_vwap_stddev:
            within_vwap_2std = (price <= vwap_u2 and price >= vwap_l2)
        
        # ─── New entry ───
        vix_ok = True
        if use_vix_filter and len(bar_vix) > i:
            v = bar_vix[i]
            if not _math.isnan(v):
                vix_ok = vix_min <= v <= vix_max
        if i >= DBG_START and i <= DBG_END:
            fast_ema_slope_dbg = ind_fast_ema[i] - ind_fast_ema[i - 1]
            slow_ema_slope_dbg = ind_slow_ema[i] - ind_slow_ema[i - 1]
            print("  ENTRY CHECK: orb=", orb_ok, "pos=", position, "last_e=", within_last_entry, "loss_ok=", can_enter_after_loss,
                  "fslope=", fast_ema_slope_dbg, "sslope=", slow_ema_slope_dbg, "thresh=", slope_threshold,
                  "bull=", ind_fast_ema[i] > ind_slow_ema[i], "vwap_ok=", bar_close[i] > vwap_val)
        if orb_ok and position == 0 and within_last_entry and can_enter_after_loss and vix_ok:
            if require_orb:
                above = price > range_high
                below = price < range_low
                r_above = ind_range_ema[i] > range_high
                r_below = ind_range_ema[i] < range_low
            else:
                above = False
                below = False
                r_above = False
                r_below = False
            
            price_above_vwap = price > vwap_val
            price_below_vwap = price < vwap_val
            
            fast_slope_long = fast_ema_slope > slope_threshold
            fast_slope_short = fast_ema_slope < -slope_threshold
            slow_slope_long = slow_ema_slope > slope_threshold
            slow_slope_short = slow_ema_slope < -slope_threshold
            ema_slope_long = fast_slope_long and slow_slope_long
            ema_slope_short = fast_slope_short and slow_slope_short
            bullish_zone = ind_fast_ema[i] > ind_slow_ema[i]
            bearish_zone = ind_fast_ema[i] < ind_slow_ema[i]
            
            if not require_orb:
                can_trade = True
            elif allow_trade_in_range:
                can_trade = True
            else:
                can_trade = above or below
            
            if can_trade:
                adx_ok = (ind_adx_smooth[i] >= adx_minimum) if use_adx_filter else True
                long_vwap_ok = True if allow_reversal else price_above_vwap
                short_vwap_ok = True if allow_reversal else price_below_vwap
                
                rsi_ok = True
                if use_rsi_filter:
                    rsi_val = ind_rsi[i]
                    if _math.isnan(rsi_val):
                        rsi_ok = False
                
                if not require_orb:
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        # ENTER LONG
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] + slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                        
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        # ENTER SHORT
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] - slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                
                elif allow_trade_in_range:
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                
                else:
                    # ORB required, not allow_trade_in_range
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and above and r_above and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                    elif adx_ok and below and r_below and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
        
        # ─── Reverse on opposite signal ───
        if reverse_on_opposite and position != 0:
            # Check if TP1 has been hit
            tp1_hit = tp_hit_as_win[0] != 0
            if not tp1_hit:
                price_above_vwap = price > vwap_val
                price_below_vwap = price < vwap_val
                within_vwap_2std_opp = (price <= vwap_u2 and price >= vwap_l2) if use_vwap_stddev else True
                ema_slope_long_opp = (fast_ema_slope > slope_threshold) and (slow_ema_slope > slope_threshold)
                ema_slope_short_opp = (fast_ema_slope < -slope_threshold) and (slow_ema_slope < -slope_threshold)
                bullish_zone_o = ind_fast_ema[i] > ind_slow_ema[i]
                bearish_zone_o = ind_fast_ema[i] < ind_slow_ema[i]
                
                if require_orb:
                    above_o = price > range_high
                    below_o = price < range_low
                    r_above_o = ind_range_ema[i] > range_high
                    r_below_o = ind_range_ema[i] < range_low
                else:
                    above_o = False
                    below_o = False
                    r_above_o = False
                    r_below_o = False
                
                can_trade_o = (not require_orb) or allow_trade_in_range or (above_o or below_o)
                adx_ok_o = (ind_adx_smooth[i] >= adx_minimum) if use_adx_filter else True
                long_vwap_ok_o = True if allow_reversal else price_above_vwap
                short_vwap_ok_o = True if allow_reversal else price_below_vwap
                
                rsi_ok_o = True
                if use_rsi_filter and _math.isnan(ind_rsi[i]):
                    rsi_ok_o = False
                
                opposite_signal = False
                
                if position == 1:
                    if can_trade_o:
                        short_rsi_ok_o = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                        if not require_orb:
                            if adx_ok_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                        elif allow_trade_in_range:
                            if adx_ok_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                        else:
                            if adx_ok_o and below_o and r_below_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                elif position == -1:
                    if can_trade_o:
                        long_rsi_ok_o = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                        if not require_orb:
                            if adx_ok_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                        elif allow_trade_in_range:
                            if adx_ok_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                        else:
                            if adx_ok_o and above_o and r_above_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                
                if opposite_signal and vix_ok:
                    any_reversed = True
                    old_pos = position
                    # Exit current position
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            if position == 1:
                                ep = bar_c - slip
                            else:
                                ep = bar_c + slip
                            pnl_r = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                    position == 1, point_value, commission)
                            realized_pnl += pnl_r
                            tp_filled[j] = 1
                            if pnl_r < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_pnls[n_trades] = act_pnl
                        trade_epochs[n_trades] = bar_epoch[i]
                        trade_is_long[n_trades] = 1 if old_pos == 1 else 0
                        n_trades += 1
                        cum_pnl += act_pnl
                        if cum_pnl > peak_pnl:
                            peak_pnl = cum_pnl
                        dd = peak_pnl - cum_pnl
                        if dd > max_dd:
                            max_dd = dd
                    position = 0
                    position_qty = 0
                    
                    # Enter opposite direction
                    new_is_long = old_pos != 1  # Was long → go short, vice versa
                    signal_price = bar_close[i]
                    if new_is_long:
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                    else:
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                    
                    position_qty = size_each * num_tp
                    current_trade_lost = False
                    any_reversed = False
                    trade_entry_realized_pnl = realized_pnl
                    
                    for j in range(num_tp):
                        tp_entry[j] = fill_p
                        if new_is_long:
                            tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                        else:
                            tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                        tp_sl[j] = stop_price
                        tp_qty[j] = size_each
                        tp_filled[j] = 0
                        tp_is_initial_sl[j] = 1
                        tp_hit_as_win[j] = 0
                    for j in range(num_tp, MAX_TP):
                        tp_filled[j] = 1
                    
                    if enable_trailing and trailing_tp_level == 0:
                        is_trailing_active = True
    
    # ═════════════════════════════════════════════
    # END OF LOOP — return results
    # ═════════════════════════════════════════════
    return (trade_pnls[:n_trades], trade_epochs[:n_trades], 
            trade_is_long[:n_trades], n_trades, realized_pnl, max_dd)


# ═══════════════════════════════════════════════════════════════
# High-level wrapper: Python → Numba kernel → result dict
# ═══════════════════════════════════════════════════════════════

def run_fast_backtest(bar_arrays, ind_arrays, int_p, float_p, bool_p, min_bars, bar_vix=None):
    """
    Run the Numba-compiled backtest kernel and return a result dict
    compatible with _build_results_lite().
    
    VWAP is computed inline inside the kernel (matching the Python backtester's
    incremental update pattern exactly).
    
    Args:
        bar_arrays: dict from bars_to_arrays()
        ind_arrays: dict from indicators_to_arrays()
        int_p, float_p, bool_p: from params_to_arrays()
        min_bars: int
        bar_vix: optional array of VIX per bar (same length as bars); NaN = no data
    
    Returns:
        dict with 'stats' and 'trades' matching _build_results_lite() format
    """
    n = len(bar_arrays['open'])
    if bar_vix is None:
        bar_vix = np.full(n, np.nan, dtype=np.float64)
    trade_pnls, trade_epochs, trade_is_long, n_trades, realized_pnl, max_dd = backtest_kernel(
        bar_arrays['open'], bar_arrays['high'], bar_arrays['low'],
        bar_arrays['close'], bar_arrays['volume'],
        bar_arrays['hour'], bar_arrays['minute'], bar_arrays['second'],
        bar_arrays['date_int'], bar_arrays['session_id'], bar_arrays['epoch'],
        bar_vix,
        ind_arrays['fast_ema'], ind_arrays['slow_ema'], ind_arrays['range_ema'],
        ind_arrays['atr'], ind_arrays['atr_smooth'],
        ind_arrays['adx'], ind_arrays['adx_smooth'], ind_arrays['rsi'],
        int_p, float_p, bool_p,
        min_bars,
    )
    
    if n_trades == 0:
        return {"stats": {}, "trades": []}
    
    # Compute stats from the flat arrays
    wins_mask = trade_pnls > 0
    losses_mask = trade_pnls < 0
    n_wins = int(np.sum(wins_mask))
    n_losses = int(np.sum(losses_mask))
    total_pnl = float(np.sum(trade_pnls))
    win_pnl = float(np.sum(trade_pnls[wins_mask])) if n_wins > 0 else 0.0
    loss_pnl = float(np.sum(trade_pnls[losses_mask])) if n_losses > 0 else 0.0
    
    # Profit factor
    pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else 999.99
    if _math.isinf(pf) or _math.isnan(pf):
        pf = 999.99
    
    # Streaks
    max_win_streak = 0
    max_loss_streak = 0
    current_streak = 0
    for i in range(n_trades):
        if trade_pnls[i] > 0:
            current_streak = current_streak + 1 if current_streak > 0 else 1
            if current_streak > max_win_streak:
                max_win_streak = current_streak
        elif trade_pnls[i] < 0:
            current_streak = current_streak - 1 if current_streak < 0 else -1
            if -current_streak > max_loss_streak:
                max_loss_streak = -current_streak
        else:
            current_streak = 0
    
    contracts = int(int_p[P_CONTRACTS])
    num_tp = int(int_p[P_NUM_TP])
    commission = float_p[F_COMMISSION]
    total_contracts = n_trades * (contracts // num_tp) * num_tp
    total_commission = 2.0 * commission * total_contracts
    
    stats = {
        "total_trades": int(n_trades),
        "wins": n_wins,
        "losses": n_losses,
        "flat": int(n_trades) - n_wins - n_losses,
        "win_rate": round(n_wins / n_trades * 100, 1) if n_trades > 0 else 0,
        "total_pnl": round(total_pnl, 2),
        "avg_win": round(win_pnl / n_wins, 2) if n_wins > 0 else 0,
        "avg_loss": round(loss_pnl / n_losses, 2) if n_losses > 0 else 0,
        "profit_factor": round(pf, 2),
        "max_drawdown": round(float(max_dd), 2),
        "best_trade": round(float(np.max(trade_pnls)), 2),
        "worst_trade": round(float(np.min(trade_pnls)), 2),
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "avg_duration_min": 0,  # Not tracked in kernel (minimal overhead)
        "period_start": "",
        "period_end": "",
        "total_contracts": total_contracts,
        "total_commission": round(total_commission, 2),
    }
    
    # Minimal trade list for scoring/validation splits
    trade_list = []
    for i in range(n_trades):
        # Convert epoch to datetime string for exit_time
        epoch = trade_epochs[i]
        try:
            dt = datetime.fromtimestamp(epoch)
            exit_str = dt.strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError, OverflowError):
            exit_str = ""
        trade_list.append({
            "pnl": round(float(trade_pnls[i]), 2),
            "exit_time": exit_str,
        })
    
    return {"stats": stats, "trades": trade_list}


def warmup_kernel():
    """Call this once at startup to trigger Numba compilation.
    
    The first call to a @njit function compiles it (~1-3 seconds).
    Subsequent calls run at compiled speed.
    """
    # Create tiny dummy data
    n = 100
    bar_arrays = {
        'open': np.ones(n), 'high': np.ones(n) * 1.01,
        'low': np.ones(n) * 0.99, 'close': np.ones(n),
        'volume': np.ones(n) * 100,
        'hour': np.full(n, 10, dtype=np.int32),
        'minute': np.zeros(n, dtype=np.int32),
        'second': np.zeros(n, dtype=np.int32),
        'date_int': np.full(n, 20240101, dtype=np.int32),
        'session_id': np.ones(n, dtype=np.int32),
        'epoch': np.arange(n, dtype=np.float64) * 60 + 1700000000,
    }
    ind_arrays = {
        'fast_ema': np.ones(n), 'slow_ema': np.ones(n) * 0.99,
        'range_ema': np.ones(n), 'atr': np.ones(n) * 10,
        'atr_smooth': np.ones(n) * 10, 'adx': np.ones(n) * 30,
        'adx_smooth': np.ones(n) * 30, 'rsi': np.ones(n) * 50,
    }
    
    int_p = np.zeros(N_INT_PARAMS, dtype=np.int64)
    float_p = np.zeros(N_FLOAT_PARAMS, dtype=np.float64)
    bool_p = np.zeros(N_BOOL_PARAMS, dtype=np.int8)
    int_p[P_CONTRACTS] = 5
    int_p[P_NUM_TP] = 5
    float_p[F_TICK_SIZE] = 0.25
    float_p[F_POINT_VALUE] = 2.0
    float_p[F_ATR_MULT_SL] = 1.0
    float_p[F_ATR_MULT_TP1] = 1.5
    float_p[F_ATR_MULT_TP2] = 2.0
    float_p[F_ATR_MULT_TP3] = 3.0
    float_p[F_ATR_MULT_TP4] = 4.0
    float_p[F_ATR_MULT_TP5] = 6.0
    float_p[F_MAX_DAILY_DD] = 500
    
    run_fast_backtest(bar_arrays, ind_arrays, int_p, float_p, bool_p, 10)


# ═══════════════════════════════════════════════════════════════
# GPU Support (CUDA)
# ═══════════════════════════════════════════════════════════════

def is_gpu_available():
    """Check if CUDA GPU is available (real GPU, not simulator)."""
    try:
        # Check if we're in simulator mode
        if os.environ.get('NUMBA_ENABLE_CUDASIM') == '1':
            return False  # Simulator mode - not a real GPU
        
        # Try to detect GPUs
        gpus = cuda.gpus
        if len(gpus) == 0:
            return False
        
        # Check if it's a real GPU or simulator
        device = gpus[0]
        is_simulator = 'Fake' in str(type(device)) or 'Simulator' in str(type(device))
        
        if is_simulator:
            return False  # Simulator mode - not a real GPU
        
        return True
    except Exception as e:
        # Log the error for debugging
        import sys
        print(f"GPU detection error: {e}", file=sys.stderr)
        return False


def get_gpu_info():
    """
    Get detailed GPU information including compatibility.
    
    Returns:
        dict with keys:
            - available: bool
            - device_name: str or None
            - compute_capability: tuple (major, minor) or None
            - total_memory_mb: int or None
            - free_memory_mb: int or None
            - cuda_version: str or None
            - compatible: bool (True if compute capability >= 3.5)
            - compatibility_reason: str or None
    """
    info = {
        "available": False,
        "device_name": None,
        "compute_capability": None,
        "total_memory_mb": None,
        "free_memory_mb": None,
        "cuda_version": None,
        "compatible": False,
        "compatibility_reason": None,
    }
    
    try:
        # First check if CUDA is available at all
        try:
            import numba.cuda as cuda_module
            if not hasattr(cuda_module, 'gpus'):
                info["compatibility_reason"] = "Numba CUDA not properly installed"
                return info
        except ImportError:
            info["compatibility_reason"] = "Numba CUDA module not available"
            return info
        
        # Try to detect GPUs
        try:
            gpus = cuda.gpus
            if len(gpus) == 0:
                info["compatibility_reason"] = "No CUDA GPU detected (CUDA drivers may not be installed)"
                return info
        except Exception as e:
            error_msg = str(e)
            if "CUDA driver" in error_msg or "driver" in error_msg.lower():
                info["compatibility_reason"] = f"CUDA driver error: {error_msg}"
            else:
                info["compatibility_reason"] = f"GPU detection failed: {error_msg}"
            return info
        
        # Check if we're in simulator mode (check environment variable first)
        import os
        is_simulator_env = os.environ.get('NUMBA_ENABLE_CUDASIM') == '1'
        
        # Get GPU device
        device = cuda.gpus[0]
        
        # Check if it's a simulator device
        is_simulator_device = 'Fake' in str(type(device)) or 'Simulator' in str(type(device))
        is_simulator = is_simulator_env or is_simulator_device
        
        # If simulator, mark as unavailable
        if is_simulator:
            info["available"] = False
            info["compatible"] = False
            if is_simulator_env:
                info["compatibility_reason"] = "CUDA simulator mode is enabled (NUMBA_ENABLE_CUDASIM=1). Unset this environment variable to use your real GPU."
            else:
                info["compatibility_reason"] = "Running in CUDA simulator mode. Install NVIDIA CUDA drivers and toolkit to use real GPU."
            info["device_name"] = "CUDA Simulator (No real GPU)"
            return info
        
        # Device name (real GPU)
        try:
            if hasattr(device, 'name'):
                if isinstance(device.name, bytes):
                    info["device_name"] = device.name.decode('utf-8')
                else:
                    info["device_name"] = str(device.name)
            else:
                info["device_name"] = "NVIDIA GPU"
        except:
            info["device_name"] = "NVIDIA GPU"
        
        # Compute capability (real GPU only - simulator already returned above)
        try:
            if hasattr(device, 'compute_capability'):
                cc = device.compute_capability
                info["compute_capability"] = (cc[0], cc[1])
                # Numba requires compute capability >= 3.5
                if cc[0] < 3 or (cc[0] == 3 and cc[1] < 5):
                    info["compatible"] = False
                    info["compatibility_reason"] = f"Compute capability {cc[0]}.{cc[1]} is below minimum required (3.5)"
                else:
                    info["compatible"] = True
            else:
                info["compatibility_reason"] = "Could not determine compute capability"
        except Exception as e:
            info["compatibility_reason"] = f"Could not determine compute capability: {str(e)}"
        
        # Memory info
        try:
            # Use device context to get memory info
            with device:
                meminfo = cuda.current_context().get_memory_info()
                info["total_memory_mb"] = int(meminfo.total // (1024 * 1024))
                info["free_memory_mb"] = int(meminfo.free // (1024 * 1024))
        except Exception as e:
            # Memory detection may fail in simulator mode or if context isn't available
            # This is not critical - GPU will still work
            pass
        
        # CUDA version
        try:
            from numba.cuda import cudadrv
            if hasattr(cudadrv, 'driver'):
                driver = cudadrv.driver
                if hasattr(driver, 'get_version'):
                    version_tuple = driver.get_version()
                    info["cuda_version"] = f"{version_tuple[0]}.{version_tuple[1]}"
        except:
            try:
                # Alternative method
                import numba.cuda.cudadrv.driver as drv
                version_tuple = drv.get_version()
                info["cuda_version"] = f"{version_tuple[0]}.{version_tuple[1]}"
            except:
                pass
        
        info["available"] = True
        
    except Exception as e:
        info["compatibility_reason"] = f"Error detecting GPU: {str(e)}"
    
    return info


# Removed _get_tp_mult device function - inlining TP multiplier access directly

# CUDA device functions (must be defined before CUDA kernel)
# Note: We inline rounding logic in the kernel instead of using a device function
# to avoid compilation issues with complex rounding logic


@cuda.jit(device=True)
def _round_to_tick_cuda(price, tick_size):
    """Round price to nearest tick boundary (CUDA device function)."""
    if tick_size <= 0.0:
        return price
    ratio = price / tick_size
    if ratio >= 0.0:
        rounded = _math.floor(ratio + 0.5) * tick_size
    else:
        rounded = _math.floor(ratio - 0.5) * tick_size
    return rounded


@cuda.jit(device=True)
def _calc_trade_pnl_cuda(entry_price, exit_price, quantity, is_long, point_value, commission):
    """Calculate PnL for a single sub-trade (one TP level) (CUDA device function)."""
    if is_long:
        raw = (exit_price - entry_price) * quantity * point_value
    else:
        raw = (entry_price - exit_price) * quantity * point_value
    return raw - 2.0 * commission * quantity


@cuda.jit
def backtest_kernel_cuda(
    # ── Bar data (shared read-only, device arrays) ──
    bar_open, bar_high, bar_low, bar_close, bar_volume,
    bar_hour, bar_minute, bar_second, bar_date_int, session_id, bar_epoch,
    # ── Indicator arrays (shared read-only, device arrays) ──
    ind_fast_ema, ind_slow_ema, ind_range_ema,
    ind_atr, ind_atr_smooth, ind_adx, ind_adx_smooth, ind_rsi,
    # ── Parameters (2D arrays: [n_evals, N_PARAMS]) ──
    int_params_batch, float_params_batch, bool_params_batch,
    # ── Output arrays (one row per eval) ──
    output_n_trades, output_total_pnl, output_max_dd,
    output_trade_pnls, output_trade_epochs, output_trade_is_long,
    # ── Constants ──
    n_bars, n_evals, min_bars, max_trades_per_eval,
):
    """
    CUDA kernel: runs one backtest per thread.
    
    Each thread (eval_idx) processes all bars sequentially using its own
    parameter set from the batch arrays.
    """
    eval_idx = cuda.grid(1)  # Thread index = evaluation index
    
    if eval_idx >= n_evals:
        return  # Out of bounds
    
    # ── Extract parameters for this evaluation ──
    int_p = int_params_batch[eval_idx]
    float_p = float_params_batch[eval_idx]
    bool_p = bool_params_batch[eval_idx]
    
    # Extract all parameters (same as CPU kernel)
    # In CUDA, array indexing returns the correct type directly
    contracts = int_p[P_CONTRACTS]
    num_tp = int_p[P_NUM_TP]
    start_hour_ct = int_p[P_START_HOUR_CT]
    start_min = int_p[P_START_MIN]
    range_minutes = int_p[P_RANGE_MINUTES]
    end_hour_ct = int_p[P_END_HOUR_CT]
    end_min = int_p[P_END_MIN]
    last_entry_hour_ct = int_p[P_LAST_ENTRY_HOUR_CT]
    last_entry_min = int_p[P_LAST_ENTRY_MIN]
    trailing_tp_level = int_p[P_TRAILING_TP_LEVEL]
    be_cushion_ticks = int_p[P_BE_CUSHION_TICKS]
    max_consec_losses = int_p[P_MAX_CONSEC_LOSSES]
    slippage_ticks = int_p[P_SLIPPAGE_TICKS]
    delay_after_loss_min = int_p[P_DELAY_AFTER_LOSS_MIN]
    
    # TP multipliers (use individual variables for CUDA compatibility)
    tp_mults_0 = float_p[F_ATR_MULT_TP1]
    tp_mults_1 = float_p[F_ATR_MULT_TP2]
    tp_mults_2 = float_p[F_ATR_MULT_TP3]
    tp_mults_3 = float_p[F_ATR_MULT_TP4]
    tp_mults_4 = float_p[F_ATR_MULT_TP5]
    atr_mult_sl = float_p[F_ATR_MULT_SL]
    trailing_atr_mult = float_p[F_TRAILING_ATR_MULT]
    max_daily_dd = float_p[F_MAX_DAILY_DD]
    stop_after_profit = float_p[F_STOP_AFTER_PROFIT]
    ema_slope_thresh = float_p[F_EMA_SLOPE_THRESH]
    tick_size = float_p[F_TICK_SIZE]
    point_value = float_p[F_POINT_VALUE]
    commission = float_p[F_COMMISSION]
    adx_minimum = float_p[F_ADX_MINIMUM]
    long_min_rsi = float_p[F_LONG_MIN_RSI]
    short_max_rsi = float_p[F_SHORT_MAX_RSI]
    
    allow_trade_in_range = bool_p[B_ALLOW_TRADE_IN_RANGE] != 0
    enable_be = bool_p[B_ENABLE_BE] != 0
    allow_reversal = bool_p[B_ALLOW_REVERSAL] != 0
    enable_trailing = bool_p[B_ENABLE_TRAILING] != 0
    require_orb = bool_p[B_REQUIRE_ORB] != 0
    reverse_on_opposite = bool_p[B_REVERSE_ON_OPPOSITE] != 0
    enable_vwap_early_exit = bool_p[B_ENABLE_VWAP_EARLY_EXIT] != 0
    use_vwap_stddev = bool_p[B_USE_VWAP_STDDEV_FILTER] != 0
    use_adx_filter = bool_p[B_USE_ADX_FILTER] != 0
    use_rsi_filter = bool_p[B_USE_RSI_FILTER] != 0
    enable_consec_loss_stop = bool_p[B_ENABLE_CONSEC_LOSS_STOP] != 0
    
    # Time as minutes from midnight
    start_tod = start_hour_ct * 60 + start_min
    end_tod = end_hour_ct * 60 + end_min
    last_entry_tod = last_entry_hour_ct * 60 + last_entry_min
    build_end_tod = start_tod + range_minutes
    
    slip = slippage_ticks * tick_size
    slope_threshold = ema_slope_thresh * tick_size
    size_each = contracts // num_tp
    
    # ── Position state (per-thread, private) ──
    position = 0
    position_qty = 0
    realized_pnl = 0.0
    entry_price = 0.0
    stop_price = 0.0
    entry_atr = 0.0
    is_trailing_active = False
    daily_pnl_start = 0.0
    daily_dd_breached = False
    profit_target_reached = False
    break_even_applied = False
    
    # TP/SL state arrays (per-thread) - use cuda.local.array() for CUDA
    tp_entry = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_target = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_sl = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_qty = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_filled = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_is_initial_sl = cuda.local.array(MAX_TP, dtype=types.float64)
    tp_hit_as_win = cuda.local.array(MAX_TP, dtype=types.float64)
    # Initialize all arrays manually
    for j in range(MAX_TP):
        tp_entry[j] = 0.0
        tp_target[j] = 0.0
        tp_sl[j] = 0.0
        tp_qty[j] = 0.0
        tp_filled[j] = 0.0
        tp_is_initial_sl[j] = 1.0  # Initialize to 1.0 (ones)
        tp_hit_as_win[j] = 0.0
    
    # Trade tracking
    n_trades = 0
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    trade_entry_realized_pnl = 0.0
    current_trade_lost = False
    any_reversed = False
    
    # Session state
    prev_session = -1
    range_high = -1e18
    range_low = 1e18
    range_active = False
    range_locked = False
    range_start_bar = -1
    has_broken_out = False
    
    # VWAP state (inline computation)
    vwap_session_date = -1
    vwap_cum_pv = 0.0
    vwap_cum_vol = 0.0
    vwap_cum_pv_sq = 0.0
    vwap_val = np.nan
    vwap_u2 = np.nan
    vwap_l2 = np.nan
    
    # Consecutive loss tracking
    consec_losses = 0
    last_loss_epoch = -1e18
    consec_loss_stop = False
    
    # MACD state
    macd = 0.0
    prev_macd = 0.0
    
    # ── Main bar loop (same logic as CPU kernel) ──
    for i in range(n_bars):
        h = bar_hour[i]
        m = bar_minute[i]
        now_tod = h * 60 + m
        
        # Session detection
        sid = session_id[i]
        is_new_session = (sid != prev_session)
        prev_session = sid
        
        # Check TP/SL fills BEFORE OnBarUpdate
        if position != 0 and i > 0:
            bar_h = bar_high[i]
            bar_l = bar_low[i]
            bar_o = bar_open[i]
            bar_c = bar_close[i]
            
            # Two-pass fill detection - use cuda.local.array() for CUDA
            fill_type = cuda.local.array(MAX_TP, dtype=types.float64)
            fill_price = cuda.local.array(MAX_TP, dtype=types.float64)
            # Initialize to zero manually
            for k in range(MAX_TP):
                fill_type[k] = 0.0
                fill_price[k] = 0.0
            
            for j in range(num_tp):
                if tp_filled[j] != 0:
                    continue
                sl_p = tp_sl[j]
                tp_p = tp_target[j]
                
                if position == 1:
                    sl_hit = bar_l <= sl_p
                    tp_hit = bar_h >= tp_p
                else:
                    sl_hit = bar_h >= sl_p
                    tp_hit = bar_l <= tp_p
                
                if sl_hit and tp_hit:
                    if position == 1:
                        if bar_o <= sl_p:
                            tp_hit = False
                        elif bar_o >= tp_p:
                            sl_hit = False
                        else:
                            tp_hit = False
                    else:
                        if bar_o >= sl_p:
                            tp_hit = False
                        elif bar_o <= tp_p:
                            sl_hit = False
                        else:
                            tp_hit = False
                
                if sl_hit:
                    fill_type[j] = 1
                    # Slippage on stop fills (match CPU kernel)
                    if position == 1:
                        fill_price[j] = sl_p - slip
                    else:
                        fill_price[j] = sl_p + slip
                elif tp_hit:
                    fill_type[j] = 2
                    fill_price[j] = tp_p  # No slippage on limit fills
            
            # Execute fills (SL first, then TP)
            for j in range(num_tp):
                if fill_type[j] == 1:  # SL
                    pnl = _calc_trade_pnl_cuda(tp_entry[j], fill_price[j], tp_qty[j],
                                          position == 1, point_value, commission)
                    realized_pnl += pnl
                    tp_filled[j] = 1
                    position_qty -= tp_qty[j]
                    if pnl < 0:
                        last_loss_epoch = bar_epoch[i]
                    if enable_trailing and is_trailing_active:
                        for k in range(num_tp):
                            if tp_filled[k] == 0:
                                tp_is_initial_sl[k] = 0
            
            for j in range(num_tp):
                if fill_type[j] == 2:  # TP
                    pnl = _calc_trade_pnl_cuda(tp_entry[j], fill_price[j], tp_qty[j],
                                          position == 1, point_value, commission)
                    realized_pnl += pnl
                    tp_filled[j] = 1
                    tp_hit_as_win[j] = 1
                    position_qty -= tp_qty[j]
                    
                    tp_level = j + 1
                    if enable_be:
                        cushion = be_cushion_ticks * tick_size
                        for k in range(num_tp):
                            if k == j or tp_filled[k] != 0:
                                continue
                            ep = tp_entry[k]
                            if position == 1:
                                # Round to tick (match CPU kernel)
                                be_price = _round_to_tick_cuda(ep + cushion, tick_size)
                                current_sl_k = tp_sl[k]
                                be_is_better = be_price > current_sl_k
                                is_valid = be_price > 0.0 and be_price < bar_c
                            else:
                                # Round to tick (match CPU kernel)
                                be_price = _round_to_tick_cuda(ep - cushion, tick_size)
                                current_sl_k = tp_sl[k]
                                be_is_better = be_price < current_sl_k
                                is_valid = be_price > 0.0 and be_price > bar_c
                            if is_valid and be_is_better:
                                tp_sl[k] = be_price
                                tp_is_initial_sl[k] = 0
                                break_even_applied = True
                    
                    if enable_trailing and trailing_tp_level > 0:
                        if tp_level >= trailing_tp_level:
                            is_trailing_active = True
                    if enable_trailing and is_trailing_active:
                        for k in range(num_tp):
                            if tp_filled[k] == 0:
                                tp_is_initial_sl[k] = 0
            
            # Check if position fully closed
            all_filled = True
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    all_filled = False
                    break
            
            if all_filled and position != 0:
                act_pnl = realized_pnl - trade_entry_realized_pnl
                any_initial_sl_loss = False
                if not (enable_trailing and is_trailing_active):
                    for j in range(num_tp):
                        # Simplify conditional for CUDA compatibility
                        exit_p = fill_price[j] if fill_type[j] != 0 else tp_sl[j]
                        sub_pnl = _calc_trade_pnl_cuda(tp_entry[j], exit_p, tp_qty[j],
                                                  position == 1, point_value, commission)
                        if sub_pnl < 0 and tp_is_initial_sl[j] != 0:
                            any_initial_sl_loss = True
                
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                
                if act_pnl > 0:
                    if consec_losses > 0:
                        consec_losses = 0
                elif act_pnl < 0 and (any_initial_sl_loss or any_reversed):
                    if enable_consec_loss_stop and not current_trade_lost:
                        consec_losses += 1
                        current_trade_lost = True
                        if consec_losses >= max_consec_losses:
                            consec_loss_stop = True
                
                position = 0
                position_qty = 0
                current_trade_lost = False
                any_reversed = False
            
            daily_dd_breached = False
            profit_target_reached = False
        
        # ── Realtime drawdown check ──
        if position != 0 and i > 0:
            bar_c = bar_close[i]
            realized_d = realized_pnl - daily_pnl_start
            # Unrealized PnL
            unrl = 0.0
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * tp_qty[j] * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * tp_qty[j] * point_value
            total_d = realized_d + unrl
            
            # Daily drawdown - explicit comparison for CUDA
            if total_d < 0.0:
                daily_loss = -total_d
            else:
                daily_loss = 0.0
            if daily_loss >= max_daily_dd and not daily_dd_breached:
                daily_dd_breached = True
                # Exit position (force close)
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                
                # Record completed trade (total PnL including partial fills)
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                
                position = 0
                position_qty = 0
            
            # Profit target (realtime) - explicit comparison for CUDA
            elif stop_after_profit > 0 and not profit_target_reached:
                if total_d > 0.0:
                    total_profit = total_d
                else:
                    total_profit = 0.0
                if total_profit >= stop_after_profit:
                    profit_target_reached = True
                    # Exit position
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            if position == 1:
                                ep = bar_c - slip
                            else:
                                ep = bar_c + slip
                            pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades_per_eval:
                        output_trade_pnls[eval_idx, n_trades] = act_pnl
                        output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                        output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                    position = 0
                    position_qty = 0
        
        # ── Phase 1 session reset ──
        if is_new_session:
            # Safety close any open position
            if position != 0:
                bar_c = bar_close[i]
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                position = 0
                position_qty = 0
            
            daily_pnl_start = realized_pnl
            if require_orb:
                range_high = -1e18
                range_low = 1e18
                range_active = False
                range_locked = False
                range_start_bar = -1
                has_broken_out = False
            is_trailing_active = enable_trailing and trailing_tp_level == 0
            consec_losses = 0
            last_loss_epoch = -1e18
            consec_loss_stop = False
            profit_target_reached = False
            break_even_applied = False
            daily_dd_breached = False
            for j in range(MAX_TP):
                tp_filled[j] = 0
                tp_is_initial_sl[j] = 1
                tp_hit_as_win[j] = 0
        
        # ── If drawdown/profit breached, skip ──
        if daily_dd_breached:
            continue
        if stop_after_profit > 0 and profit_target_reached:
            continue
        
        # Min bars check
        if i < min_bars:
            continue
        
        # Check indicators valid (use _math.isnan for CUDA compatibility)
        if (_math.isnan(ind_fast_ema[i]) or _math.isnan(ind_slow_ema[i])
                or _math.isnan(ind_atr[i]) or _math.isnan(ind_atr_smooth[i])
                or _math.isnan(ind_adx[i]) or _math.isnan(ind_adx_smooth[i])):
            continue
        
        # Inline VWAP update (same as CPU kernel)
        bar_tod = now_tod
        if bar_tod >= start_tod:
            expected_session = bar_date_int[i]
        else:
            expected_session = bar_date_int[i] - 1
        
        if expected_session != vwap_session_date:
            vwap_session_date = expected_session
            vwap_cum_pv = 0.0
            vwap_cum_vol = 0.0
            vwap_cum_pv_sq = 0.0
        
        typical = (bar_high[i] + bar_low[i] + bar_close[i]) / 3.0
        vol = bar_volume[i] if bar_volume[i] > 0 else 1.0
        
        vwap_cum_pv += typical * vol
        vwap_cum_vol += vol
        vwap_cum_pv_sq += typical * typical * vol
        
        if vwap_cum_vol > 0:
            v = vwap_cum_pv / vwap_cum_vol
            ex2 = vwap_cum_pv_sq / vwap_cum_vol
            variance = ex2 - v * v
            if variance < 0:
                variance = 0.0
            std = variance ** 0.5
            vwap_val = v
            vwap_u2 = v + 2.0 * std
            vwap_l2 = v - 2.0 * std
        
        if _math.isnan(vwap_val) or _math.isnan(vwap_u2) or _math.isnan(vwap_l2):
            continue
        
        # Trailing stops (same logic as CPU kernel)
        if position != 0:
            bar_c = bar_close[i]
            if enable_vwap_early_exit:
                for j in range(num_tp):
                    if tp_filled[j] != 0:
                        continue
                    current_sl_j = tp_sl[j]
                    is_long_pos = position == 1
                    if is_long_pos:
                        has_be = tp_is_initial_sl[j] == 0
                        if has_be:
                            be_p = tp_entry[j] + be_cushion_ticks * tick_size
                            should_update = vwap_val > be_p and vwap_val < bar_c
                        else:
                            should_update = vwap_val > current_sl_j and vwap_val < bar_c
                        if should_update:
                            # Round to tick (match CPU kernel)
                            tp_sl[j] = _round_to_tick_cuda(vwap_val, tick_size)
                            tp_is_initial_sl[j] = 0
                    else:
                        has_be = tp_is_initial_sl[j] == 0
                        if has_be:
                            # Round to tick (match CPU kernel)
                            be_p = _round_to_tick_cuda(tp_entry[j] - be_cushion_ticks * tick_size, tick_size)
                            should_update = vwap_val < be_p and vwap_val > bar_c
                        else:
                            should_update = vwap_val < current_sl_j and vwap_val > bar_c
                        if should_update:
                            # Round to tick (match CPU kernel)
                            tp_sl[j] = _round_to_tick_cuda(vwap_val, tick_size)
                            tp_is_initial_sl[j] = 0
            
            if enable_trailing and is_trailing_active:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        tp_is_initial_sl[j] = 0
                
                required_tp_hit = False
                if trailing_tp_level == 0:
                    required_tp_hit = True
                else:
                    for j in range(num_tp):
                        if tp_hit_as_win[j] != 0 and (j + 1) >= trailing_tp_level:
                            required_tp_hit = True
                            break
                
                if required_tp_hit:
                    atr_val = ind_atr[i] * trailing_atr_mult
                    if position == 1:
                        # Use explicit comparison instead of max() for CUDA, then round
                        if stop_price > bar_c - atr_val:
                            new_stop_raw = stop_price
                        else:
                            new_stop_raw = bar_c - atr_val
                        new_stop = _round_to_tick_cuda(new_stop_raw, tick_size)
                        is_valid = new_stop < bar_c
                    else:
                        # Use explicit comparison instead of min() for CUDA, then round
                        if stop_price < bar_c + atr_val:
                            new_stop_raw = stop_price
                        else:
                            new_stop_raw = bar_c + atr_val
                        new_stop = _round_to_tick_cuda(new_stop_raw, tick_size)
                        is_valid = new_stop > bar_c
                    
                    if new_stop != stop_price and is_valid:
                        stop_price = new_stop
                        for j in range(num_tp):
                            if tp_filled[j] == 0:
                                tp_sl[j] = stop_price
        
        # Phase 2 session reset
        if is_new_session:
            daily_pnl_start = realized_pnl
            if require_orb:
                range_high = -1e18
                range_low = 1e18
                range_active = False
                range_locked = False
                range_start_bar = -1
                has_broken_out = False
            is_trailing_active = enable_trailing and trailing_tp_level == 0
            consec_losses = 0
            last_loss_epoch = -1e18
            consec_loss_stop = False
            profit_target_reached = False
            break_even_applied = False
            for j in range(MAX_TP):
                tp_filled[j] = 0
                tp_is_initial_sl[j] = 1
                tp_hit_as_win[j] = 0
        
        if enable_consec_loss_stop and consec_loss_stop:
            continue
        
        if stop_after_profit > 0 and profit_target_reached:
            continue
        
        # Bar-level daily drawdown check
        real_t = realized_pnl - daily_pnl_start
        bar_c = bar_close[i]
        unrl = 0.0
        if position != 0:
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * tp_qty[j] * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * tp_qty[j] * point_value
        total_session = real_t + unrl
        # Use explicit comparisons instead of min/max for CUDA
        if total_session < 0.0:
            loss_d = -total_session
        else:
            loss_d = 0.0
        if total_session > 0.0:
            profit_d = total_session
        else:
            profit_d = 0.0
        
        if loss_d >= max_daily_dd:
            daily_dd_breached = True
            if position != 0:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        if stop_after_profit > 0 and profit_d >= stop_after_profit and not profit_target_reached:
            profit_target_reached = True
            if position != 0:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        # Time window check
        if start_tod < end_tod:
            in_time_window = now_tod >= start_tod and now_tod < end_tod
        else:
            in_time_window = now_tod >= start_tod or now_tod < end_tod
        
        if not in_time_window:
            if position != 0:
                for j in range(num_tp):
                    if tp_filled[j] == 0:
                        if position == 1:
                            ep = bar_c - slip
                        else:
                            ep = bar_c + slip
                        pnl = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                              position == 1, point_value, commission)
                        realized_pnl += pnl
                        tp_filled[j] = 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades_per_eval:
                    output_trade_pnls[eval_idx, n_trades] = act_pnl
                    output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                    output_trade_is_long[eval_idx, n_trades] = 1 if position == 1 else 0
                n_trades += 1
                cum_pnl += act_pnl
                if cum_pnl > peak_pnl:
                    peak_pnl = cum_pnl
                dd = peak_pnl - cum_pnl
                if dd > max_dd:
                    max_dd = dd
                position = 0
                position_qty = 0
            continue
        
        # MACD update
        prev_macd = macd
        macd = ind_fast_ema[i] - ind_slow_ema[i]
        
        # ORB range building
        if require_orb and not range_locked:
            if now_tod >= start_tod and now_tod < build_end_tod:
                if not range_active:
                    range_start_bar = i
                range_active = True
                if bar_high[i] > range_high:
                    range_high = bar_high[i]
                if bar_low[i] < range_low:
                    range_low = bar_low[i]
                continue
            if range_active and now_tod >= build_end_tod:
                range_locked = True
                if range_high <= -1e17 or range_low >= 1e17:
                    range_high = -1e18
                    range_low = 1e18
                    for k in range(range_start_bar, i + 1):
                        if bar_high[k] > range_high:
                            range_high = bar_high[k]
                        if bar_low[k] < range_low:
                            range_low = bar_low[k]
            continue
        
        # Yellow candle / breakout detection
        if require_orb:
            range_ema_cross_long = ind_range_ema[i] > range_high
            range_ema_cross_short = ind_range_ema[i] < range_low
            if (range_ema_cross_long or range_ema_cross_short) and range_locked and not has_broken_out:
                has_broken_out = True
        
        # Entry signal evaluation
        price = bar_close[i]
        bar_c = bar_close[i]  # Define bar_c for use in reversal entry section
        if require_orb and not range_locked:
            continue
        
        orb_ok = (range_locked and has_broken_out) if require_orb else True
        
        if start_tod < end_tod:
            within_last_entry = now_tod <= last_entry_tod
        else:
            if now_tod >= start_tod:
                within_last_entry = (last_entry_tod >= start_tod and now_tod <= last_entry_tod) or (last_entry_tod < start_tod)
            else:
                within_last_entry = now_tod <= last_entry_tod
        
        can_enter_after_loss = True
        if delay_after_loss_min > 0 and last_loss_epoch > -1e17:
            if (bar_epoch[i] - last_loss_epoch) / 60.0 < delay_after_loss_min:
                can_enter_after_loss = False
        
        fast_ema_slope = ind_fast_ema[i] - ind_fast_ema[i - 1]
        slow_ema_slope = ind_slow_ema[i] - ind_slow_ema[i - 1]
        
        within_vwap_2std = True
        if use_vwap_stddev:
            within_vwap_2std = (price <= vwap_u2 and price >= vwap_l2)
        
        # VIX filter (GPU: not implemented yet, always pass)
        vix_ok = True
        
        # Entry conditions (match CPU kernel exactly)
        if orb_ok and position == 0 and within_last_entry and can_enter_after_loss and vix_ok:
            if require_orb:
                above = price > range_high
                below = price < range_low
                r_above = ind_range_ema[i] > range_high
                r_below = ind_range_ema[i] < range_low
            else:
                above = False
                below = False
                r_above = False
                r_below = False
            
            price_above_vwap = price > vwap_val
            price_below_vwap = price < vwap_val
            
            fast_slope_long = fast_ema_slope > slope_threshold
            fast_slope_short = fast_ema_slope < -slope_threshold
            slow_slope_long = slow_ema_slope > slope_threshold
            slow_slope_short = slow_ema_slope < -slope_threshold
            ema_slope_long = fast_slope_long and slow_slope_long
            ema_slope_short = fast_slope_short and slow_slope_short
            bullish_zone = ind_fast_ema[i] > ind_slow_ema[i]
            bearish_zone = ind_fast_ema[i] < ind_slow_ema[i]
            
            if not require_orb:
                can_trade = True
            elif allow_trade_in_range:
                can_trade = True
            else:
                can_trade = above or below
            
            if can_trade:
                adx_ok = (ind_adx_smooth[i] >= adx_minimum) if use_adx_filter else True
                long_vwap_ok = True if allow_reversal else price_above_vwap
                short_vwap_ok = True if allow_reversal else price_below_vwap
                
                rsi_ok = True
                if use_rsi_filter:
                    rsi_val = ind_rsi[i]
                    if _math.isnan(rsi_val):
                        rsi_ok = False
                
                if not require_orb:
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        # ENTER LONG
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] + slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] + slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Inline rounding: round((val) / tick_size) * tick_size
                            val = signal_price + tp_mult * entry_atr_val
                            ratio = val / tick_size
                            if ratio >= 0:
                                rounded = _math.floor(ratio + 0.5) * tick_size
                            else:
                                rounded = _math.floor(ratio - 0.5) * tick_size
                            tp_target[j] = rounded
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                    
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        # ENTER SHORT
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] - slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] - slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Inline rounding: round((val) / tick_size) * tick_size
                            val = signal_price - tp_mult * entry_atr_val
                            ratio = val / tick_size
                            if ratio >= 0:
                                rounded = _math.floor(ratio + 0.5) * tick_size
                            else:
                                rounded = _math.floor(ratio - 0.5) * tick_size
                            tp_target[j] = rounded
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                
                elif allow_trade_in_range:
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] + slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] + slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Inline rounding: round((val) / tick_size) * tick_size
                            val = signal_price + tp_mult * entry_atr_val
                            ratio = val / tick_size
                            if ratio >= 0:
                                rounded = _math.floor(ratio + 0.5) * tick_size
                            else:
                                rounded = _math.floor(ratio - 0.5) * tick_size
                            tp_target[j] = rounded
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] - slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] - slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Inline rounding: round((val) / tick_size) * tick_size
                            val = signal_price - tp_mult * entry_atr_val
                            ratio = val / tick_size
                            if ratio >= 0:
                                rounded = _math.floor(ratio + 0.5) * tick_size
                            else:
                                rounded = _math.floor(ratio - 0.5) * tick_size
                            tp_target[j] = rounded
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
                
                else:
                    # ORB required, not allow_trade_in_range
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and above and r_above and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                            signal_price = bar_close[i]
                            if i + 1 < n_bars:
                                fill_p = bar_open[i + 1] + slip
                                fill_epoch = bar_epoch[i + 1]
                            else:
                                fill_p = bar_close[i] + slip
                                fill_epoch = bar_epoch[i]
                            entry_price = fill_p
                            entry_atr_val = ind_atr[i]
                            # Round to tick (match CPU kernel)
                            stop_price = _round_to_tick_cuda(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                            position = 1
                            position_qty = size_each * num_tp
                            trade_entry_realized_pnl = realized_pnl
                            current_trade_lost = False
                            any_reversed = False
                            for j in range(num_tp):
                                tp_entry[j] = fill_p
                                if j == 0:
                                    tp_mult = tp_mults_0
                                elif j == 1:
                                    tp_mult = tp_mults_1
                                elif j == 2:
                                    tp_mult = tp_mults_2
                                elif j == 3:
                                    tp_mult = tp_mults_3
                                else:
                                    tp_mult = tp_mults_4
                                # Inline rounding: round((val) / tick_size) * tick_size
                                val = signal_price + tp_mult * entry_atr_val
                                ratio = val / tick_size
                                if ratio >= 0:
                                    rounded = _math.floor(ratio + 0.5) * tick_size
                                else:
                                    rounded = _math.floor(ratio - 0.5) * tick_size
                                tp_target[j] = rounded
                                tp_sl[j] = stop_price
                                tp_qty[j] = size_each
                                tp_filled[j] = 0
                                tp_is_initial_sl[j] = 1
                                tp_hit_as_win[j] = 0
                            for j in range(num_tp, MAX_TP):
                                tp_filled[j] = 1
                            if enable_trailing and trailing_tp_level == 0:
                                is_trailing_active = True
                            continue
                    elif adx_ok and below and r_below and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                            signal_price = bar_close[i]
                            if i + 1 < n_bars:
                                fill_p = bar_open[i + 1] - slip
                                fill_epoch = bar_epoch[i + 1]
                            else:
                                fill_p = bar_close[i] - slip
                                fill_epoch = bar_epoch[i]
                            entry_price = fill_p
                            entry_atr_val = ind_atr[i]
                            # Round to tick (match CPU kernel)
                            stop_price = _round_to_tick_cuda(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                            position = -1
                            position_qty = size_each * num_tp
                            trade_entry_realized_pnl = realized_pnl
                            current_trade_lost = False
                            any_reversed = False
                            for j in range(num_tp):
                                tp_entry[j] = fill_p
                                if j == 0:
                                    tp_mult = tp_mults_0
                                elif j == 1:
                                    tp_mult = tp_mults_1
                                elif j == 2:
                                    tp_mult = tp_mults_2
                                elif j == 3:
                                    tp_mult = tp_mults_3
                                else:
                                    tp_mult = tp_mults_4
                                # Inline rounding: round((val) / tick_size) * tick_size
                                val = signal_price - tp_mult * entry_atr_val
                                ratio = val / tick_size
                                if ratio >= 0:
                                    rounded = _math.floor(ratio + 0.5) * tick_size
                                else:
                                    rounded = _math.floor(ratio - 0.5) * tick_size
                                tp_target[j] = rounded
                                tp_sl[j] = stop_price
                                tp_qty[j] = size_each
                                tp_filled[j] = 0
                                tp_is_initial_sl[j] = 1
                                tp_hit_as_win[j] = 0
                            for j in range(num_tp, MAX_TP):
                                tp_filled[j] = 1
                            if enable_trailing and trailing_tp_level == 0:
                                is_trailing_active = True
                            continue
                    elif adx_ok and below and r_below and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] - slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] - slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Inline rounding: round((val) / tick_size) * tick_size
                            val = signal_price - tp_mult * entry_atr_val
                            ratio = val / tick_size
                            if ratio >= 0:
                                rounded = _math.floor(ratio + 0.5) * tick_size
                            else:
                                rounded = _math.floor(ratio - 0.5) * tick_size
                            tp_target[j] = rounded
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                        continue
        
        # ─── Reverse on opposite signal ───
        if reverse_on_opposite and position != 0:
            tp1_hit = tp_hit_as_win[0] != 0
            if not tp1_hit:
                price_above_vwap = price > vwap_val
                price_below_vwap = price < vwap_val
                within_vwap_2std_opp = (price <= vwap_u2 and price >= vwap_l2) if use_vwap_stddev else True
                ema_slope_long_opp = (fast_ema_slope > slope_threshold) and (slow_ema_slope > slope_threshold)
                ema_slope_short_opp = (fast_ema_slope < -slope_threshold) and (slow_ema_slope < -slope_threshold)
                bullish_zone_o = ind_fast_ema[i] > ind_slow_ema[i]
                bearish_zone_o = ind_fast_ema[i] < ind_slow_ema[i]
                
                if require_orb:
                    above_o = price > range_high
                    below_o = price < range_low
                    r_above_o = ind_range_ema[i] > range_high
                    r_below_o = ind_range_ema[i] < range_low
                else:
                    above_o = False
                    below_o = False
                    r_above_o = False
                    r_below_o = False
                
                can_trade_o = (not require_orb) or allow_trade_in_range or (above_o or below_o)
                adx_ok_o = (ind_adx_smooth[i] >= adx_minimum) if use_adx_filter else True
                long_vwap_ok_o = True if allow_reversal else price_above_vwap
                short_vwap_ok_o = True if allow_reversal else price_below_vwap
                
                rsi_ok_o = True
                if use_rsi_filter and _math.isnan(ind_rsi[i]):
                    rsi_ok_o = False
                
                opposite_signal = False
                
                if position == 1:
                    if can_trade_o:
                        short_rsi_ok_o = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                        if not require_orb:
                            if adx_ok_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                        elif allow_trade_in_range:
                            if adx_ok_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                        else:
                            if adx_ok_o and below_o and r_below_o and short_vwap_ok_o and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone_o and rsi_ok_o and short_rsi_ok_o:
                                opposite_signal = True
                elif position == -1:
                    if can_trade_o:
                        long_rsi_ok_o = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                        if not require_orb:
                            if adx_ok_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                        elif allow_trade_in_range:
                            if adx_ok_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                        else:
                            if adx_ok_o and above_o and r_above_o and long_vwap_ok_o and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone_o and rsi_ok_o and long_rsi_ok_o:
                                opposite_signal = True
                
                if opposite_signal and vix_ok:
                    any_reversed = True
                    old_pos = position
                    # Exit current position
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            if position == 1:
                                ep = bar_c - slip
                            else:
                                ep = bar_c + slip
                            pnl_r = _calc_trade_pnl_cuda(tp_entry[j], ep, tp_qty[j],
                                                    position == 1, point_value, commission)
                            realized_pnl += pnl_r
                            tp_filled[j] = 1
                            if pnl_r < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades_per_eval:
                        output_trade_pnls[eval_idx, n_trades] = act_pnl
                        output_trade_epochs[eval_idx, n_trades] = bar_epoch[i]
                        output_trade_is_long[eval_idx, n_trades] = 1 if old_pos == 1 else 0
                    n_trades += 1
                    cum_pnl += act_pnl
                    if cum_pnl > peak_pnl:
                        peak_pnl = cum_pnl
                    dd = peak_pnl - cum_pnl
                    if dd > max_dd:
                        max_dd = dd
                    
                    # Enter opposite position
                    trade_entry_realized_pnl = realized_pnl
                    current_trade_lost = False
                    if old_pos == 1:
                        # Enter short
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] - slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] - slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Round to tick (match CPU kernel)
                            tp_target[j] = _round_to_tick_cuda(signal_price - tp_mult * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                    else:
                        # Enter long
                        signal_price = bar_close[i]
                        if i + 1 < n_bars:
                            fill_p = bar_open[i + 1] + slip
                            fill_epoch = bar_epoch[i + 1]
                        else:
                            fill_p = bar_close[i] + slip
                            fill_epoch = bar_epoch[i]
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        # Round to tick (match CPU kernel)
                        stop_price = _round_to_tick_cuda(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
                            if j == 0:
                                tp_mult = tp_mults_0
                            elif j == 1:
                                tp_mult = tp_mults_1
                            elif j == 2:
                                tp_mult = tp_mults_2
                            elif j == 3:
                                tp_mult = tp_mults_3
                            else:
                                tp_mult = tp_mults_4
                            # Round to tick (match CPU kernel)
                            tp_target[j] = _round_to_tick_cuda(signal_price + tp_mult * entry_atr_val, tick_size)
                            tp_sl[j] = stop_price
                            tp_qty[j] = size_each
                            tp_filled[j] = 0
                            tp_is_initial_sl[j] = 1
                            tp_hit_as_win[j] = 0
                        for j in range(num_tp, MAX_TP):
                            tp_filled[j] = 1
                        if enable_trailing and trailing_tp_level == 0:
                            is_trailing_active = True
                    continue
    
    # Write final results
    output_n_trades[eval_idx] = n_trades
    output_total_pnl[eval_idx] = realized_pnl
    output_max_dd[eval_idx] = max_dd


def run_gpu_batch_backtest(bar_arrays, ind_arrays, 
                           int_params_batch, float_params_batch, bool_params_batch,
                           min_bars, d_bar_arrays=None, d_ind_arrays=None):
    """
    Run multiple backtests in parallel on GPU using CUDA kernel.
    
    Args:
        bar_arrays: dict of bar arrays (shared across all backtests)
        ind_arrays: dict of indicator arrays (shared across all backtests)
        int_params_batch: 2D array [n_evals, N_INT_PARAMS] - one row per evaluation
        float_params_batch: 2D array [n_evals, N_FLOAT_PARAMS]
        bool_params_batch: 2D array [n_evals, N_BOOL_PARAMS]
        min_bars: int
        d_bar_arrays: optional pre-allocated device dict for bar arrays (skip copy)
        d_ind_arrays: optional pre-allocated device dict for ind arrays (skip copy)
    
    Returns:
        List of result dicts (same format as run_fast_backtest)
    """
    if not is_gpu_available():
        raise RuntimeError("CUDA GPU not available")
    
    n_evals = len(int_params_batch)
    n_bars = len(bar_arrays['open'])
    max_trades_per_eval = 50000  # Reasonable upper bound
    
    # Use resident device arrays if provided, else copy from host
    if d_bar_arrays is not None:
        d_bar_open, d_bar_high, d_bar_low, d_bar_close, d_bar_volume = d_bar_arrays['open'], d_bar_arrays['high'], d_bar_arrays['low'], d_bar_arrays['close'], d_bar_arrays['volume']
        d_bar_hour, d_bar_minute, d_bar_second = d_bar_arrays['hour'], d_bar_arrays['minute'], d_bar_arrays['second']
        d_bar_date_int, d_session_id, d_bar_epoch = d_bar_arrays['date_int'], d_bar_arrays['session_id'], d_bar_arrays['epoch']
    else:
        d_bar_open = cuda.to_device(bar_arrays['open'])
        d_bar_high = cuda.to_device(bar_arrays['high'])
        d_bar_low = cuda.to_device(bar_arrays['low'])
        d_bar_close = cuda.to_device(bar_arrays['close'])
        d_bar_volume = cuda.to_device(bar_arrays['volume'])
        d_bar_hour = cuda.to_device(bar_arrays['hour'])
        d_bar_minute = cuda.to_device(bar_arrays['minute'])
        d_bar_second = cuda.to_device(bar_arrays['second'])
        d_bar_date_int = cuda.to_device(bar_arrays['date_int'])
        d_session_id = cuda.to_device(bar_arrays['session_id'])
        d_bar_epoch = cuda.to_device(bar_arrays['epoch'])
    
    if d_ind_arrays is not None:
        d_ind_fast_ema, d_ind_slow_ema, d_ind_range_ema = d_ind_arrays['fast_ema'], d_ind_arrays['slow_ema'], d_ind_arrays['range_ema']
        d_ind_atr, d_ind_atr_smooth, d_ind_adx, d_ind_adx_smooth, d_ind_rsi = d_ind_arrays['atr'], d_ind_arrays['atr_smooth'], d_ind_arrays['adx'], d_ind_arrays['adx_smooth'], d_ind_arrays['rsi']
    else:
        d_ind_fast_ema = cuda.to_device(ind_arrays['fast_ema'])
        d_ind_slow_ema = cuda.to_device(ind_arrays['slow_ema'])
        d_ind_range_ema = cuda.to_device(ind_arrays['range_ema'])
        d_ind_atr = cuda.to_device(ind_arrays['atr'])
        d_ind_atr_smooth = cuda.to_device(ind_arrays['atr_smooth'])
        d_ind_adx = cuda.to_device(ind_arrays['adx'])
        d_ind_adx_smooth = cuda.to_device(ind_arrays['adx_smooth'])
        d_ind_rsi = cuda.to_device(ind_arrays['rsi'])
    
    d_int_params = cuda.to_device(int_params_batch)
    d_float_params = cuda.to_device(float_params_batch)
    d_bool_params = cuda.to_device(bool_params_batch)
    
    # Output arrays
    d_n_trades = cuda.device_array(n_evals, dtype=np.int32)
    d_total_pnl = cuda.device_array(n_evals, dtype=np.float64)
    d_max_dd = cuda.device_array(n_evals, dtype=np.float64)
    d_trade_pnls = cuda.device_array((n_evals, max_trades_per_eval), dtype=np.float64)
    d_trade_epochs = cuda.device_array((n_evals, max_trades_per_eval), dtype=np.float64)
    d_trade_is_long = cuda.device_array((n_evals, max_trades_per_eval), dtype=np.int8)
    
    # Launch kernel
    threads_per_block = 256
    blocks_per_grid = (n_evals + threads_per_block - 1) // threads_per_block
    # TPE/Bayesian/CMA-ES/Sobol submit one combo at a time, so n_evals=1 and grid size 1 is expected
    with warnings.catch_warnings():
        if n_evals == 1:
            warnings.simplefilter("ignore", NumbaPerformanceWarning)
        backtest_kernel_cuda[blocks_per_grid, threads_per_block](
        d_bar_open, d_bar_high, d_bar_low, d_bar_close, d_bar_volume,
        d_bar_hour, d_bar_minute, d_bar_second, d_bar_date_int, d_session_id, d_bar_epoch,
        d_ind_fast_ema, d_ind_slow_ema, d_ind_range_ema,
        d_ind_atr, d_ind_atr_smooth, d_ind_adx, d_ind_adx_smooth, d_ind_rsi,
        d_int_params, d_float_params, d_bool_params,
        d_n_trades, d_total_pnl, d_max_dd,
        d_trade_pnls, d_trade_epochs, d_trade_is_long,
        n_bars, n_evals, min_bars, max_trades_per_eval,
    )
    
    # Copy results back to host
    h_n_trades = d_n_trades.copy_to_host()
    h_total_pnl = d_total_pnl.copy_to_host()
    h_max_dd = d_max_dd.copy_to_host()
    h_trade_pnls = d_trade_pnls.copy_to_host()
    h_trade_epochs = d_trade_epochs.copy_to_host()
    h_trade_is_long = d_trade_is_long.copy_to_host()
    
    # Convert to result dicts
    results = []
    for i in range(n_evals):
        n = int(h_n_trades[i])
        if n == 0:
            results.append({"stats": {}, "trades": []})
            continue
        
        trade_pnls = h_trade_pnls[i, :n]
        wins_mask = trade_pnls > 0
        losses_mask = trade_pnls < 0
        n_wins = int(np.sum(wins_mask))
        n_losses = int(np.sum(losses_mask))
        total_pnl = float(np.sum(trade_pnls))
        win_pnl = float(np.sum(trade_pnls[wins_mask])) if n_wins > 0 else 0.0
        loss_pnl = float(np.sum(trade_pnls[losses_mask])) if n_losses > 0 else 0.0
        
        pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else 999.99
        if _math.isinf(pf) or _math.isnan(pf):
            pf = 999.99
        
        # Streaks
        max_win_streak = 0
        max_loss_streak = 0
        current_streak = 0
        for j in range(n):
            if trade_pnls[j] > 0:
                current_streak = current_streak + 1 if current_streak > 0 else 1
                if current_streak > max_win_streak:
                    max_win_streak = current_streak
            elif trade_pnls[j] < 0:
                current_streak = current_streak - 1 if current_streak < 0 else -1
                if -current_streak > max_loss_streak:
                    max_loss_streak = -current_streak
            else:
                current_streak = 0
        
        # Build stats dict
        stats = {
            "total_trades": n,
            "wins": n_wins,
            "losses": n_losses,
            "flat": n - n_wins - n_losses,
            "win_rate": round(n_wins / n * 100, 1) if n > 0 else 0,
            "total_pnl": round(total_pnl, 2),
            "avg_win": round(win_pnl / n_wins, 2) if n_wins > 0 else 0,
            "avg_loss": round(loss_pnl / n_losses, 2) if n_losses > 0 else 0,
            "profit_factor": round(pf, 2),
            "max_drawdown": round(float(h_max_dd[i]), 2),
            "best_trade": round(float(np.max(trade_pnls)), 2),
            "worst_trade": round(float(np.min(trade_pnls)), 2),
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "avg_duration_min": 0,
            "period_start": "",
            "period_end": "",
            "total_contracts": 0,  # Would need to track this
            "total_commission": 0.0,  # Would need to track this
        }
        
        # Build trade list
        trade_list = []
        for j in range(n):
            epoch = h_trade_epochs[i, j]
            try:
                dt = datetime.fromtimestamp(epoch)
                exit_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                exit_str = ""
            trade_list.append({
                "pnl": round(float(trade_pnls[j]), 2),
                "exit_time": exit_str,
            })
        
        results.append({"stats": stats, "trades": trade_list})
    
    return results
