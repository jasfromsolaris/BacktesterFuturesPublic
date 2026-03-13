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
from numba import njit, types
from numba.core.errors import NumbaPerformanceWarning
from numba.typed import List as NumbaList
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta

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
P_MAX_TRADES_PER_DAY = 22
N_INT_PARAMS = 23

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
F_DOLLAR_TP1 = 16
F_DOLLAR_TP2 = 17
F_DOLLAR_TP3 = 18
F_DOLLAR_TP4 = 19
F_DOLLAR_TP5 = 20
F_DOLLAR_SL = 21
F_BULENOX_STARTING_BALANCE = 22
F_BULENOX_TRAILING_DD = 23
N_FLOAT_PARAMS = 24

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
B_BULENOX_MODE = 11
B_TPSL_DOLLAR = 12
N_BOOL_PARAMS = 13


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
    int_p[P_MAX_TRADES_PER_DAY] = getattr(p, 'MaxTradesPerDay', 0)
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
    float_p[F_DOLLAR_TP1] = p.DollarTP1
    float_p[F_DOLLAR_TP2] = p.DollarTP2
    float_p[F_DOLLAR_TP3] = p.DollarTP3
    float_p[F_DOLLAR_TP4] = p.DollarTP4
    float_p[F_DOLLAR_TP5] = p.DollarTP5
    float_p[F_DOLLAR_SL] = p.DollarSL
    float_p[F_BULENOX_STARTING_BALANCE] = getattr(p, 'BulenoxStartingBalance', 50000.0)
    float_p[F_BULENOX_TRAILING_DD] = getattr(p, 'BulenoxTrailingDrawdown', 2500.0)
    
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
    bool_p[B_BULENOX_MODE] = int(getattr(p, 'BulenoxMode', False))
    tpsl_str = (p.TPSLMode or "").strip().lower()
    bool_p[B_TPSL_DOLLAR] = 1 if tpsl_str == "dollaramount" else 0

    # Sanitize only when needed: avoid NaN/Inf or invalid ints reaching the Numba kernel
    need_sanitize = (not np.all(np.isfinite(float_p)) or
                     int_p[P_NUM_TP] < 1 or int_p[P_NUM_TP] > 5 or int_p[P_CONTRACTS] < 1)
    if need_sanitize:
        def _finite(v, default):
            if v is None or not np.isfinite(v):
                return default
            return float(v)
        float_p[F_ATR_MULT_TP1] = _finite(float_p[F_ATR_MULT_TP1], 1.5)
        float_p[F_ATR_MULT_TP2] = _finite(float_p[F_ATR_MULT_TP2], 2.0)
        float_p[F_ATR_MULT_TP3] = _finite(float_p[F_ATR_MULT_TP3], 3.0)
        float_p[F_ATR_MULT_TP4] = _finite(float_p[F_ATR_MULT_TP4], 4.0)
        float_p[F_ATR_MULT_TP5] = _finite(float_p[F_ATR_MULT_TP5], 6.0)
        float_p[F_ATR_MULT_SL] = _finite(float_p[F_ATR_MULT_SL], 1.0)
        float_p[F_TRAILING_ATR_MULT] = _finite(float_p[F_TRAILING_ATR_MULT], 1.0)
        float_p[F_MAX_DAILY_DD] = max(1.0, _finite(float_p[F_MAX_DAILY_DD], 500.0))
        float_p[F_STOP_AFTER_PROFIT] = max(0.0, _finite(float_p[F_STOP_AFTER_PROFIT], 0.0))
        float_p[F_EMA_SLOPE_THRESH] = _finite(float_p[F_EMA_SLOPE_THRESH], 1.0)
        float_p[F_TICK_SIZE] = max(1e-9, _finite(float_p[F_TICK_SIZE], 0.25))
        float_p[F_POINT_VALUE] = max(1e-9, _finite(float_p[F_POINT_VALUE], 2.0))
        float_p[F_COMMISSION] = max(0.0, _finite(float_p[F_COMMISSION], 0.65))
        float_p[F_ADX_MINIMUM] = _finite(float_p[F_ADX_MINIMUM], 25.0)
        float_p[F_LONG_MIN_RSI] = _finite(float_p[F_LONG_MIN_RSI], 40.0)
        float_p[F_SHORT_MAX_RSI] = _finite(float_p[F_SHORT_MAX_RSI], 56.0)
        for idx, default in [(F_DOLLAR_TP1, 100), (F_DOLLAR_TP2, 150), (F_DOLLAR_TP3, 200),
                             (F_DOLLAR_TP4, 250), (F_DOLLAR_TP5, 300), (F_DOLLAR_SL, 100)]:
            float_p[idx] = max(0.0, _finite(float_p[idx], default))
        float_p[F_BULENOX_STARTING_BALANCE] = max(1.0, _finite(float_p[F_BULENOX_STARTING_BALANCE], 50000.0))
        float_p[F_BULENOX_TRAILING_DD] = max(1.0, _finite(float_p[F_BULENOX_TRAILING_DD], 2500.0))
        int_p[P_NUM_TP] = max(1, min(5, int(int_p[P_NUM_TP])))
        int_p[P_CONTRACTS] = max(1, int(int_p[P_CONTRACTS]))

    return int_p, float_p, bool_p


# ═══════════════════════════════════════════════════════════════
# The main Numba-compiled backtest kernel
# ═══════════════════════════════════════════════════════════════

MAX_TP = 5  # Maximum TP levels
MAX_FILLS_PER_TRADE = 10  # For MAE/MFE + fills (Daily Signature MC)

# Reason codes for fill_reason_arr (for run_fast_backtest trade list)
FILL_TP1, FILL_TP2, FILL_TP3, FILL_TP4, FILL_TP5 = 0, 1, 2, 3, 4
FILL_SL, FILL_BULENOX_DD, FILL_DAILY_DD, FILL_SESSION, FILL_PROFIT = 5, 6, 7, 8, 9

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
    num_tp = max(1, int(int_p[P_NUM_TP]))   # avoid division by zero in size_each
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
    max_trades_per_day = int(int_p[P_MAX_TRADES_PER_DAY])
    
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
    bulenox_mode = bool_p[B_BULENOX_MODE] != 0
    bulenox_starting = float_p[F_BULENOX_STARTING_BALANCE]
    bulenox_dd = float_p[F_BULENOX_TRAILING_DD]
    tpsl_dollar = bool_p[B_TPSL_DOLLAR] != 0
    dollar_tp1 = float_p[F_DOLLAR_TP1]
    dollar_tp2 = float_p[F_DOLLAR_TP2]
    dollar_tp3 = float_p[F_DOLLAR_TP3]
    dollar_tp4 = float_p[F_DOLLAR_TP4]
    dollar_tp5 = float_p[F_DOLLAR_TP5]
    dollar_sl = float_p[F_DOLLAR_SL]
    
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
    daily_pnl_high_watermark = 0.0  # For non-Bulenox daily loss
    daily_dd_breached = False
    peak_balance = bulenox_starting if bulenox_mode else 0.0
    bulenox_breached = False
    bulenox_pnl_offset = 0.0  # fresh 50k next day after breach
    profit_target_reached = False
    prev_macd = 0.0
    macd = 0.0
    consec_losses = 0
    consec_loss_stop = False
    current_trade_lost = False
    break_even_applied = False
    last_loss_epoch = -1e18   # epoch of last loss (for delay)
    daily_entry_count = 0
    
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
    
    # MAE/MFE and fills for Daily Signature MC (match Funded Stats)
    trade_mae_arr = np.full(max_trades, 1e30, dtype=np.float64)   # 1e30 = not set
    trade_mfe_arr = np.full(max_trades, -1e30, dtype=np.float64)
    trade_mae_epoch_arr = np.full(max_trades, -1.0, dtype=np.float64)
    trade_mfe_epoch_arr = np.full(max_trades, -1.0, dtype=np.float64)
    n_fills_arr = np.zeros(max_trades, dtype=np.int64)
    fill_epoch_arr = np.zeros((max_trades, MAX_FILLS_PER_TRADE), dtype=np.float64)
    fill_pnl_arr = np.zeros((max_trades, MAX_FILLS_PER_TRADE), dtype=np.float64)
    fill_reason_arr = np.zeros((max_trades, MAX_FILLS_PER_TRADE), dtype=np.int8)
    
    # Running state for current trade
    current_trade_mae = 1e30
    current_trade_mfe = -1e30
    current_trade_mae_epoch = -1.0
    current_trade_mfe_epoch = -1.0
    current_trade_fill_count = 0
    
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
        
        # ── Phase 1 session reset (at start of bar so Bulenox breach clear is never skipped by a later continue) ──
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
                        if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                            fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                            fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                            fill_reason_arr[n_trades, current_trade_fill_count] = 8  # Session
                            current_trade_fill_count += 1
                        if pnl < 0:
                            last_loss_epoch = bar_epoch[i]
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_mae_arr[n_trades] = current_trade_mae
                    trade_mfe_arr[n_trades] = current_trade_mfe
                    trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                    trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                    n_fills_arr[n_trades] = current_trade_fill_count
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
                current_trade_mae = 1e30
                current_trade_mfe = -1e30
                current_trade_mae_epoch = -1.0
                current_trade_mfe_epoch = -1.0
                current_trade_fill_count = 0
                position = 0
                position_qty = 0
            
            # Always clear per-session flags on new session (match Python session_flag_reset)
            daily_dd_breached = False
            profit_target_reached = False
            daily_entry_count = 0
            if not bulenox_mode:
                daily_pnl_high_watermark = 0.0
            # Bulenox: clear breach and start fresh 50k next day
            if bulenox_mode:
                bulenox_breached = False
                bulenox_pnl_offset = realized_pnl
                peak_balance = bulenox_starting
        
        if i >= DBG_START and i <= DBG_END:
            print("== BAR", i, "h:m=", h, m, "pos=", position, "dd=", daily_dd_breached, "new_sess=", is_new_session)
        
        # ── MAE/MFE update (intrabar low/high) for Daily Signature MC ──
        if position != 0 and i > 0:
            bar_h = bar_high[i]
            bar_l = bar_low[i]
            real_since_entry = realized_pnl - trade_entry_realized_pnl
            unrl_low = 0.0
            unrl_high = 0.0
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    q = tp_qty[j]
                    if position == 1:
                        unrl_low += (bar_l - tp_entry[j]) * q * point_value
                        unrl_high += (bar_h - tp_entry[j]) * q * point_value
                    else:
                        unrl_low += (tp_entry[j] - bar_h) * q * point_value
                        unrl_high += (tp_entry[j] - bar_l) * q * point_value
            pnl_at_low = real_since_entry + unrl_low
            pnl_at_high = real_since_entry + unrl_high
            if pnl_at_low < current_trade_mae:
                current_trade_mae = pnl_at_low
                current_trade_mae_epoch = bar_epoch[i]
            if pnl_at_high > current_trade_mfe:
                current_trade_mfe = pnl_at_high
                current_trade_mfe_epoch = bar_epoch[i]
        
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
                    if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                        fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                        fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                        fill_reason_arr[n_trades, current_trade_fill_count] = 5  # SL
                        current_trade_fill_count += 1
                    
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
                    if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                        fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                        fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                        fill_reason_arr[n_trades, current_trade_fill_count] = j  # TP1..TP5
                        current_trade_fill_count += 1
                    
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
                
                # Record trade (MAE/MFE/fills for Daily Signature MC)
                if n_trades < max_trades:
                    trade_mae_arr[n_trades] = current_trade_mae
                    trade_mfe_arr[n_trades] = current_trade_mfe
                    trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                    trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                    n_fills_arr[n_trades] = current_trade_fill_count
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
                current_trade_mae = 1e30
                current_trade_mfe = -1e30
                current_trade_mae_epoch = -1.0
                current_trade_mfe_epoch = -1.0
                current_trade_fill_count = 0
                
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
            bar_h = bar_high[i]
            bar_l = bar_low[i]
            realized_d = realized_pnl - daily_pnl_start
            # Unrealized PnL
            unrl = 0.0
            total_qty_u = 0.0
            sum_entry_qty_pv = 0.0
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    q = tp_qty[j]
                    total_qty_u += q
                    sum_entry_qty_pv += tp_entry[j] * q * point_value
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * q * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * q * point_value
            total_d = realized_d + unrl
            
            if bulenox_mode:
                # Also enforce max daily drawdown when Bulenox is on (e.g. if set < 2500)
                daily_loss = -min(0.0, total_d)
                if daily_loss >= max_daily_dd and not daily_dd_breached:
                    daily_dd_breached = True
                    target_total_d = -max_daily_dd
                    ep = bar_c
                    if total_qty_u > 0 and point_value > 0:
                        if position == 1:
                            breach_price = (target_total_d - realized_d + sum_entry_qty_pv) / (total_qty_u * point_value)
                        else:
                            breach_price = (sum_entry_qty_pv + realized_d - target_total_d) / (total_qty_u * point_value)
                        if bar_l <= breach_price <= bar_h:
                            ep = breach_price
                    if position == 1:
                        ep = ep - slip
                    else:
                        ep = ep + slip
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                fill_reason_arr[n_trades, current_trade_fill_count] = 7  # Daily DD
                                current_trade_fill_count += 1
                            if pnl < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
                    position = 0
                    position_qty = 0
                else:
                    attempt_pnl = realized_pnl - bulenox_pnl_offset
                    total_balance = bulenox_starting + attempt_pnl + unrl
                    if total_balance > peak_balance:
                        peak_balance = total_balance
                    if total_balance <= peak_balance - bulenox_dd and not bulenox_breached:
                        bulenox_breached = True
                        target_realized = peak_balance - bulenox_dd - bulenox_starting
                        target_total_d = target_realized + bulenox_pnl_offset - daily_pnl_start
                        ep = bar_c
                        if total_qty_u > 0 and point_value > 0:
                            if position == 1:
                                breach_price = (target_total_d - realized_d + sum_entry_qty_pv) / (total_qty_u * point_value)
                            else:
                                breach_price = (sum_entry_qty_pv + realized_d - target_total_d) / (total_qty_u * point_value)
                            if bar_l <= breach_price <= bar_h:
                                ep = breach_price
                        if position == 1:
                            ep = ep - slip
                        else:
                            ep = ep + slip
                        for j in range(num_tp):
                            if tp_filled[j] == 0:
                                pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                      position == 1, point_value, commission)
                                realized_pnl += pnl
                                tp_filled[j] = 1
                                if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                    fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                    fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                    fill_reason_arr[n_trades, current_trade_fill_count] = 6  # Bulenox DD
                                    current_trade_fill_count += 1
                                if pnl < 0:
                                    last_loss_epoch = bar_epoch[i]
                        act_pnl = realized_pnl - trade_entry_realized_pnl
                        if n_trades < max_trades:
                            trade_mae_arr[n_trades] = current_trade_mae
                            trade_mfe_arr[n_trades] = current_trade_mfe
                            trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                            trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                            n_fills_arr[n_trades] = current_trade_fill_count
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
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        position = 0
                        position_qty = 0
                        # Keep bulenox_breached True for rest of day; session reset next day starts fresh 50k
                        peak_balance = bulenox_starting + (realized_pnl - bulenox_pnl_offset)
            else:
                daily_loss = -min(0.0, total_d)
                if daily_loss >= max_daily_dd and not daily_dd_breached:
                    daily_dd_breached = True
                    target_total_d = -max_daily_dd
                    ep = bar_c
                    if total_qty_u > 0 and point_value > 0:
                        if position == 1:
                            breach_price = (target_total_d - realized_d + sum_entry_qty_pv) / (total_qty_u * point_value)
                        else:
                            breach_price = (sum_entry_qty_pv + realized_d - target_total_d) / (total_qty_u * point_value)
                        if bar_l <= breach_price <= bar_h:
                            ep = breach_price
                    if position == 1:
                        ep = ep - slip
                    else:
                        ep = ep + slip
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                fill_reason_arr[n_trades, current_trade_fill_count] = 7  # Daily DD
                                current_trade_fill_count += 1
                            if pnl < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
                    position = 0
                    position_qty = 0
            
            # Profit target (realtime)
            if not bulenox_breached and not daily_dd_breached and stop_after_profit > 0 and not profit_target_reached:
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
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                fill_reason_arr[n_trades, current_trade_fill_count] = 9  # Profit
                                current_trade_fill_count += 1
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
                    position = 0
                    position_qty = 0
        
        # ── If drawdown/profit breached, skip ──
        if bulenox_mode and bulenox_breached:
            if i >= DBG_START and i <= DBG_END:
                print("  SKIP: bulenox_breached")
            continue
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
            
            # ATR trailing stop (independent of TP/SL mode: always ATR-based when enabled)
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
                    if atr_val > 1e-9 and not np.isnan(atr_val):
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
            # Trailing DLL uses session-relative PnL; keep high in same units (0 = session start).
            daily_pnl_high_watermark = 0.0
            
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
        bar_h = bar_high[i]
        bar_l = bar_low[i]
        unrl = 0.0
        total_qty_u = 0.0
        sum_entry_qty_pv = 0.0
        if position != 0:
            for j in range(num_tp):
                if tp_filled[j] == 0:
                    q = tp_qty[j]
                    total_qty_u += q
                    sum_entry_qty_pv += tp_entry[j] * q * point_value
                    if position == 1:
                        unrl += (bar_c - tp_entry[j]) * q * point_value
                    else:
                        unrl += (tp_entry[j] - bar_c) * q * point_value
        total_session = real_t + unrl
        profit_d = max(0.0, total_session)
        
        if bulenox_mode:
            # Enforce max daily drawdown first when Bulenox is on (e.g. if set < 2500)
            loss_d = -min(0.0, total_session)
            if loss_d >= max_daily_dd and not daily_dd_breached:
                daily_dd_breached = True
                if i >= DBG_START and i <= DBG_END:
                    print("  SKIP: bar-level DD breached (Bulenox + daily cap), loss_d=", loss_d, "max=", max_daily_dd)
                if position != 0:
                    target_total_d = -max_daily_dd
                    ep = bar_c
                    if total_qty_u > 0 and point_value > 0:
                        if position == 1:
                            breach_price = (target_total_d - real_t + sum_entry_qty_pv) / (total_qty_u * point_value)
                        else:
                            breach_price = (sum_entry_qty_pv + real_t - target_total_d) / (total_qty_u * point_value)
                        if bar_l <= breach_price <= bar_h:
                            ep = breach_price
                    if position == 1:
                        ep = ep - slip
                    else:
                        ep = ep + slip
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                fill_reason_arr[n_trades, current_trade_fill_count] = 7  # Daily DD
                                current_trade_fill_count += 1
                            if pnl < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
                    position = 0
                    position_qty = 0
                continue
            attempt_pnl = realized_pnl - bulenox_pnl_offset
            total_balance_bar = bulenox_starting + attempt_pnl + unrl
            if total_balance_bar > peak_balance:
                peak_balance = total_balance_bar
            if total_balance_bar <= peak_balance - bulenox_dd and not bulenox_breached:
                bulenox_breached = True
                if i >= DBG_START and i <= DBG_END:
                    print("  SKIP: bar-level Bulenox DD breached")
                if position != 0:
                    target_realized = peak_balance - bulenox_dd - bulenox_starting
                    target_total_d = target_realized + bulenox_pnl_offset - daily_pnl_start
                    ep = bar_c
                    if total_qty_u > 0 and point_value > 0:
                        if position == 1:
                            breach_price = (target_total_d - real_t + sum_entry_qty_pv) / (total_qty_u * point_value)
                        else:
                            breach_price = (sum_entry_qty_pv + real_t - target_total_d) / (total_qty_u * point_value)
                        if bar_l <= breach_price <= bar_h:
                            ep = breach_price
                    if position == 1:
                        ep = ep - slip
                    else:
                        ep = ep + slip
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                            if pnl < 0:
                                last_loss_epoch = bar_epoch[i]
                # Keep bulenox_breached True for rest of day; session reset next day starts fresh 50k
                peak_balance = bulenox_starting + (realized_pnl - bulenox_pnl_offset)
                continue
        else:
            loss_d = -min(0.0, total_session)
            if i >= DBG_START and i <= DBG_END:
                print("  CP4: DD check, loss_d=", loss_d, "max_dd=", max_daily_dd, "profit_d=", profit_d, "stop_after=", stop_after_profit)
            if loss_d >= max_daily_dd:
                daily_dd_breached = True
                if i >= DBG_START and i <= DBG_END:
                    print("  SKIP: bar-level DD breached, loss_d=", loss_d, "max=", max_daily_dd)
                if position != 0:
                    target_total_d = -max_daily_dd
                    ep = bar_c
                    if total_qty_u > 0 and point_value > 0:
                        if position == 1:
                            breach_price = (target_total_d - real_t + sum_entry_qty_pv) / (total_qty_u * point_value)
                        else:
                            breach_price = (sum_entry_qty_pv + real_t - target_total_d) / (total_qty_u * point_value)
                        if bar_l <= breach_price <= bar_h:
                            ep = breach_price
                    if position == 1:
                        ep = ep - slip
                    else:
                        ep = ep + slip
                    for j in range(num_tp):
                        if tp_filled[j] == 0:
                            pnl = _calc_trade_pnl(tp_entry[j], ep, tp_qty[j],
                                                  position == 1, point_value, commission)
                            realized_pnl += pnl
                            tp_filled[j] = 1
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                                fill_reason_arr[n_trades, current_trade_fill_count] = 7  # Daily DD
                                current_trade_fill_count += 1
                            if pnl < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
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
                        if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                            fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                            fill_pnl_arr[n_trades, current_trade_fill_count] = pnl
                            fill_reason_arr[n_trades, current_trade_fill_count] = 9  # Profit
                            current_trade_fill_count += 1
                act_pnl = realized_pnl - trade_entry_realized_pnl
                if n_trades < max_trades:
                    trade_mae_arr[n_trades] = current_trade_mae
                    trade_mfe_arr[n_trades] = current_trade_mfe
                    trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                    trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                    n_fills_arr[n_trades] = current_trade_fill_count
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
                current_trade_mae = 1e30
                current_trade_mfe = -1e30
                current_trade_mae_epoch = -1.0
                current_trade_mfe_epoch = -1.0
                current_trade_fill_count = 0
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
        if i >= DBG_START and i <= DBG_END:
            fast_ema_slope_dbg = ind_fast_ema[i] - ind_fast_ema[i - 1]
            slow_ema_slope_dbg = ind_slow_ema[i] - ind_slow_ema[i - 1]
            print("  ENTRY CHECK: orb=", orb_ok, "pos=", position, "last_e=", within_last_entry, "loss_ok=", can_enter_after_loss,
                  "fslope=", fast_ema_slope_dbg, "sslope=", slow_ema_slope_dbg, "thresh=", slope_threshold,
                  "bull=", ind_fast_ema[i] > ind_slow_ema[i], "vwap_ok=", bar_close[i] > vwap_val)
        if orb_ok and position == 0 and within_last_entry and can_enter_after_loss:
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
                can_enter_by_count = (max_trades_per_day <= 0 or daily_entry_count < max_trades_per_day)
                
                rsi_ok = True
                if use_rsi_filter:
                    rsi_val = ind_rsi[i]
                    if _math.isnan(rsi_val):
                        rsi_ok = False
                
                if not require_orb:
                    long_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] >= long_min_rsi)
                    short_rsi_ok = (not use_rsi_filter) or (not _math.isnan(ind_rsi[i]) and ind_rsi[i] <= short_max_rsi)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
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
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price - sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price + tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                        # Cap initial stop so one full stop-out does not exceed max daily DD
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (signal_price - stop_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price - max_sl_pts, tick_size)
                        
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                        
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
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
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price + sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price - tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                        # Cap initial stop so one full stop-out does not exceed max daily DD
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (stop_price - signal_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price + max_sl_pts, tick_size)
                        
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price - sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price + tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (signal_price - stop_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price - max_sl_pts, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price + sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price - tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (stop_price - signal_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price + max_sl_pts, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                    if adx_ok and above and r_above and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price - sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price + tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (signal_price - stop_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price - max_sl_pts, tick_size)
                        position = 1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                    elif adx_ok and below and r_below and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok and can_enter_by_count:
                        daily_entry_count += 1
                        signal_price = bar_close[i]
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price + sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price - tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (stop_price - signal_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price + max_sl_pts, tick_size)
                        position = -1
                        position_qty = size_each * num_tp
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        current_trade_lost = False
                        any_reversed = False
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
                
                if opposite_signal:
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
                            if n_trades < max_trades and current_trade_fill_count < MAX_FILLS_PER_TRADE:
                                fill_epoch_arr[n_trades, current_trade_fill_count] = bar_epoch[i]
                                fill_pnl_arr[n_trades, current_trade_fill_count] = pnl_r
                                fill_reason_arr[n_trades, current_trade_fill_count] = 10  # Reversal
                                current_trade_fill_count += 1
                            if pnl_r < 0:
                                last_loss_epoch = bar_epoch[i]
                    act_pnl = realized_pnl - trade_entry_realized_pnl
                    if n_trades < max_trades:
                        trade_mae_arr[n_trades] = current_trade_mae
                        trade_mfe_arr[n_trades] = current_trade_mfe
                        trade_mae_epoch_arr[n_trades] = current_trade_mae_epoch
                        trade_mfe_epoch_arr[n_trades] = current_trade_mfe_epoch
                        n_fills_arr[n_trades] = current_trade_fill_count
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
                    current_trade_mae = 1e30
                    current_trade_mfe = -1e30
                    current_trade_mae_epoch = -1.0
                    current_trade_mfe_epoch = -1.0
                    current_trade_fill_count = 0
                    position = 0
                    position_qty = 0
                    
                    # Enter opposite direction (subject to max trades per day)
                    new_is_long = old_pos != 1  # Was long → go short, vice versa
                    signal_price = bar_close[i]
                    if new_is_long and can_enter_by_count:
                        daily_entry_count += 1
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] + slip
                        else:
                            fill_p = bar_close[i] + slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price - sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price + tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price - atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price + tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (signal_price - stop_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price - max_sl_pts, tick_size)
                        position = 1
                    elif can_enter_by_count:
                        daily_entry_count += 1
                        if i + 1 < n:
                            fill_p = bar_open[i + 1] - slip
                        else:
                            fill_p = bar_close[i] - slip
                        entry_price = fill_p
                        entry_atr_val = ind_atr[i]
                        if size_each <= 0:
                            continue
                        if not tpsl_dollar:
                            if entry_atr_val <= 1e-9 or np.isnan(entry_atr_val):
                                entry_atr_val = max(1e-9, tick_size) if tick_size > 0 else 1e-9
                        if tpsl_dollar and point_value > 0 and contracts > 0 and size_each > 0:
                            sl_dist = dollar_sl / (point_value * contracts)
                            stop_price = _round_to_tick(signal_price + sl_dist, tick_size)
                            dollar_tps = np.array([dollar_tp1, dollar_tp2, dollar_tp3, dollar_tp4, dollar_tp5])
                            for j in range(num_tp):
                                # Dollar TPs are net (after commission); gross = net + round-trip commission for this leg
                                gross_tp = dollar_tps[j] + 2.0 * commission * size_each
                                tp_dist = gross_tp / (point_value * size_each)
                                tp_target[j] = _round_to_tick(signal_price - tp_dist, tick_size)
                        else:
                            stop_price = _round_to_tick(signal_price + atr_mult_sl * entry_atr_val, tick_size)
                            for j in range(num_tp):
                                tp_target[j] = _round_to_tick(signal_price - tp_mults[j] * entry_atr_val, tick_size)
                        if point_value > 0 and contracts > 0:
                            if bulenox_mode:
                                bulenox_room = (peak_balance - bulenox_dd) - (bulenox_starting + (realized_pnl - bulenox_pnl_offset))
                                daily_room = (realized_pnl - daily_pnl_start) + max_daily_dd
                                room = min(bulenox_room, daily_room)
                            else:
                                room = (realized_pnl - daily_pnl_start) + max_daily_dd
                            if room > 0:
                                max_sl_pts = room / (point_value * contracts)
                                if (stop_price - signal_price) > max_sl_pts:
                                    stop_price = _round_to_tick(signal_price + max_sl_pts, tick_size)
                        position = -1
                    
                    if position != 0:
                        position_qty = size_each * num_tp
                        current_trade_lost = False
                        any_reversed = False
                        trade_entry_realized_pnl = realized_pnl
                        current_trade_mae = 1e30
                        current_trade_mfe = -1e30
                        current_trade_mae_epoch = -1.0
                        current_trade_mfe_epoch = -1.0
                        current_trade_fill_count = 0
                        for j in range(num_tp):
                            tp_entry[j] = fill_p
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
            trade_is_long[:n_trades], n_trades, realized_pnl, max_dd,
            trade_mae_arr[:n_trades], trade_mfe_arr[:n_trades],
            trade_mae_epoch_arr[:n_trades], trade_mfe_epoch_arr[:n_trades],
            n_fills_arr[:n_trades], fill_epoch_arr[:n_trades, :], fill_pnl_arr[:n_trades, :], fill_reason_arr[:n_trades, :])


# ═══════════════════════════════════════════════════════════════
# High-level wrapper: Python → Numba kernel → result dict
# ═══════════════════════════════════════════════════════════════

def run_fast_backtest(bar_arrays, ind_arrays, int_p, float_p, bool_p, min_bars):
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
    
    Returns:
        dict with 'stats' and 'trades' matching _build_results_lite() format
    """
    out = backtest_kernel(
        bar_arrays['open'], bar_arrays['high'], bar_arrays['low'],
        bar_arrays['close'], bar_arrays['volume'],
        bar_arrays['hour'], bar_arrays['minute'], bar_arrays['second'],
        bar_arrays['date_int'], bar_arrays['session_id'], bar_arrays['epoch'],
        ind_arrays['fast_ema'], ind_arrays['slow_ema'], ind_arrays['range_ema'],
        ind_arrays['atr'], ind_arrays['atr_smooth'],
        ind_arrays['adx'], ind_arrays['adx_smooth'], ind_arrays['rsi'],
        int_p, float_p, bool_p,
        min_bars,
    )
    (trade_pnls, trade_epochs, trade_is_long, n_trades, realized_pnl, max_dd,
     trade_mae_arr, trade_mfe_arr, trade_mae_epoch_arr, trade_mfe_epoch_arr,
     n_fills_arr, fill_epoch_arr, fill_pnl_arr, fill_reason_arr) = out
    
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
    
    # Reason code → string for fills (Daily Signature MC)
    _reason_str = ("TP1", "TP2", "TP3", "TP4", "TP5", "SL", "BulenoxTrailingDD",
                   "DailyLossLimit", "SessionClose", "ProfitTarget", "Reversal")
    
    # Trade list with fills, MAE, MFE for Daily Signature MC (match Funded Stats)
    trade_list = []
    for i in range(n_trades):
        epoch = trade_epochs[i]
        try:
            dt = datetime.fromtimestamp(epoch)
            exit_str = dt.strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError, OverflowError):
            exit_str = ""
        rec = {
            "pnl": round(float(trade_pnls[i]), 2),
            "exit_time": exit_str,
        }
        if trade_mae_arr[i] < 1e29:
            rec["mae"] = round(float(trade_mae_arr[i]), 2)
            try:
                rec["mae_time"] = datetime.fromtimestamp(trade_mae_epoch_arr[i]).strftime("%Y-%m-%d %H:%M")
            except (OSError, ValueError, OverflowError):
                rec["mae_time"] = ""
        if trade_mfe_arr[i] > -1e29:
            rec["mfe"] = round(float(trade_mfe_arr[i]), 2)
            try:
                rec["mfe_time"] = datetime.fromtimestamp(trade_mfe_epoch_arr[i]).strftime("%Y-%m-%d %H:%M")
            except (OSError, ValueError, OverflowError):
                rec["mfe_time"] = ""
        n_f = int(n_fills_arr[i])
        if n_f > 0:
            fills = []
            cum = 0.0
            for k in range(n_f):
                cum += float(fill_pnl_arr[i, k])
                try:
                    t_str = datetime.fromtimestamp(fill_epoch_arr[i, k]).strftime("%Y-%m-%d %H:%M")
                except (OSError, ValueError, OverflowError):
                    t_str = ""
                rcode = int(fill_reason_arr[i, k])
                reason = _reason_str[rcode] if 0 <= rcode < len(_reason_str) else "FILL"
                fills.append({"time": t_str, "pnl": round(float(fill_pnl_arr[i, k]), 2), "reason": reason})
            rec["fills"] = fills
        trade_list.append(rec)
    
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


def is_gpu_available():
    """GPU support removed - always returns False."""
    return False


def get_gpu_info():
    """GPU support removed - returns CPU-only stub."""
    return {
        "available": False,
        "device_name": None,
        "compute_capability": None,
        "total_memory_mb": None,
        "free_memory_mb": None,
        "cuda_version": None,
        "compatible": False,
        "compatibility_reason": "CPU only",
    }


# CUDA support removed - kernel and run_gpu_batch_backtest deleted
