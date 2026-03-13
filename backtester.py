"""
BananaAlgo Python Backtester — 1:1 translation from NinjaScript
"""
import math
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set

# ═══════════════════════════════════════════════════════════════
# PART 1 — Parameters (mirrors NinjaScript [NinjaScriptProperty])
# ═══════════════════════════════════════════════════════════════

@dataclass
class StrategyParams:
    # EMA / ATR
    FastEMAPeriod: int = 9
    SlowEMAPeriod: int = 24
    ATRPeriod: int = 14
    ATRSmoothPeriod: int = 5
    RangeEMAPeriod: int = 5

    # TP / SL: mode "ATR" or "DollarAmount"
    TPSLMode: str = "ATR"
    # TP / SL multipliers (ATR mode)
    ATRMultiplierTP1: float = 1.5
    ATRMultiplierTP2: float = 2.0
    ATRMultiplierTP3: float = 3.0
    ATRMultiplierTP4: float = 4.0
    ATRMultiplierTP5: float = 6.0
    ATRMultiplierSL: float = 1.0
    # Dollar TP/SL (DollarAmount mode)
    DollarTP1: float = 100.0
    DollarTP2: float = 150.0
    DollarTP3: float = 200.0
    DollarTP4: float = 250.0
    DollarTP5: float = 300.0
    DollarSL: float = 100.0
    BreakEvenCushionTicks: int = 15

    # Toggles
    AllowTradingInRangeAfterBreak: bool = False
    EnableBreakEvenSL: bool = False

    # Position sizing
    Contracts: int = 5
    NumTPLevels: int = 5

    # Session times (always in EST — backtester converts to CT internally)
    StartHour: int = 9        # 9:30 AM EST (= 8:30 CT)
    StartMinute: int = 30
    RangeMinutes: int = 15
    AllowReversalTrades: bool = False
    EndHour: int = 16         # 4:00 PM EST (= 3:00 PM CT)
    EndMinute: int = 0

    # Trailing stop
    EnableTrailingSL: bool = False
    TrailingSLAtTPLevel: int = 2
    TrailingSLATRMultiplier: float = 1.0

    # Last entry (always in EST)
    LastEntryHour: int = 11    # 11:00 AM EST (= 10:00 AM CT)
    LastEntryMinute: int = 0

    # Timezone: informational — tells NinjaScript what chart TZ to convert to
    # Times are ALWAYS entered in EST. This value is only used by the C# strategy.
    UserTimeZone: str = "EST"

    # Risk management
    MaxDailyDrawdown: float = 500.0
    StopAfterProfitReached: float = 0.0
    # Bulenox mode: multi-day trailing from peak; breach = account blown, stop for day; next day = fresh 50k eval
    BulenoxMode: bool = False
    BulenoxStartingBalance: float = 50000.0
    BulenoxTrailingDrawdown: float = 2500.0

    # EMA slope
    EMASlopeThreshold: float = 1.0

    # Consecutive loss
    MaxConsecutiveLosses: int = 3
    EnableConsecutiveLossStop: bool = True

    # Max trades per day (0 = no limit, 1 = one entry per session, etc.)
    MaxTradesPerDay: int = 0

    # Delay after loss
    DelayAfterLossMinutes: int = 0

    # ORB
    RequireORB: bool = True

    # VWAP
    UseVWAPStdDevFilter: bool = True

    # Reverse on opposite
    ReverseOnOppositeSignal: bool = False

    # VWAP early exit
    EnableVWAPEarlyExit: bool = False

    # ADX filter
    UseADXFilter: bool = True
    ADXPeriod: int = 14
    ADXSmoothPeriod: int = 3
    ADXMinimum: float = 25.0

    # RSI filter
    UseRSIFilter: bool = False
    RSIPeriod: int = 24
    LongMinimumRSI: float = 40.0
    ShortMaximumRSI: float = 56.0

    # Instrument
    TickSize: float = 0.25       # MNQ tick size
    PointValue: float = 2.0      # MNQ point value ($2 per point)

    # Costs
    SlippageTicks: int = 1                # Slippage per fill (market orders: entry + forced exits)
    CommissionPerContract: float = 0.65   # Per contract per side ($ — $0.65/side = $1.30 round-trip)


# ═══════════════════════════════════════════════════════════════
# PART 1b — Data loading
# ═══════════════════════════════════════════════════════════════

@dataclass
class Bar:
    """One OHLCV bar."""
    dt: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


def load_data(filepath: str) -> List[Bar]:
    """Load semicolon-delimited OHLCV file: YYYYMMDD HHMMSS;O;H;L;C;V"""
    bars: List[Bar] = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(';')
            if len(parts) < 6:
                continue
            try:
                dt = datetime.strptime(parts[0], "%Y%m%d %H%M%S")
                o = float(parts[1])
                h = float(parts[2])
                l = float(parts[3])
                c = float(parts[4])
                v = float(parts[5])
                bars.append(Bar(dt=dt, open=o, high=h, low=l, close=c, volume=v))
            except (ValueError, IndexError):
                continue
    return bars


# ═══════════════════════════════════════════════════════════════
# PART 1c — Indicator calculations (all internal, no external libs)
# ═══════════════════════════════════════════════════════════════

def calc_ema(values: List[float], period: int) -> List[float]:
    """
    Exponential Moving Average — matches NinjaTrader EMA exactly.
    NinjaTrader EMA uses k = 2/(period+1).
    Returns list same length as input; first (period-1) values are
    SMA-seeded then EMA from there.
    """
    if not values or period <= 0:
        return [float('nan')] * len(values)

    result = [float('nan')] * len(values)
    k = 2.0 / (period + 1)

    # Seed: SMA of first `period` values
    if len(values) < period:
        return result

    sma = sum(values[:period]) / period
    result[period - 1] = sma

    for i in range(period, len(values)):
        result[i] = values[i] * k + result[i - 1] * (1 - k)

    return result


def calc_ema_on_series(series: List[float], period: int) -> List[float]:
    """EMA on an already-computed series (may have NaN at start)."""
    # Find first valid index
    start = 0
    for i, v in enumerate(series):
        if not math.isnan(v):
            start = i
            break
    else:
        return [float('nan')] * len(series)

    valid = series[start:]
    ema = calc_ema(valid, period)
    return [float('nan')] * start + ema


def calc_tr(bars: List[Bar]) -> List[float]:
    """True Range series."""
    tr = [float('nan')] * len(bars)
    if len(bars) == 0:
        return tr
    tr[0] = bars[0].high - bars[0].low
    for i in range(1, len(bars)):
        hl = bars[i].high - bars[i].low
        hc = abs(bars[i].high - bars[i - 1].close)
        lc = abs(bars[i].low - bars[i - 1].close)
        tr[i] = max(hl, hc, lc)
    return tr


def calc_atr(bars: List[Bar], period: int) -> List[float]:
    """
    ATR — NinjaTrader uses Wilder smoothing (RMA) for ATR.
    RMA: first value = SMA of TR, then RMA[i] = (RMA[i-1]*(period-1) + TR[i]) / period
    """
    tr = calc_tr(bars)
    result = [float('nan')] * len(tr)
    if len(tr) < period:
        return result

    # Seed with SMA
    first_valid = 0
    for i, v in enumerate(tr):
        if not math.isnan(v):
            first_valid = i
            break

    if first_valid + period - 1 >= len(tr):
        return result

    sma = sum(tr[first_valid:first_valid + period]) / period
    result[first_valid + period - 1] = sma

    for i in range(first_valid + period, len(tr)):
        result[i] = (result[i - 1] * (period - 1) + tr[i]) / period

    return result


def calc_dx(bars: List[Bar], period: int) -> List[float]:
    """
    DX (Directional Index) — intermediate for ADX.
    Uses Wilder smoothing of +DM/-DM and TR over `period` bars.
    """
    n = len(bars)
    result = [float('nan')] * n
    if n < period + 1:
        return result

    # Compute raw +DM, -DM, TR
    plus_dm_raw = [0.0] * n
    minus_dm_raw = [0.0] * n
    tr_raw = [0.0] * n

    for i in range(1, n):
        up = bars[i].high - bars[i - 1].high
        down = bars[i - 1].low - bars[i].low
        plus_dm_raw[i] = up if (up > down and up > 0) else 0.0
        minus_dm_raw[i] = down if (down > up and down > 0) else 0.0

        hl = bars[i].high - bars[i].low
        hc = abs(bars[i].high - bars[i - 1].close)
        lc = abs(bars[i].low - bars[i - 1].close)
        tr_raw[i] = max(hl, hc, lc)

    # Wilder smoothing — first value is sum of first `period` values
    sm_plus = sum(plus_dm_raw[1:period + 1])
    sm_minus = sum(minus_dm_raw[1:period + 1])
    sm_tr = sum(tr_raw[1:period + 1])

    idx = period  # This is bar index `period`
    if sm_tr != 0:
        di_plus = 100.0 * sm_plus / sm_tr
        di_minus = 100.0 * sm_minus / sm_tr
    else:
        di_plus = 0.0
        di_minus = 0.0

    if (di_plus + di_minus) != 0:
        result[idx] = 100.0 * abs(di_plus - di_minus) / (di_plus + di_minus)
    else:
        result[idx] = 0.0

    for i in range(period + 1, n):
        sm_plus = sm_plus - (sm_plus / period) + plus_dm_raw[i]
        sm_minus = sm_minus - (sm_minus / period) + minus_dm_raw[i]
        sm_tr = sm_tr - (sm_tr / period) + tr_raw[i]

        if sm_tr != 0:
            di_plus = 100.0 * sm_plus / sm_tr
            di_minus = 100.0 * sm_minus / sm_tr
        else:
            di_plus = 0.0
            di_minus = 0.0

        if (di_plus + di_minus) != 0:
            result[i] = 100.0 * abs(di_plus - di_minus) / (di_plus + di_minus)
        else:
            result[i] = 0.0

    return result


def calc_adx(bars: List[Bar], period: int) -> List[float]:
    """
    ADX = Wilder-smoothed DX over `period`.
    NinjaTrader ADX(period) computes DX then applies Wilder smoothing.
    """
    dx = calc_dx(bars, period)
    n = len(dx)
    result = [float('nan')] * n

    # Find first valid DX index
    first_valid = -1
    for i in range(n):
        if not math.isnan(dx[i]):
            first_valid = i
            break
    if first_valid < 0:
        return result

    # Need `period` valid DX values for seeding
    if first_valid + period - 1 >= n:
        return result

    # Seed ADX with average of first `period` DX values
    seed = sum(dx[first_valid:first_valid + period]) / period
    result[first_valid + period - 1] = seed

    for i in range(first_valid + period, n):
        if math.isnan(dx[i]):
            result[i] = result[i - 1]
        else:
            result[i] = (result[i - 1] * (period - 1) + dx[i]) / period

    return result


def calc_rsi(values: List[float], period: int) -> List[float]:
    """
    RSI — Wilder smoothing, matches NinjaTrader RSI(period, 1).
    """
    n = len(values)
    result = [float('nan')] * n
    if n < period + 1:
        return result

    gains = [0.0] * n
    losses = [0.0] * n

    for i in range(1, n):
        diff = values[i] - values[i - 1]
        if diff > 0:
            gains[i] = diff
        else:
            losses[i] = -diff

    # Seed: average of first `period` gains/losses
    avg_gain = sum(gains[1:period + 1]) / period
    avg_loss = sum(losses[1:period + 1]) / period

    if avg_loss == 0:
        result[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i] = 100.0 - (100.0 / (1.0 + rs))

    return result


# ═══════════════════════════════════════════════════════════════
# PART 2 — VWAP calculation (embedded, session-reset)
# ═══════════════════════════════════════════════════════════════

class VWAPCalculator:
    """
    Session-anchored VWAP with standard deviation bands.
    Resets at session start time (StartHour:StartMinute).
    Matches the embedded NinjaScript CalculateVWAP() 1:1.
    """

    def __init__(self, start_hour: int, start_minute: int):
        self.start_ts = timedelta(hours=start_hour, minutes=start_minute)
        self.cum_pv = 0.0           # cumulative price * volume
        self.cum_vol = 0.0          # cumulative volume
        self.cum_pv_sq = 0.0        # cumulative price^2 * volume
        self.session_start: Optional[datetime] = None

        # Output values
        self.vwap = float('nan')
        self.std1_upper = float('nan')
        self.std1_lower = float('nan')
        self.std2_upper = float('nan')
        self.std2_lower = float('nan')
        self.std3_upper = float('nan')
        self.std3_lower = float('nan')

    def update(self, bar: Bar):
        """Call once per bar (OnBarClose semantics)."""
        current_tod = timedelta(hours=bar.dt.hour, minutes=bar.dt.minute, seconds=bar.dt.second)

        # Determine expected session start
        if current_tod >= self.start_ts:
            expected_start = datetime.combine(bar.dt.date(), datetime.min.time()) + self.start_ts
        else:
            expected_start = datetime.combine(bar.dt.date() - timedelta(days=1), datetime.min.time()) + self.start_ts

        # Reset on new session
        if self.session_start is None or self.session_start != expected_start:
            self.session_start = expected_start
            self.cum_pv = 0.0
            self.cum_vol = 0.0
            self.cum_pv_sq = 0.0

        typical = (bar.high + bar.low + bar.close) / 3.0
        vol = bar.volume if bar.volume > 0 else 1.0

        self.cum_pv += typical * vol
        self.cum_vol += vol
        self.cum_pv_sq += typical * typical * vol

        if self.cum_vol > 0:
            vwap = self.cum_pv / self.cum_vol
            ex2 = self.cum_pv_sq / self.cum_vol
        else:
            vwap = typical
            ex2 = typical * typical

        variance = ex2 - vwap * vwap
        if variance < 0:
            variance = 0
        std = math.sqrt(variance)
        if math.isnan(std) or math.isinf(std):
            std = 0.0

        self.vwap = vwap
        self.std1_upper = vwap + std
        self.std1_lower = vwap - std
        self.std2_upper = vwap + 2 * std
        self.std2_lower = vwap - 2 * std
        self.std3_upper = vwap + 3 * std
        self.std3_lower = vwap - 3 * std


# ═══════════════════════════════════════════════════════════════
# PART 3 — Pre-compute all indicator arrays
# ═══════════════════════════════════════════════════════════════

@dataclass
class Indicators:
    """Pre-computed indicator arrays (same length as bars)."""
    fast_ema: List[float] = field(default_factory=list)
    slow_ema: List[float] = field(default_factory=list)
    range_ema: List[float] = field(default_factory=list)
    atr: List[float] = field(default_factory=list)
    atr_smooth: List[float] = field(default_factory=list)  # EMA of ATR
    adx: List[float] = field(default_factory=list)
    adx_smooth: List[float] = field(default_factory=list)  # EMA of ADX
    rsi: List[float] = field(default_factory=list)          # RSI on 60-min resampled


def compute_indicators(bars: List[Bar], p: StrategyParams) -> Indicators:
    """Pre-compute all indicator arrays from bar data."""
    closes = [b.close for b in bars]

    ind = Indicators()
    ind.fast_ema = calc_ema(closes, p.FastEMAPeriod)
    ind.slow_ema = calc_ema(closes, p.SlowEMAPeriod)
    ind.range_ema = calc_ema(closes, p.RangeEMAPeriod)
    ind.atr = calc_atr(bars, p.ATRPeriod)
    ind.atr_smooth = calc_ema_on_series(ind.atr, p.ATRSmoothPeriod)
    ind.adx = calc_adx(bars, p.ADXPeriod)
    ind.adx_smooth = calc_ema_on_series(ind.adx, p.ADXSmoothPeriod)

    # RSI on 60-minute timeframe with real-time partial hour updates
    # Matches NinjaTrader's AddDataSeries(BarsPeriodType.Minute, 60) behavior
    if p.UseRSIFilter:
        ind.rsi = compute_rsi_realtime_hourly(bars, p.RSIPeriod)
    else:
        ind.rsi = [float('nan')] * len(bars)

    return ind


def compute_rsi_realtime_hourly(bars: List[Bar], period: int) -> List[float]:
    """
    RSI on 60-minute timeframe, matching NinjaTrader's multi-timeframe behavior.

    NinjaTrader computes RSI on a secondary 60-min series where the current
    hour's bar updates in real-time. Each 1-min bar gets RSI computed using
    the current partial hour's close (not waiting for the hour to complete).

    Uses Wilder smoothing (RMA) matching NinjaTrader's RSI(period, 1).
    """
    n = len(bars)
    result = [float('nan')] * n
    if n == 0 or period <= 0:
        return result

    current_hour_dt = None
    prev_hour_close = None  # Close of the last completed hour

    # Wilder smoothing state (committed after each completed hour)
    avg_gain = 0.0
    avg_loss = 0.0
    seeded = False
    gains_seed: List[float] = []
    losses_seed: List[float] = []

    for i in range(n):
        bar = bars[i]
        bar_hour = bar.dt.replace(minute=0, second=0, microsecond=0)

        # Detect new hour → commit previous hour's data
        if current_hour_dt is None:
            current_hour_dt = bar_hour
        elif bar_hour != current_hour_dt:
            # Commit the previous hour (its final close = bars[i-1].close)
            committed_close = bars[i - 1].close
            if prev_hour_close is not None:
                diff = committed_close - prev_hour_close
                g = max(0.0, diff)
                l = max(0.0, -diff)
                if not seeded:
                    gains_seed.append(g)
                    losses_seed.append(l)
                    if len(gains_seed) == period:
                        avg_gain = sum(gains_seed) / period
                        avg_loss = sum(losses_seed) / period
                        seeded = True
                else:
                    avg_gain = (avg_gain * (period - 1) + g) / period
                    avg_loss = (avg_loss * (period - 1) + l) / period
            prev_hour_close = committed_close
            current_hour_dt = bar_hour

        # Compute tentative RSI for this bar
        if prev_hour_close is None:
            continue  # result[i] stays nan

        diff = bar.close - prev_hour_close
        tentative_gain = max(0.0, diff)
        tentative_loss = max(0.0, -diff)

        if seeded:
            # Wilder smoothing with tentative current-hour diff
            t_avg_gain = (avg_gain * (period - 1) + tentative_gain) / period
            t_avg_loss = (avg_loss * (period - 1) + tentative_loss) / period
        elif len(gains_seed) + 1 >= period:
            # Tentative seed: committed diffs + current partial hour = period diffs
            all_gains = gains_seed + [tentative_gain]
            all_losses = losses_seed + [tentative_loss]
            t_avg_gain = sum(all_gains[-period:]) / period
            t_avg_loss = sum(all_losses[-period:]) / period
        else:
            continue  # Not enough data yet

        if t_avg_loss == 0:
            result[i] = 100.0
        else:
            rs = t_avg_gain / t_avg_loss
            result[i] = 100.0 - (100.0 / (1.0 + rs))

    return result


# ═══════════════════════════════════════════════════════════════
# PART 4 — Trade result structure
# ═══════════════════════════════════════════════════════════════

@dataclass
class TradeResult:
    order_tag: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    quantity: int = 0
    is_complete: bool = False
    is_win: bool = False
    is_loss: bool = False
    is_long: bool = True
    exit_reason: str = ""        # "TP1", "SL", "TrailingSL", "BreakEven", etc.
    tp_level_hit: int = 0
    pnl: float = 0.0
    time_in_trade_minutes: float = 0.0


@dataclass
class TradeFill:
    """One individual contract fill within a trade set."""
    time: Optional[datetime] = None
    price: float = 0.0
    reason: str = ""        # "TP1", "TP2", "SL", "TrailingSL", "BreakEven", "DailyLossLimit", etc.
    pnl: float = 0.0
    tp_level: int = 0
    quantity: int = 0       # contracts in this fill


@dataclass
class CompletedTrade:
    """Summary of a fully-completed trade set (all TP levels resolved)."""
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    is_long: bool = True
    total_pnl: float = 0.0
    total_contracts: int = 0
    avg_entry: float = 0.0
    avg_exit: float = 0.0
    wins: int = 0
    losses: int = 0
    tags: List[str] = field(default_factory=list)
    exit_reason: str = ""   # "TP1", "SL", "BulenoxTrailingDD", etc. — for MC attempt segmentation
    # Chart data
    fills: List[TradeFill] = field(default_factory=list)
    sl_price: float = 0.0
    tp_prices: List[float] = field(default_factory=list)
    orb_high: Optional[float] = None
    orb_low: Optional[float] = None
    # MAE/MFE for Monte Carlo intraday breach checking (worst/best equity during trade)
    mae: float = 0.0           # minimum PnL (from trade start) reached during trade
    mfe: float = 0.0           # maximum PnL (from trade start) reached during trade
    mae_time: Optional[datetime] = None
    mfe_time: Optional[datetime] = None


# ═══════════════════════════════════════════════════════════════
# PART 5 — Backtesting Engine
# ═══════════════════════════════════════════════════════════════

class BananaBacktester:
    """
    1:1 Python translation of BananaAlgo NinjaScript strategy.
    Processes bars sequentially with OnBarClose semantics.
    """

    def __init__(self, bars: List[Bar], indicators: Indicators, params: StrategyParams):
        self.bars = bars
        self.ind = indicators
        self.p = params
        self.n = len(bars)
        self.progress_callback = None   # optional: fn(bars_done, total, trades, pnl)

        # Times are always in EST; data is in CT. EST→CT = -1 hour.
        ct_start_hour = (params.StartHour - 1) % 24
        ct_end_hour = (params.EndHour - 1) % 24
        ct_last_entry_hour = (params.LastEntryHour - 1) % 24

        # Cached time spans (in CT — matches the bar data)
        self.start_ts = timedelta(hours=ct_start_hour, minutes=params.StartMinute)
        self.end_ts = timedelta(hours=ct_end_hour, minutes=params.EndMinute)
        self.last_entry_ts = timedelta(hours=ct_last_entry_hour, minutes=params.LastEntryMinute)
        self.build_end_ts = self.start_ts + timedelta(minutes=params.RangeMinutes)

        # Min bars required (mirrors _minBarsRequired)
        lookbacks = [params.FastEMAPeriod, params.SlowEMAPeriod, params.ATRPeriod,
                     params.ATRSmoothPeriod, params.RangeEMAPeriod, params.ADXPeriod,
                     params.ADXSmoothPeriod, 5]
        self.min_bars = max(lookbacks) + 10

        # VWAP calculator (needs CT hours since data is in CT)
        self.vwap = VWAPCalculator(ct_start_hour, params.StartMinute)

        # Position state: "flat", "long", "short"
        self.position = "flat"
        self.position_qty = 0

        # MACD state
        self.prev_macd = 0.0
        self.macd = 0.0

        # ORB range state
        self.range_high = -1e18
        self.range_low = 1e18
        self.range_active = False
        self.range_locked = False
        self.range_start_bar = -1
        self.range_tag = ""
        self.has_broken_out = False

        # Trade state (per-entry)
        self.entry_price = 0.0
        self.stop_price = 0.0
        self.entry_atr = 0.0
        self.is_trailing_sl_active = False
        self.order_tags: Set[str] = set()
        self.current_trade_tags: Set[str] = set()
        self.required_tp_level_for_trailing = params.TrailingSLAtTPLevel

        # Per-tag tracking dicts (mirrors NinjaScript dicts)
        self.trade_results: Dict[str, TradeResult] = {}
        self.trade_entry_prices: Dict[str, float] = {}
        self.trade_tp_prices: Dict[str, float] = {}
        self.trade_sl_prices: Dict[str, float] = {}
        self.order_stop_loss_type: Dict[str, bool] = {}  # True = initial SL
        self.entry_prices: Dict[str, float] = {}
        self.reversed_trades: Dict[str, bool] = {}

        # Consecutive loss tracking
        self.consecutive_losses = 0
        self.consecutive_loss_stop_active = False
        self.current_trade_lost = False
        self.last_loss_time: Optional[datetime] = None
        self.profit_target_reached = False
        self.break_even_applied = False

        # Original entry data (for chart display)
        self.original_entry_sl = 0.0
        self.original_tp_list: List[float] = []

        # Drawdown trackers
        self.daily_pnl_start = 0.0
        self.daily_pnl_high_watermark = 0.0  # For non-Bulenox daily loss
        self.daily_drawdown_breached = False
        # Bulenox: peak for current attempt; breach = stop for day; next day = fresh start (offset resets)
        self.peak_balance: float = 0.0
        self.bulenox_breached: bool = False
        self.bulenox_pnl_offset: float = 0.0  # realized_pnl at start of current attempt; next day after breach we set this to realized_pnl for fresh 50k

        # Cumulative realized PnL (replaces SystemPerformance.AllTrades)
        self.realized_pnl = 0.0
        self.total_trade_count = 0

        # MAE/MFE tracking for current trade (for Monte Carlo Daily Signature)
        self.trade_pnl_at_entry: float = 0.0
        self.trade_mae: Optional[float] = None
        self.trade_mfe: Optional[float] = None
        self.trade_mae_time: Optional[datetime] = None
        self.trade_mfe_time: Optional[datetime] = None

        # Session tracking
        self.current_session_date: Optional[datetime] = None
        self.daily_entry_count: int = 0  # entry signals taken this session (MaxTradesPerDay)

        # Results
        self.completed_trades: List[CompletedTrade] = []
        self.daily_pnl: Dict[str, float] = {}  # date_str -> pnl

    # ──────────────────────────────────────────────────
    # Helper: PnL calculation
    # ──────────────────────────────────────────────────
    def calc_trade_pnl(self, tr: TradeResult) -> float:
        """Matches NinjaScript CalculateTradePnL, with round-trip commission."""
        pv = self.p.PointValue
        if tr.is_long:
            raw = (tr.exit_price - tr.entry_price) * tr.quantity * pv
        else:
            raw = (tr.entry_price - tr.exit_price) * tr.quantity * pv
        # Round-trip commission (entry + exit)
        commission = 2.0 * self.p.CommissionPerContract * tr.quantity
        return raw - commission

    def get_unrealized_pnl(self, current_price: float) -> float:
        """Unrealized PnL of current open position."""
        if self.position == "flat":
            return 0.0
        pv = self.p.PointValue
        total = 0.0
        for tag in self.order_tags:
            if tag in self.trade_results and not self.trade_results[tag].is_complete:
                tr = self.trade_results[tag]
                if tr.is_long:
                    total += (current_price - tr.entry_price) * tr.quantity * pv
                else:
                    total += (tr.entry_price - current_price) * tr.quantity * pv
        return total

    def _drawdown_exit_fill_price(self, bar, real_t: float, max_dd: float, target_total_d: Optional[float] = None) -> float:
        """Compute intrabar fill price so that after exit total_d = target_total_d.
        When target_total_d is None (non-trailing): target = -max_dd.
        When trailing: caller passes daily_pnl_high_watermark - max_dd."""
        pv = self.p.PointValue
        slip = self.p.SlippageTicks * self.p.TickSize
        total_qty_u = 0.0
        sum_entry_qty_pv = 0.0
        is_long = self.position == "long"
        for tag in self.order_tags:
            if tag in self.trade_results and not self.trade_results[tag].is_complete:
                tr = self.trade_results[tag]
                q = tr.quantity
                total_qty_u += q
                sum_entry_qty_pv += tr.entry_price * q * pv
        if total_qty_u <= 0 or pv <= 0:
            return bar.close - slip if is_long else bar.close + slip
        if target_total_d is None:
            target_total_d = -max_dd
        if is_long:
            breach_price = (target_total_d - real_t + sum_entry_qty_pv) / (total_qty_u * pv)
        else:
            breach_price = (sum_entry_qty_pv + real_t - target_total_d) / (total_qty_u * pv)
        if bar.low <= breach_price <= bar.high:
            ep = breach_price - slip if is_long else breach_price + slip
        else:
            ep = bar.close - slip if is_long else bar.close + slip
        return ep

    # ──────────────────────────────────────────────────
    # Session detection — CME futures session boundary (17:00 CT)
    # ──────────────────────────────────────────────────
    def _get_session_date(self, dt: datetime) -> datetime:
        """
        Determine which trading session a bar belongs to.
        CME Micro futures session runs 17:00 CT → 16:00 CT next day.
        Bars from 17:00 onward belong to the NEXT calendar day's session.
        Bars before 17:00 belong to the CURRENT calendar day's session.
        NT export data is in Central Time.
        """
        if dt.hour >= 17:
            # After 5 PM CT: belongs to next day's session
            return (dt + timedelta(days=1)).date()
        else:
            # Before 5 PM CT: belongs to today's session
            return dt.date()

    def is_first_bar_of_session(self, i: int) -> bool:
        """Detect session start using CME 18:00 ET boundary."""
        session_date = self._get_session_date(self.bars[i].dt)
        if self.current_session_date is None or session_date != self.current_session_date:
            self.current_session_date = session_date
            return True
        return False

    # ──────────────────────────────────────────────────
    # Session reset — split into two phases to match NinjaScript
    #   Phase 1: clear drawdown/profit flags (first IsFirstBarOfSession)
    #   Phase 2: full reset (second IsFirstBarOfSession, after trailing)
    # ──────────────────────────────────────────────────
    def session_flag_reset(self, i: int):
        """Phase 1: Clear drawdown and profit flags for new session.
        Also safety-close any open position (shouldn't happen normally
        since TimeExit closes before session boundary, but guards edge cases).
        Bulenox: clear breach and start fresh 50k attempt next day (set offset so balance = 50k, peak = 50k)."""
        if self.position != "flat":
            self.exit_position("SessionClose", i)
        self.daily_drawdown_breached = False
        self.profit_target_reached = False
        self.daily_entry_count = 0
        if self.p.BulenoxMode:
            self.bulenox_breached = False
            self.bulenox_pnl_offset = self.realized_pnl
            self.peak_balance = self.p.BulenoxStartingBalance

    def session_full_reset(self, i: int):
        """Phase 2: Full session state reset (after trailing stops)."""
        self.daily_pnl_start = self.realized_pnl
        # Trailing DLL uses session-relative PnL (total_d / total_pnl_bar); keep high in same units (0 = session start).
        self.daily_pnl_high_watermark = 0.0

        if self.p.RequireORB:
            self.range_high = -1e18
            self.range_low = 1e18
            self.range_active = False
            self.range_locked = False
            self.range_start_bar = -1
            self.range_tag = self.bars[i].dt.strftime("%Y%m%d")
            self.has_broken_out = False

        self.is_trailing_sl_active = (self.p.EnableTrailingSL and self.p.TrailingSLAtTPLevel == 0)
        self.order_tags.clear()
        self.required_tp_level_for_trailing = self.p.TrailingSLAtTPLevel

        self.consecutive_losses = 0
        self.last_loss_time = None
        self.consecutive_loss_stop_active = False
        self.profit_target_reached = False
        self.break_even_applied = False
        self.order_stop_loss_type.clear()
        self.trade_results.clear()
        self.current_trade_tags.clear()
        self.current_trade_lost = False
        self.trade_entry_prices.clear()
        self.entry_prices.clear()
        self.reversed_trades.clear()
        self.trade_tp_prices.clear()
        self.trade_sl_prices.clear()

    # ──────────────────────────────────────────────────
    # Check TP/SL fills for current bar (simulates execution)
    # ──────────────────────────────────────────────────
    def check_tp_sl_fills(self, i: int):
        """
        Two-pass TP/SL fill to match NinjaTrader's behavior:

        Pass 1: Snapshot all current SL/TP prices, determine which tags
                hit SL or TP using prices that were set BEFORE this bar.
        Pass 2: Execute fills and apply side-effects (break-even, trailing).

        This prevents a TP fill on contract A from changing contract B's
        SL price on the SAME bar — matching NT where break-even only
        takes effect on the next bar's evaluation.
        """
        if self.position == "flat":
            return

        bar = self.bars[i]

        # ── Pass 1: snapshot prices & determine fills ──
        fill_actions = []  # list of (tag, "tp"|"sl", fill_price)

        for tag in list(self.order_tags):
            if tag not in self.trade_results:
                continue
            tr = self.trade_results[tag]
            if tr.is_complete:
                continue

            tp_price = self.trade_tp_prices.get(tag, None)
            sl_price = self.trade_sl_prices.get(tag, None)
            if tp_price is None or sl_price is None:
                continue

            sl_hit = False
            tp_hit = False

            if tr.is_long:
                if bar.low <= sl_price:
                    sl_hit = True
                if bar.high >= tp_price:
                    tp_hit = True
            else:
                if bar.high >= sl_price:
                    sl_hit = True
                if bar.low <= tp_price:
                    tp_hit = True

            # If both hit on same bar, resolve using OHLC order heuristic
            if sl_hit and tp_hit:
                if tr.is_long:
                    if bar.open <= sl_price:
                        tp_hit = False  # SL hit first (gap down past SL)
                    elif bar.open >= tp_price:
                        sl_hit = False  # TP hit first (gap up past TP)
                    else:
                        tp_hit = False  # Default: SL wins (conservative)
                else:
                    if bar.open >= sl_price:
                        tp_hit = False  # SL hit first (gap up past SL)
                    elif bar.open <= tp_price:
                        sl_hit = False  # TP hit first (gap down past TP)
                    else:
                        tp_hit = False  # Default: SL wins (conservative)

            if sl_hit:
                fill_actions.append((tag, "sl", sl_price))
            elif tp_hit:
                fill_actions.append((tag, "tp", tp_price))

        # ── Pass 2: execute fills (SL first, then TP) ──
        slip = self.p.SlippageTicks * self.p.TickSize

        # Process SL fills first — stop orders get slippage (worsen fill)
        for tag, action, price in fill_actions:
            if action == "sl":
                tr = self.trade_results[tag]
                if tr.is_long:
                    slipped = price - slip   # Long SL: filled lower
                else:
                    slipped = price + slip   # Short SL: filled higher
                self._fill_stop_loss(tag, slipped, bar.dt, i)

        # Process TP fills second — limit orders: NO slippage (exact price)
        for tag, action, price in fill_actions:
            if action == "tp":
                self._fill_profit_target(tag, price, bar.dt, i)

        # Check if position is fully closed
        self._update_position_state()

    def _fill_profit_target(self, tag: str, fill_price: float, fill_time: datetime, bar_idx: int):
        """Process a profit target fill."""
        tr = self.trade_results[tag]
        tp_level = 0
        tp_idx = tag.find("TP_")
        if tp_idx >= 0:
            try:
                tp_level = int(tag[tp_idx + 3:])
            except ValueError:
                pass

        tr.is_complete = True
        tr.is_win = True
        tr.exit_price = fill_price
        tr.exit_time = fill_time
        tr.exit_reason = f"TP{tp_level}"
        tr.tp_level_hit = tp_level
        if tr.entry_time:
            tr.time_in_trade_minutes = (fill_time - tr.entry_time).total_seconds() / 60.0
        tr.pnl = self.calc_trade_pnl(tr)

        # Update realized PnL
        self.realized_pnl += tr.pnl
        self.total_trade_count += 1

        # Apply break-even to remaining contracts (mirrors OnExecutionUpdate)
        if self.p.EnableBreakEvenSL and len(self.order_tags) > 0:
            cushion = self.p.BreakEvenCushionTicks * self.p.TickSize
            for t in self.order_tags:
                if t == tag:
                    continue
                if t in self.trade_results and self.trade_results[t].is_complete:
                    continue
                if t not in self.entry_prices:
                    continue

                entry_p = self.entry_prices[t]
                is_long = t.startswith("L_")

                if is_long:
                    be_price = self._round_to_tick(entry_p + cushion, self.p.TickSize)
                else:
                    be_price = self._round_to_tick(entry_p - cushion, self.p.TickSize)

                current_sl = self.trade_sl_prices.get(t, self.stop_price)

                # Check if BE is better than current SL
                if is_long:
                    be_is_better = be_price > current_sl
                    is_valid = be_price > 0 and be_price < self.bars[bar_idx].close
                else:
                    be_is_better = be_price < current_sl
                    is_valid = be_price > 0 and be_price > self.bars[bar_idx].close

                if is_valid and be_is_better:
                    self.trade_sl_prices[t] = be_price
                    self.order_stop_loss_type[t] = False
                    self.break_even_applied = True

        # Activate trailing SL if TP level reached
        if self.p.EnableTrailingSL and self.p.TrailingSLAtTPLevel > 0:
            if tp_level >= self.p.TrailingSLAtTPLevel:
                self.is_trailing_sl_active = True

        # Mark all remaining contracts as non-initial (mirrors OnExecutionUpdate)
        if self.p.EnableTrailingSL and self.is_trailing_sl_active and self.position != "flat":
            for t in self.order_tags:
                if t in self.order_stop_loss_type:
                    self.order_stop_loss_type[t] = False

    def _fill_stop_loss(self, tag: str, fill_price: float, fill_time: datetime, bar_idx: int):
        """Process a stop loss fill."""
        tr = self.trade_results[tag]

        # Determine exit reason
        exit_reason = "InitialStopLoss"
        if tag in self.order_stop_loss_type and not self.order_stop_loss_type[tag]:
            # Not initial SL — could be BE or trailing
            entry_p = tr.entry_price
            sl_dist = abs(fill_price - entry_p)
            init_sl_dist = abs(self.stop_price - entry_p)
            if abs(sl_dist - init_sl_dist) < self.p.TickSize * 2:
                exit_reason = "BreakEven"
            else:
                exit_reason = "TrailingStopLoss"

        tr.is_complete = True
        tr.is_loss = True
        tr.exit_price = fill_price
        tr.exit_time = fill_time
        tr.exit_reason = exit_reason
        tr.tp_level_hit = 0
        if tr.entry_time:
            tr.time_in_trade_minutes = (fill_time - tr.entry_time).total_seconds() / 60.0
        tr.pnl = self.calc_trade_pnl(tr)

        # Update realized PnL
        self.realized_pnl += tr.pnl
        self.total_trade_count += 1

        # Mark all remaining contracts as non-initial (mirrors OnExecutionUpdate)
        if self.p.EnableTrailingSL and self.is_trailing_sl_active and self.position != "flat":
            for t in self.order_tags:
                if t in self.order_stop_loss_type:
                    self.order_stop_loss_type[t] = False

        # Delay after loss
        if tr.pnl < 0:
            self.last_loss_time = fill_time

    def _update_position_state(self):
        """Check if all contracts are closed -> set position flat."""
        if self.position == "flat":
            return
        all_done = True
        for tag in self.order_tags:
            if tag in self.trade_results:
                if not self.trade_results[tag].is_complete:
                    all_done = False
                    break
            else:
                all_done = False
                break
        if all_done:
            self._validate_current_trade_set()
            self.position = "flat"
            self.position_qty = 0

    def _validate_current_trade_set(self):
        """Mirrors ValidateCurrentTradeSet — evaluate total position PnL."""
        if not self.current_trade_tags:
            return

        all_complete = True
        wins = 0
        losses = 0
        total_pnl = 0.0
        any_initial_sl = False
        total_contracts = 0
        avg_entry = 0.0
        avg_exit = 0.0

        for tag in self.current_trade_tags:
            if tag in self.trade_results:
                r = self.trade_results[tag]
                if not r.is_complete:
                    all_complete = False
                    break
                if r.is_win:
                    wins += 1
                if r.is_loss:
                    losses += 1
                pnl = self.calc_trade_pnl(r)
                total_pnl += pnl
                total_contracts += r.quantity
                avg_entry += r.entry_price * r.quantity
                avg_exit += r.exit_price * r.quantity
                if r.is_loss and self.order_stop_loss_type.get(tag, True):
                    any_initial_sl = True
            else:
                all_complete = False
                break

        if not all_complete:
            return

        if total_contracts > 0:
            avg_entry /= total_contracts
            avg_exit /= total_contracts

        # Build individual fill records for chart
        fills = []
        for tag in sorted(self.current_trade_tags):
            if tag in self.trade_results:
                r = self.trade_results[tag]
                fills.append(TradeFill(
                    time=r.exit_time,
                    price=r.exit_price,
                    reason=r.exit_reason,
                    pnl=r.pnl,
                    tp_level=r.tp_level_hit,
                    quantity=r.quantity,
                ))

        # Record completed trade (exit_reason from last fill for MC attempt segmentation)
        exit_reason = fills[-1].reason if fills else ""
        # MAE/MFE for Monte Carlo (fallback to total_pnl if never updated, e.g. same-bar exit)
        mae_val = self.trade_mae if self.trade_mae is not None else min(0.0, total_pnl)
        mfe_val = self.trade_mfe if self.trade_mfe is not None else max(0.0, total_pnl)
        ct = CompletedTrade(
            entry_time=self.trade_results[list(self.current_trade_tags)[0]].entry_time if self.current_trade_tags else None,
            exit_time=self.trade_results[list(self.current_trade_tags)[0]].exit_time if self.current_trade_tags else None,
            is_long=self.trade_results[list(self.current_trade_tags)[0]].is_long if self.current_trade_tags else True,
            total_pnl=total_pnl,
            total_contracts=total_contracts,
            avg_entry=avg_entry,
            avg_exit=avg_exit,
            wins=wins,
            losses=losses,
            tags=list(self.current_trade_tags),
            exit_reason=exit_reason,
            fills=fills,
            sl_price=self.original_entry_sl,
            tp_prices=list(self.original_tp_list),
            orb_high=self.range_high if self.p.RequireORB and self.range_locked and self.range_high > -1e17 else None,
            orb_low=self.range_low if self.p.RequireORB and self.range_locked and self.range_low < 1e17 else None,
            mae=mae_val,
            mfe=mfe_val,
            mae_time=self.trade_mae_time,
            mfe_time=self.trade_mfe_time,
        )
        self.completed_trades.append(ct)

        # Update daily PnL
        if ct.exit_time:
            date_str = ct.exit_time.strftime("%Y-%m-%d")
            self.daily_pnl[date_str] = self.daily_pnl.get(date_str, 0.0) + total_pnl

        # Consecutive loss tracking
        has_reversed = any(self.reversed_trades.get(t, False) for t in self.current_trade_tags)
        if total_pnl > 0:
            if self.consecutive_losses > 0:
                self.consecutive_losses = 0
        elif total_pnl < 0 and (any_initial_sl or has_reversed):
            if self.p.EnableConsecutiveLossStop and not self.current_trade_lost:
                self.consecutive_losses += 1
                self.current_trade_lost = True
                if self.consecutive_losses >= self.p.MaxConsecutiveLosses:
                    self.consecutive_loss_stop_active = True

        # Clear for next trade
        self.current_trade_tags.clear()
        self.current_trade_lost = False

    # ──────────────────────────────────────────────────
    # Trailing stop update (mirrors UpdateTrailingStops)
    # ──────────────────────────────────────────────────
    def update_trailing_stops(self, i: int):
        """Update trailing stops for all open contracts."""
        if self.position == "flat" or not self.order_tags:
            return

        bar = self.bars[i]

        # VWAP trailing stop
        if self.p.EnableVWAPEarlyExit:
            vwap_val = self.vwap.vwap
            for tag in list(self.order_tags):
                if tag in self.trade_results and self.trade_results[tag].is_complete:
                    continue
                current_sl = self.trade_sl_prices.get(tag, self.stop_price)
                is_long = tag.startswith("L_")

                if is_long:
                    has_be = tag in self.order_stop_loss_type and not self.order_stop_loss_type[tag]
                    entry_p = self.entry_prices.get(tag, 0)
                    be_price = 0
                    if has_be and entry_p > 0:
                        be_price = entry_p + self.p.BreakEvenCushionTicks * self.p.TickSize
                    if has_be and be_price > 0:
                        should_update = vwap_val > be_price and vwap_val < bar.close
                    else:
                        should_update = vwap_val > current_sl and vwap_val < bar.close
                    if should_update:
                        self.trade_sl_prices[tag] = self._round_to_tick(vwap_val, self.p.TickSize)
                        self.order_stop_loss_type[tag] = False
                else:
                    has_be = tag in self.order_stop_loss_type and not self.order_stop_loss_type[tag]
                    entry_p = self.entry_prices.get(tag, 0)
                    be_price = 0
                    if has_be and entry_p > 0:
                        be_price = self._round_to_tick(entry_p - self.p.BreakEvenCushionTicks * self.p.TickSize, self.p.TickSize)
                    if has_be and be_price > 0:
                        should_update = vwap_val < be_price and vwap_val > bar.close
                    else:
                        should_update = vwap_val < current_sl and vwap_val > bar.close
                    if should_update:
                        self.trade_sl_prices[tag] = self._round_to_tick(vwap_val, self.p.TickSize)
                        self.order_stop_loss_type[tag] = False

        # ATR trailing stop (independent of TP/SL mode: always ATR-based when enabled)
        if self.p.EnableTrailingSL and self.is_trailing_sl_active:
            required_tp_hit = False
            if self.required_tp_level_for_trailing == 0:
                required_tp_hit = True
            else:
                for tag in self.order_tags:
                    if tag in self.trade_results and self.trade_results[tag].is_complete and self.trade_results[tag].is_win:
                        tp_idx_pos = tag.find("TP_")
                        if tp_idx_pos >= 0:
                            try:
                                tp_lev = int(tag[tp_idx_pos + 3:])
                                if tp_lev >= self.required_tp_level_for_trailing:
                                    required_tp_hit = True
                                    break
                            except ValueError:
                                pass

            if required_tp_hit:
                atr_val = self.ind.atr[i] * self.p.TrailingSLATRMultiplier
                if self.position == "long":
                    new_stop = self._round_to_tick(max(self.stop_price, bar.close - atr_val), self.p.TickSize)
                    is_valid = new_stop < bar.close
                else:
                    new_stop = self._round_to_tick(min(self.stop_price, bar.close + atr_val), self.p.TickSize)
                    is_valid = new_stop > bar.close

                if new_stop != self.stop_price and is_valid:
                    self.stop_price = new_stop
                    for t in self.order_tags:
                        if t not in self.trade_results or not self.trade_results[t].is_complete:
                            self.trade_sl_prices[t] = self.stop_price
                            if t in self.order_stop_loss_type:
                                self.order_stop_loss_type[t] = False

    # ──────────────────────────────────────────────────
    # Enter trade (mirrors EnterEntry)
    # ──────────────────────────────────────────────────
    @staticmethod
    def _round_to_tick(price: float, tick_size: float) -> float:
        """Round price to the nearest tick boundary (matches NinjaTrader)."""
        return round(price / tick_size) * tick_size

    def enter_entry(self, is_long: bool, i: int):
        """Enter a new position with multiple TP levels.

        NinjaTrader fill semantics (Calculate = OnBarClose):
        - Signal generated at bar[i] close
        - Market order fills at bar[i+1] OPEN + slippage
        - TP/SL prices are based on bar[i] close (NT's _entryPrice = GetCurrentAsk())
        - All TP/SL prices are rounded to the nearest tick boundary
        """
        if self.p.MaxTradesPerDay > 0 and self.daily_entry_count >= self.p.MaxTradesPerDay:
            return
        self.daily_entry_count += 1
        bar = self.bars[i]
        self.order_tags.clear()

        tag_prefix = "L_" if is_long else "S_"
        order_tag = f"{tag_prefix}{self.range_tag}_{i}"

        # ── NT's _entryPrice = GetCurrentAsk()/GetCurrentBid() = bar close ──
        signal_price = bar.close  # Used for TP/SL calculation (matches NT)

        # ── Actual fill at next bar's OPEN + slippage ──
        slip = self.p.SlippageTicks * self.p.TickSize
        if i + 1 < self.n:
            next_bar = self.bars[i + 1]
            if is_long:
                self.entry_price = next_bar.open + slip
            else:
                self.entry_price = next_bar.open - slip
            fill_time = next_bar.dt
        else:
            # Edge case: last bar — fill at close + slippage
            if is_long:
                self.entry_price = bar.close + slip
            else:
                self.entry_price = bar.close - slip
            fill_time = bar.dt

        self.entry_atr = self.ind.atr[i]
        tick = self.p.TickSize
        size_each = self.p.Contracts // max(1, self.p.NumTPLevels)
        if size_each <= 0:
            return
        pv = self.p.PointValue

        # ── TP/SL prices: ATR mode or Dollar amount mode (matches NT) ──
        if (self.p.TPSLMode or "").strip().lower() == "dollaramount":
            sl_dist = (self.p.DollarSL / (pv * self.p.Contracts)) if (pv > 0 and self.p.Contracts > 0) else 0.0
            self.stop_price = self._round_to_tick(
                signal_price - sl_dist if is_long else signal_price + sl_dist, tick
            )
            dollar_tps = [self.p.DollarTP1, self.p.DollarTP2, self.p.DollarTP3, self.p.DollarTP4, self.p.DollarTP5]
            tp_prices_list = []
            for k in range(5):
                # Dollar TPs are net (after commission); gross target = net + round-trip commission for this leg
                gross_tp = dollar_tps[k] + 2.0 * self.p.CommissionPerContract * size_each if (pv > 0 and size_each > 0) else 0.0
                tp_dist = (gross_tp / (pv * size_each)) if (pv > 0 and size_each > 0) else 0.0
                tp_p = signal_price + (1 if is_long else -1) * tp_dist
                tp_prices_list.append(self._round_to_tick(tp_p, tick))
            # If NumTPLevels > 5, extend with last TP (only 5 dollar levels defined)
            while len(tp_prices_list) < self.p.NumTPLevels:
                tp_prices_list.append(tp_prices_list[-1])
        else:
            # ATR mode: skip opening when ATR is invalid/zero (avoids degenerate TP/SL)
            if self.entry_atr is None or not math.isfinite(self.entry_atr) or self.entry_atr <= 0:
                return
            if is_long:
                self.stop_price = self._round_to_tick(signal_price - self.p.ATRMultiplierSL * self.entry_atr, tick)
            else:
                self.stop_price = self._round_to_tick(signal_price + self.p.ATRMultiplierSL * self.entry_atr, tick)
            tps = [self.p.ATRMultiplierTP1, self.p.ATRMultiplierTP2, self.p.ATRMultiplierTP3,
                   self.p.ATRMultiplierTP4, self.p.ATRMultiplierTP5]
            direction = 1 if is_long else -1
            tp_prices_list = [
                self._round_to_tick(signal_price + direction * tps[k] * self.entry_atr, tick)
                for k in range(5)
            ]
            # If NumTPLevels > 5, extend using last ATR multiplier for extra levels
            last_mult = tps[-1]
            while len(tp_prices_list) < self.p.NumTPLevels:
                extra = self._round_to_tick(signal_price + direction * last_mult * self.entry_atr, tick)
                tp_prices_list.append(extra)

        # Cap initial stop so one full stop-out does not exceed room before DD breach
        if pv > 0 and self.p.Contracts > 0:
            if self.p.BulenoxMode:
                attempt_pnl = self.realized_pnl - self.bulenox_pnl_offset
                bulenox_room = (self.peak_balance - self.p.BulenoxTrailingDrawdown) - (self.p.BulenoxStartingBalance + attempt_pnl)
                daily_room = (self.realized_pnl - self.daily_pnl_start) + self.p.MaxDailyDrawdown
                room = min(bulenox_room, daily_room)
            else:
                room = (self.realized_pnl - self.daily_pnl_start) + self.p.MaxDailyDrawdown
            if room > 0:
                max_sl_points = room / (pv * self.p.Contracts)
                if is_long:
                    if (signal_price - self.stop_price) > max_sl_points:
                        self.stop_price = self._round_to_tick(signal_price - max_sl_points, tick)
                else:
                    if (self.stop_price - signal_price) > max_sl_points:
                        self.stop_price = self._round_to_tick(signal_price + max_sl_points, tick)

        self.current_trade_tags.clear()
        self.current_trade_lost = False

        self.position = "long" if is_long else "short"
        self.position_qty = size_each * self.p.NumTPLevels

        # Store original SL/TP for chart display
        self.original_entry_sl = self.stop_price
        self.original_tp_list = []

        for j in range(self.p.NumTPLevels):
            tag = f"{order_tag}_TP_{j + 1}"
            tp_price = tp_prices_list[j]
            self.original_tp_list.append(tp_price)

            self.order_tags.add(tag)
            self.current_trade_tags.add(tag)

            self.trade_tp_prices[tag] = tp_price
            self.trade_sl_prices[tag] = self.stop_price
            self.entry_prices[tag] = self.entry_price     # Actual fill price (for P&L)
            self.trade_entry_prices[tag] = self.entry_price
            self.order_stop_loss_type[tag] = True  # Initial SL

            self.trade_results[tag] = TradeResult(
                order_tag=tag,
                entry_price=self.entry_price,     # Fill price for P&L
                entry_time=fill_time,             # Time of fill bar (bar i+1)
                quantity=size_each,
                is_complete=False,
                is_long=is_long,
            )

        if self.p.EnableTrailingSL and self.p.TrailingSLAtTPLevel == 0:
            self.is_trailing_sl_active = True

        # MAE/MFE: track worst/best equity during this trade (for Monte Carlo Daily Signature)
        self.trade_pnl_at_entry = self.realized_pnl
        self.trade_mae = None
        self.trade_mfe = None
        self.trade_mae_time = None
        self.trade_mfe_time = None

    # ──────────────────────────────────────────────────
    # Exit position (mirrors ExitPosition)
    # ──────────────────────────────────────────────────
    def exit_position(self, signal: str, i: int, fill_price: Optional[float] = None):
        """Force-exit all open contracts. Uses fill_price if provided; else bar close ± slippage."""
        if self.position == "flat":
            return
        bar = self.bars[i]
        slip = self.p.SlippageTicks * self.p.TickSize
        if fill_price is not None:
            exit_price = fill_price
        else:
            if self.position == "long":
                exit_price = bar.close - slip
            else:
                exit_price = bar.close + slip
        for tag in list(self.order_tags):
            if tag in self.trade_results and not self.trade_results[tag].is_complete:
                tr = self.trade_results[tag]
                tr.is_complete = True
                tr.exit_price = exit_price
                tr.exit_time = bar.dt
                tr.exit_reason = signal
                tr.pnl = self.calc_trade_pnl(tr)
                if tr.pnl < 0:
                    tr.is_loss = True
                    self.last_loss_time = bar.dt
                else:
                    tr.is_win = True
                self.realized_pnl += tr.pnl
                self.total_trade_count += 1
        self._validate_current_trade_set()
        self.position = "flat"
        self.position_qty = 0

    # ──────────────────────────────────────────────────
    # Evaluate entry signals (mirrors EvaluateEntrySignals)
    # ──────────────────────────────────────────────────
    def evaluate_entry_signals(self, i: int):
        """Check all conditions for new entry or reverse-on-opposite."""
        bar = self.bars[i]
        price = bar.close
        now = timedelta(hours=bar.dt.hour, minutes=bar.dt.minute, seconds=bar.dt.second)
        p = self.p
        ind = self.ind

        # ORB gate
        if p.RequireORB and not self.range_locked:
            return

        orb_conditions_met = (self.range_locked and self.has_broken_out) if p.RequireORB else True

        # LastEntryHour check (handle overnight sessions)
        if self.start_ts < self.end_ts:
            within_last_entry = now <= self.last_entry_ts
        else:
            if now >= self.start_ts:
                within_last_entry = (self.last_entry_ts >= self.start_ts) and (now <= self.last_entry_ts) or (self.last_entry_ts < self.start_ts)
            else:
                within_last_entry = now <= self.last_entry_ts

        # Delay after loss
        can_enter_after_loss = True
        if p.DelayAfterLossMinutes > 0 and self.last_loss_time is not None:
            if (bar.dt - self.last_loss_time).total_seconds() / 60.0 < p.DelayAfterLossMinutes:
                can_enter_after_loss = False

        # Indicator values
        fast_ema_slope = ind.fast_ema[i] - ind.fast_ema[i - 1]
        slow_ema_slope = ind.slow_ema[i] - ind.slow_ema[i - 1]
        slope_threshold = p.EMASlopeThreshold * p.TickSize

        within_vwap_2std = True
        if p.UseVWAPStdDevFilter:
            within_vwap_2std = (price <= self.vwap.std2_upper and price >= self.vwap.std2_lower)

        # ─── New entry ───
        if orb_conditions_met and self.position == "flat" and within_last_entry and can_enter_after_loss:
            if p.RequireORB:
                above = price > self.range_high
                below = price < self.range_low
                range_above = ind.range_ema[i] > self.range_high
                range_below = ind.range_ema[i] < self.range_low
            else:
                above = False
                below = False
                range_above = False
                range_below = False

            vwap_val = self.vwap.vwap
            price_above_vwap = price > vwap_val
            price_below_vwap = price < vwap_val

            fast_slope_long = fast_ema_slope > slope_threshold
            fast_slope_short = fast_ema_slope < -slope_threshold
            slow_slope_long = slow_ema_slope > slope_threshold
            slow_slope_short = slow_ema_slope < -slope_threshold
            ema_slope_long = fast_slope_long and slow_slope_long
            ema_slope_short = fast_slope_short and slow_slope_short
            bullish_zone = ind.fast_ema[i] > ind.slow_ema[i]
            bearish_zone = ind.fast_ema[i] < ind.slow_ema[i]

            if not p.RequireORB:
                can_trade = True
            elif p.AllowTradingInRangeAfterBreak:
                can_trade = True
            else:
                can_trade = above or below

            if can_trade:
                adx_ok = (ind.adx_smooth[i] >= p.ADXMinimum) if p.UseADXFilter else True
                long_vwap_ok = True if p.AllowReversalTrades else price_above_vwap
                short_vwap_ok = True if p.AllowReversalTrades else price_below_vwap

                # RSI filter
                rsi_ok = True
                if p.UseRSIFilter:
                    rsi_val = ind.rsi[i]
                    if math.isnan(rsi_val):
                        rsi_ok = False

                if not p.RequireORB:
                    long_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] >= p.LongMinimumRSI)
                    short_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] <= p.ShortMaximumRSI)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        self.enter_entry(True, i)
                        return
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        self.enter_entry(False, i)
                        return
                elif p.AllowTradingInRangeAfterBreak:
                    long_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] >= p.LongMinimumRSI)
                    short_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] <= p.ShortMaximumRSI)
                    if adx_ok and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        self.enter_entry(True, i)
                        return
                    elif adx_ok and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        self.enter_entry(False, i)
                        return
                else:
                    long_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] >= p.LongMinimumRSI)
                    short_rsi_ok = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] <= p.ShortMaximumRSI)
                    if adx_ok and above and range_above and long_vwap_ok and within_vwap_2std and ema_slope_long and bullish_zone and rsi_ok and long_rsi_ok:
                        self.enter_entry(True, i)
                        return
                    elif adx_ok and below and range_below and short_vwap_ok and within_vwap_2std and ema_slope_short and bearish_zone and rsi_ok and short_rsi_ok:
                        self.enter_entry(False, i)
                        return

        # ─── Reverse on opposite signal ───
        if p.ReverseOnOppositeSignal and self.position != "flat":
            # Check if TP1 has been hit
            tp1_hit = False
            for tag in self.current_trade_tags:
                if tag in self.trade_results and self.trade_results[tag].is_win:
                    if "TP_1" in tag:
                        tp1_hit = True
                        break
            if not tp1_hit:
                vwap_val = self.vwap.vwap
                price_above_vwap = price > vwap_val
                price_below_vwap = price < vwap_val
                within_vwap_2std_opp = (price <= self.vwap.std2_upper and price >= self.vwap.std2_lower) if p.UseVWAPStdDevFilter else True
                ema_slope_long_opp = (fast_ema_slope > slope_threshold) and (slow_ema_slope > slope_threshold)
                ema_slope_short_opp = (fast_ema_slope < -slope_threshold) and (slow_ema_slope < -slope_threshold)
                bullish_zone = ind.fast_ema[i] > ind.slow_ema[i]
                bearish_zone = ind.fast_ema[i] < ind.slow_ema[i]

                if p.RequireORB:
                    above = price > self.range_high
                    below = price < self.range_low
                    range_above = ind.range_ema[i] > self.range_high
                    range_below = ind.range_ema[i] < self.range_low
                else:
                    above = False
                    below = False
                    range_above = False
                    range_below = False

                can_trade = (not p.RequireORB) or p.AllowTradingInRangeAfterBreak or (above or below)
                adx_ok_opp = (ind.adx_smooth[i] >= p.ADXMinimum) if p.UseADXFilter else True
                long_vwap_ok_opp = True if p.AllowReversalTrades else price_above_vwap
                short_vwap_ok_opp = True if p.AllowReversalTrades else price_below_vwap

                rsi_ok_opp = True
                if p.UseRSIFilter and not math.isnan(ind.rsi[i]):
                    rsi_ok_opp = True
                elif p.UseRSIFilter:
                    rsi_ok_opp = False

                opposite_signal = False
                if self.position == "long":
                    if can_trade:
                        short_rsi_ok_opp = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] <= p.ShortMaximumRSI)
                        if not p.RequireORB:
                            if adx_ok_opp and short_vwap_ok_opp and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone and rsi_ok_opp and short_rsi_ok_opp:
                                opposite_signal = True
                        elif p.AllowTradingInRangeAfterBreak:
                            if adx_ok_opp and short_vwap_ok_opp and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone and rsi_ok_opp and short_rsi_ok_opp:
                                opposite_signal = True
                        else:
                            if adx_ok_opp and below and range_below and short_vwap_ok_opp and within_vwap_2std_opp and ema_slope_short_opp and bearish_zone and rsi_ok_opp and short_rsi_ok_opp:
                                opposite_signal = True
                elif self.position == "short":
                    if can_trade:
                        long_rsi_ok_opp = (not p.UseRSIFilter) or (not math.isnan(ind.rsi[i]) and ind.rsi[i] >= p.LongMinimumRSI)
                        if not p.RequireORB:
                            if adx_ok_opp and long_vwap_ok_opp and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone and rsi_ok_opp and long_rsi_ok_opp:
                                opposite_signal = True
                        elif p.AllowTradingInRangeAfterBreak:
                            if adx_ok_opp and long_vwap_ok_opp and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone and rsi_ok_opp and long_rsi_ok_opp:
                                opposite_signal = True
                        else:
                            if adx_ok_opp and above and range_above and long_vwap_ok_opp and within_vwap_2std_opp and ema_slope_long_opp and bullish_zone and rsi_ok_opp and long_rsi_ok_opp:
                                opposite_signal = True

                if opposite_signal:
                    # Mark current trades as reversed
                    for t in list(self.current_trade_tags):
                        self.reversed_trades[t] = True
                    new_dir = self.position == "long"  # If long, reverse to short (False)
                    self.exit_position("ReverseOnOppositeSignal", i)
                    self.enter_entry(not new_dir, i)

    # ──────────────────────────────────────────────────
    # Main bar loop (mirrors OnBarUpdate)
    # ──────────────────────────────────────────────────
    def run(self, silent: bool = False) -> List[CompletedTrade]:
        """Run the full backtest. Returns list of completed trades.
        
        Args:
            silent: If True, suppress all print output (used during optimization).
        """
        if not silent:
            print(f"Running backtest on {self.n:,} bars...")
        import time as _time
        t0 = _time.time()
        report_interval = self.n // 20  # Report every 5%

        # Bulenox mode: multi-day trailing from peak; breach = stop for day; next day = fresh 50k (offset set in session_flag_reset)
        if self.p.BulenoxMode:
            self.peak_balance = self.p.BulenoxStartingBalance
            self.bulenox_breached = False
            self.bulenox_pnl_offset = 0.0

        for i in range(self.n):
            if not silent and report_interval > 0 and i > 0 and i % report_interval == 0:
                pct = i * 100 / self.n
                elapsed = _time.time() - t0
                print(f"  {pct:.0f}% ({i:,}/{self.n:,}) elapsed={elapsed:.1f}s  trades={len(self.completed_trades)} PnL=${self.realized_pnl:.2f}")
                if self.progress_callback:
                    self.progress_callback(i, self.n, len(self.completed_trades), self.realized_pnl)

            bar = self.bars[i]
            now = timedelta(hours=bar.dt.hour, minutes=bar.dt.minute, seconds=bar.dt.second)

            # Detect session boundary BEFORE any processing
            is_new_session = self.is_first_bar_of_session(i)

            # ── NT Engine: evaluate TP/SL fills FIRST (before OnBarUpdate) ──
            if self.position != "flat" and i > 0:
                self.check_tp_sl_fills(i)

            # ── MAE/MFE: update worst/best equity during current trade (intrabar range) ──
            if self.position != "flat" and i > 0:
                bar = self.bars[i]
                realized_since_entry = self.realized_pnl - self.trade_pnl_at_entry
                u_low = self.get_unrealized_pnl(bar.low)
                u_high = self.get_unrealized_pnl(bar.high)
                trade_pnl_at_low = realized_since_entry + u_low
                trade_pnl_at_high = realized_since_entry + u_high
                mae_candidate = min(trade_pnl_at_low, trade_pnl_at_high)
                mfe_candidate = max(trade_pnl_at_low, trade_pnl_at_high)
                if self.trade_mae is None:
                    self.trade_mae = mae_candidate
                    self.trade_mae_time = bar.dt
                elif mae_candidate < self.trade_mae:
                    self.trade_mae = mae_candidate
                    self.trade_mae_time = bar.dt
                if self.trade_mfe is None:
                    self.trade_mfe = mfe_candidate
                    self.trade_mfe_time = bar.dt
                elif mfe_candidate > self.trade_mfe:
                    self.trade_mfe = mfe_candidate
                    self.trade_mfe_time = bar.dt

            # ── Realtime drawdown check (first thing in OnBarUpdate) ──
            if self.position != "flat" and i > 0:
                realized_d = self.realized_pnl - self.daily_pnl_start
                unrealized = self.get_unrealized_pnl(bar.close)
                total_d = realized_d + unrealized

                if self.p.BulenoxMode:
                    # Bulenox: also enforce MaxDailyDrawdown (e.g. if set < 2500, daily cap applies first)
                    daily_loss = -min(0, total_d)
                    if daily_loss >= self.p.MaxDailyDrawdown and not self.daily_drawdown_breached:
                        self.daily_drawdown_breached = True
                        ep = self._drawdown_exit_fill_price(bar, realized_d, self.p.MaxDailyDrawdown, target_total_d=None)
                        self.exit_position("DailyLossLimit", i, fill_price=ep)
                    else:
                        # Bulenox: attempt balance = start + (realized - offset); breach = exit and stop for day; next day = fresh 50k
                        attempt_pnl = self.realized_pnl - self.bulenox_pnl_offset
                        total_balance = self.p.BulenoxStartingBalance + attempt_pnl + unrealized
                        self.peak_balance = max(self.peak_balance, total_balance)
                        if total_balance <= self.peak_balance - self.p.BulenoxTrailingDrawdown and not self.bulenox_breached:
                            self.bulenox_breached = True
                            # Target: after exit, attempt balance = peak - DD → realized_pnl = target_realized + offset
                            target_realized = self.peak_balance - self.p.BulenoxTrailingDrawdown - self.p.BulenoxStartingBalance
                            target_total_d = target_realized + self.bulenox_pnl_offset - self.daily_pnl_start
                            ep = self._drawdown_exit_fill_price(bar, realized_d, self.p.BulenoxTrailingDrawdown, target_total_d=target_total_d)
                            self.exit_position("BulenoxTrailingDD", i, fill_price=ep)
                            self.peak_balance = self.p.BulenoxStartingBalance + (self.realized_pnl - self.bulenox_pnl_offset)
                            # Keep bulenox_breached True for rest of day; session_flag_reset next day starts fresh 50k
                else:
                    # Daily drawdown (fixed from session start)
                    daily_loss = -min(0, total_d)
                    if daily_loss >= self.p.MaxDailyDrawdown and not self.daily_drawdown_breached:
                        self.daily_drawdown_breached = True
                        ep = self._drawdown_exit_fill_price(bar, realized_d, self.p.MaxDailyDrawdown, target_total_d=None)
                        self.exit_position("DailyLossLimit", i, fill_price=ep)

                # Profit target (realtime) — only when we didn't just breach
                if not self.bulenox_breached and not self.daily_drawdown_breached and self.p.StopAfterProfitReached > 0 and not self.profit_target_reached:
                    total_profit = max(0, total_d)
                    if total_profit >= self.p.StopAfterProfitReached:
                        self.profit_target_reached = True
                        self.exit_position("ProfitTarget_Realtime", i)

            # ── Phase 1 session reset: clear flags + safety close ──
            if is_new_session:
                self.session_flag_reset(i)

            # ── If drawdown/profit breached, skip ──
            if self.daily_drawdown_breached or (self.p.BulenoxMode and self.bulenox_breached):
                continue
            if self.p.StopAfterProfitReached > 0 and self.profit_target_reached:
                continue

            # ── Min bars check ──
            if i < self.min_bars:
                continue

            # ── Check indicators valid ──
            if (math.isnan(self.ind.fast_ema[i]) or math.isnan(self.ind.slow_ema[i])
                    or math.isnan(self.ind.atr[i]) or math.isnan(self.ind.atr_smooth[i])
                    or math.isnan(self.ind.adx[i]) or math.isnan(self.ind.adx_smooth[i])):
                continue

            # ── VWAP update ──
            self.vwap.update(bar)
            if math.isnan(self.vwap.vwap) or math.isnan(self.vwap.std2_upper) or math.isnan(self.vwap.std2_lower):
                continue

            # ── Trailing stops ──
            self.update_trailing_stops(i)

            # ── Phase 2 session reset: full state reset (after trailing) ──
            if is_new_session:
                self.session_full_reset(i)

            # ── Consecutive loss check ──
            if self.p.EnableConsecutiveLossStop and self.consecutive_loss_stop_active:
                continue

            # ── Profit target check ──
            if self.p.StopAfterProfitReached > 0 and self.profit_target_reached:
                continue

            # ── Bar-level drawdown check ──
            real_t = self.realized_pnl - self.daily_pnl_start
            unrl = self.get_unrealized_pnl(bar.close)
            total_pnl_bar = real_t + unrl
            profit_d = max(0, total_pnl_bar)

            if self.p.BulenoxMode:
                # Enforce MaxDailyDrawdown first (e.g. if set < 2500, daily cap applies)
                loss_d = -min(0, total_pnl_bar)
                if loss_d >= self.p.MaxDailyDrawdown and not self.daily_drawdown_breached:
                    self.daily_drawdown_breached = True
                    if self.position != "flat":
                        ep = self._drawdown_exit_fill_price(bar, real_t, self.p.MaxDailyDrawdown, target_total_d=None)
                        self.exit_position("DailyLossLimit", i, fill_price=ep)
                    continue
                attempt_pnl = self.realized_pnl - self.bulenox_pnl_offset
                total_balance_bar = self.p.BulenoxStartingBalance + attempt_pnl + unrl
                self.peak_balance = max(self.peak_balance, total_balance_bar)
                if total_balance_bar <= self.peak_balance - self.p.BulenoxTrailingDrawdown and not self.bulenox_breached:
                    self.bulenox_breached = True
                    if self.position != "flat":
                        target_realized = self.peak_balance - self.p.BulenoxTrailingDrawdown - self.p.BulenoxStartingBalance
                        target_total_d = target_realized + self.bulenox_pnl_offset - self.daily_pnl_start
                        ep = self._drawdown_exit_fill_price(bar, real_t, self.p.BulenoxTrailingDrawdown, target_total_d=target_total_d)
                        self.exit_position("BulenoxTrailingDD", i, fill_price=ep)
                    self.peak_balance = self.p.BulenoxStartingBalance + (self.realized_pnl - self.bulenox_pnl_offset)
                    # Keep bulenox_breached True for rest of day; session_flag_reset next day starts fresh 50k
                    continue
            else:
                loss_d = -min(0, total_pnl_bar)
                if loss_d >= self.p.MaxDailyDrawdown:
                    self.daily_drawdown_breached = True
                    if self.position != "flat":
                        ep = self._drawdown_exit_fill_price(bar, real_t, self.p.MaxDailyDrawdown, target_total_d=None)
                        self.exit_position("DailyLossLimit", i, fill_price=ep)
                    continue

            if self.p.StopAfterProfitReached > 0 and profit_d >= self.p.StopAfterProfitReached and not self.profit_target_reached:
                self.profit_target_reached = True
                if self.position != "flat":
                    self.exit_position("ProfitTargetReached", i)
                continue

            # ── Time window check ──
            if self.start_ts < self.end_ts:
                in_time_window = now >= self.start_ts and now < self.end_ts
            else:
                in_time_window = now >= self.start_ts or now < self.end_ts
            if not in_time_window:
                if self.position != "flat":
                    self.exit_position("TimeExit", i)
                continue

            # ── MACD update ──
            self.prev_macd = self.macd
            self.macd = self.ind.fast_ema[i] - self.ind.slow_ema[i]

            # ── ORB range building ──
            if self.p.RequireORB and not self.range_locked:
                if now >= self.start_ts and now < self.build_end_ts:
                    if not self.range_active:
                        self.range_start_bar = i
                    self.range_active = True
                    self.range_high = max(self.range_high, bar.high)
                    self.range_low = min(self.range_low, bar.low)
                    continue
                if self.range_active and now >= self.build_end_ts:
                    self.range_locked = True
                    if self.range_high == -1e18 or self.range_low == 1e18:
                        self.range_high = -1e18
                        self.range_low = 1e18
                        for k in range(self.range_start_bar, i + 1):
                            self.range_high = max(self.range_high, self.bars[k].high)
                            self.range_low = min(self.range_low, self.bars[k].low)
                continue

            # ── Yellow candle / breakout detection (ORB) ──
            if self.p.RequireORB:
                range_ema_cross_long = self.ind.range_ema[i] > self.range_high
                range_ema_cross_short = self.ind.range_ema[i] < self.range_low
                if (range_ema_cross_long or range_ema_cross_short) and self.range_locked and not self.has_broken_out:
                    self.has_broken_out = True

            # ── Entry / reversal signals ──
            self.evaluate_entry_signals(i)

        # ── End of backtest ──
        if not silent:
            elapsed = _time.time() - t0
            print(f"\nBacktest complete in {elapsed:.1f}s")
            print(f"  Total completed trades: {len(self.completed_trades)}")
            print(f"  Total realized PnL: ${self.realized_pnl:,.2f}")
        return self.completed_trades

    def tap_run(self):
        """Run the backtest and return self (for chaining)."""
        self.run()
        return self


# ═══════════════════════════════════════════════════════════════
# PART 9 — Run backtest and show results
# ═══════════════════════════════════════════════════════════════

def print_results(bt: BananaBacktester):
    """Print backtest results summary."""
    trades = bt.completed_trades
    if not trades:
        print("No trades.")
        return

    wins = [t for t in trades if t.total_pnl > 0]
    losses = [t for t in trades if t.total_pnl < 0]
    flat = [t for t in trades if t.total_pnl == 0]

    total_pnl = sum(t.total_pnl for t in trades)
    win_pnl = sum(t.total_pnl for t in wins)
    loss_pnl = sum(t.total_pnl for t in losses)
    avg_win = win_pnl / len(wins) if wins else 0
    avg_loss = loss_pnl / len(losses) if losses else 0
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    profit_factor = abs(win_pnl / loss_pnl) if loss_pnl != 0 else float('inf')

    # Max drawdown
    running_pnl = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        running_pnl += t.total_pnl
        if running_pnl > peak:
            peak = running_pnl
        dd = peak - running_pnl
        if dd > max_dd:
            max_dd = dd

    print("\n" + "=" * 60)
    print("          BACKTEST RESULTS — BananaAlgo")
    print("=" * 60)
    print(f"  Period: {trades[0].entry_time} -> {trades[-1].exit_time}")
    print(f"  Total Trades:    {len(trades)}")
    print(f"  Wins:            {len(wins)}  ({win_rate:.1f}%)")
    print(f"  Losses:          {len(losses)}")
    print(f"  Flat:            {len(flat)}")
    print(f"  Total PnL:       ${total_pnl:,.2f}")
    print(f"  Avg Win:         ${avg_win:,.2f}")
    print(f"  Avg Loss:        ${avg_loss:,.2f}")
    print(f"  Profit Factor:   {profit_factor:.2f}")
    print(f"  Max Drawdown:    ${max_dd:,.2f}")
    print("=" * 60)

    # Monthly breakdown
    monthly: Dict[str, float] = {}
    for t in trades:
        if t.exit_time:
            key = t.exit_time.strftime("%Y-%m")
            monthly[key] = monthly.get(key, 0.0) + t.total_pnl

    print("\nMonthly PnL:")
    for month in sorted(monthly.keys()):
        pnl = monthly[month]
        marker = "+" if pnl >= 0 else ""
        print(f"  {month}: {marker}${pnl:,.2f}")


if __name__ == "__main__":
    import time as _time

    DATA_FILE = "MNQ_Continuous_VolumeBased_2020-2026.txt"

    print(f"Loading data from {DATA_FILE}...")
    t0 = _time.time()
    bars = load_data(DATA_FILE)
    print(f"  Loaded {len(bars):,} bars in {_time.time()-t0:.1f}s")
    print(f"  Range: {bars[0].dt} -> {bars[-1].dt}")

    p = StrategyParams()

    print(f"\nComputing indicators...")
    t0 = _time.time()
    ind = compute_indicators(bars, p)
    print(f"  Done in {_time.time()-t0:.1f}s")

    # Run backtest
    bt = BananaBacktester(bars, ind, p)
    trades = bt.run()
    print_results(bt)
