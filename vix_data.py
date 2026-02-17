"""
VIX Data — Load CBOE Volatility Index for optimizer VIX-adaptation.

Loads daily VIX closing values for date-based analysis. Data sources (in priority order):
  1. GitHub finance-vix dataset (https://github.com/datasets/finance-vix) - primary source
  2. data/VIX.csv (format: date,close — date as YYYY-MM-DD or YYYYMMDD)
  3. Optional auto-fetch from Yahoo Finance when other sources are missing

Returns: dict mapping date_int (YYYYMMDD) -> VIX value (float)
"""
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

# Base paths (same as app.py)
_BASE_DIR = Path(__file__).parent
_DATA_DIR = _BASE_DIR / "data"
_VIX_CSV = _DATA_DIR / "VIX.csv"


def _parse_date(s: str) -> Optional[int]:
    """Parse date string to YYYYMMDD int. Supports YYYY-MM-DD, YYYYMMDD, MM/DD/YYYY, DD/MM/YYYY."""
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.year * 10000 + dt.month * 100 + dt.day
        except ValueError:
            continue
    return None


def fetch_vix_github() -> Dict[int, float]:
    """
    Fetch VIX data from GitHub finance-vix dataset.
    Source: https://github.com/datasets/finance-vix
    
    Returns:
        dict: date_int (YYYYMMDD) -> VIX close value, or empty if fetch fails
    """
    import urllib.request
    
    result = {}
    try:
        url = "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"
        req = urllib.request.Request(url, headers={"User-Agent": "BananaAlgo/1.0"})
        
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode('utf-8')
        
        lines = text.strip().split("\n")
        if len(lines) < 2:
            return result
        
        # Skip header row
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 5:
                continue
            
            date_str = parts[0].strip()
            try:
                # CLOSE is the 5th column (index 4)
                close = float(parts[4].strip())
            except (ValueError, IndexError):
                continue
            
            date_int = _parse_date(date_str)
            if date_int and 0 < close < 200:  # Sanity check
                result[date_int] = close
                
    except Exception as e:
        # Silently fail - will fall back to other sources
        pass
    
    return result


def load_vix_from_csv(filepath: Optional[Path] = None) -> Dict[int, float]:
    """
    Load VIX data from CSV file.
    
    Expected format: date in column 0, close/value in column 1.
    Header row is allowed (skipped if first value doesn't parse as date).
    
    Returns:
        dict: date_int (YYYYMMDD) -> VIX value
    """
    path = filepath or _VIX_CSV
    result = {}
    
    if not path.exists():
        return result
    
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            date_int = _parse_date(row[0])
            if date_int is None:
                continue
            try:
                val = float(row[1].strip().replace(",", ""))
                if 0 < val < 200:  # Sanity check
                    result[date_int] = val
            except (ValueError, IndexError):
                continue
    
    return result


def fetch_vix_yahoo(start_date: str, end_date: str) -> Dict[int, float]:
    """
    Fetch VIX data from Yahoo Finance (no auth, public CSV).
    Uses urllib — no extra dependencies.
    
    Args:
        start_date: YYYY-MM-DD
        end_date: YYYY-MM-DD
    
    Returns:
        dict: date_int -> VIX value, or empty if fetch fails
    """
    import urllib.request
    
    result = {}
    try:
        # Yahoo epoch timestamps
        from datetime import datetime as dt
        t1 = int(dt.strptime(start_date, "%Y-%m-%d").timestamp())
        t2 = int(dt.strptime(end_date, "%Y-%m-%d").timestamp())
        url = (
            f"https://query1.finance.yahoo.com/v7/finance/download/%5EVIX"
            f"?period1={t1}&period2={t2}&interval=1d&events=history"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "BananaAlgo/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode()
        
        lines = text.strip().split("\n")
        if len(lines) < 2:
            return result
        
        # Skip header
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 5:
                continue
            date_str = parts[0].strip()
            try:
                close = float(parts[4].strip())  # Adj Close or Close
            except (ValueError, IndexError):
                continue
            date_int = _parse_date(date_str)
            if date_int and 0 < close < 200:
                result[date_int] = close
    except Exception:
        pass  # Return empty on any error
    
    return result


def load_vix_for_date_range(
    start_date_int: int,
    end_date_int: int,
    csv_path: Optional[Path] = None,
    auto_fetch: bool = True,
    prefer_github: bool = True,
) -> Dict[int, float]:
    """
    Load VIX data covering the given date range.
    
    Priority order (if prefer_github=True):
      1. GitHub finance-vix dataset (comprehensive historical data)
      2. Local CSV file (data/VIX.csv)
      3. Yahoo Finance (if auto_fetch=True and data still missing)
    
    Args:
        start_date_int: YYYYMMDD
        end_date_int: YYYYMMDD
        csv_path: Optional custom CSV path
        auto_fetch: If True, try Yahoo when other sources have no/missing data
        prefer_github: If True, try GitHub dataset first (recommended)
    
    Returns:
        dict: date_int -> VIX value (may be partial if data unavailable)
    """
    vix = {}
    
    # Priority 1: GitHub dataset (most comprehensive)
    if prefer_github:
        github_data = fetch_vix_github()
        if github_data:
            vix.update(github_data)
    
    # Priority 2: Local CSV
    csv_data = load_vix_from_csv(csv_path)
    for k, v in csv_data.items():
        if k not in vix:  # Don't overwrite GitHub data
            vix[k] = v
    
    # Build YYYY-MM-DD for Yahoo
    def to_iso(d: int) -> str:
        y = d // 10000
        m = (d % 10000) // 100
        day = d % 100
        return f"{y:04d}-{m:02d}-{day:02d}"
    
    start_iso = to_iso(start_date_int)
    end_iso = to_iso(end_date_int)
    
    # Priority 3: Check coverage and fetch from Yahoo if needed
    need_fetch = auto_fetch
    if vix:
        min_d = min(vix.keys())
        max_d = max(vix.keys())
        if min_d <= start_date_int and max_d >= end_date_int:
            need_fetch = False
    
    if need_fetch:
        fetched = fetch_vix_yahoo(start_iso, end_iso)
        for k, v in fetched.items():
            if k not in vix:  # Don't overwrite existing data
                vix[k] = v
    
    # Filter to requested date range
    return {d: v for d, v in vix.items() if start_date_int <= d <= end_date_int}


def get_vix_for_trade(exit_time: str, vix_by_date: Dict[int, float]) -> Optional[float]:
    """
    Get VIX value for a trade given its exit_time string.
    
    Args:
        exit_time: "YYYY-MM-DD HH:MM" or similar
        vix_by_date: dict from load_vix_for_date_range
    
    Returns:
        VIX value or None if not available
    """
    if not vix_by_date or not exit_time:
        return None
    date_part = exit_time.split()[0] if " " in exit_time else exit_time[:10]
    date_int = _parse_date(date_part)
    return vix_by_date.get(date_int) if date_int else None


def compute_vix_stratified_metrics(
    trades: list,
    vix_by_date: Dict[int, float],
    buckets: Optional[list] = None,
) -> dict:
    """
    Stratify trades by VIX level and compute metrics per bucket.
    
    Args:
        trades: list of dicts with 'pnl' and 'exit_time'
        vix_by_date: dict from load_vix_for_date_range
        buckets: list of (min_vix, max_vix, label) e.g. [(0,15,"Low"), (15,20,"Med"), ...]
                 Default: 0-15 Low, 15-20 Med, 20-25 Elevated, 25+ High
    
    Returns:
        dict with keys per bucket: pnl, trades, win_rate, sharpe (approx), avg_vix
        plus 'trades_without_vix' count
    """
    if buckets is None:
        buckets = [
            (0, 15, "Low (<15)"),
            (15, 20, "Med (15-20)"),
            (20, 25, "Elevated (20-25)"),
            (25, 999, "High (25+)"),
        ]
    
    import math
    import statistics as _stat
    
    result = {"buckets": {}, "trades_without_vix": 0}
    
    # Group trades by bucket
    bucket_trades = {label: [] for _, _, label in buckets}
    
    for t in trades:
        pnl = t.get("pnl", 0)
        exit_time = t.get("exit_time", "")
        vix_val = get_vix_for_trade(exit_time, vix_by_date) if vix_by_date else None
        
        if vix_val is None:
            result["trades_without_vix"] += 1
            continue
        
        for vmin, vmax, label in buckets:
            if vmin <= vix_val < vmax:
                bucket_trades[label].append({"pnl": pnl, "vix": vix_val})
                break
    
    for vmin, vmax, label in buckets:
        tr = bucket_trades[label]
        if not tr:
            result["buckets"][label] = {
                "pnl": 0, "trades": 0, "win_rate": 0,
                "sharpe": 0, "avg_vix": 0, "min_vix": 0, "max_vix": 0,
            }
            continue
        
        pnls = [x["pnl"] for x in tr]
        vixs = [x["vix"] for x in tr]
        total_pnl = sum(pnls)
        n = len(pnls)
        wins = [p for p in pnls if p > 0]
        win_rate = len(wins) / n * 100 if n else 0
        
        sharpe = 0
        if n > 1 and _stat.stdev(pnls) > 0:
            sharpe = (_stat.mean(pnls) / _stat.stdev(pnls)) * math.sqrt(252)
        
        result["buckets"][label] = {
            "pnl": round(total_pnl, 2),
            "trades": n,
            "win_rate": round(win_rate, 1),
            "sharpe": round(sharpe, 2),
            "avg_vix": round(sum(vixs) / n, 1),
            "min_vix": round(min(vixs), 1),
            "max_vix": round(max(vixs), 1),
        }
    
    return result
