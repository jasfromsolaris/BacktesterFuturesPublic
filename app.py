"""
BananaAlgo — Web Application
FastAPI backend serving backtest API + static dashboard.
"""
import os
import sys
import logging

# ── Load environment variables from .env file if it exists ──
try:
    from dotenv import load_dotenv
    load_dotenv()  # cwd (e.g. when running from project root)
    # When run from desktop shortcut (.exe), cwd may not be project folder; load from exe/script dir
    _env_dir = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
    load_dotenv(os.path.join(_env_dir, ".env"))
except ImportError:
    pass  # python-dotenv not installed, skip

import time
import asyncio
import gc
import math
import copy
import json
import statistics as _stat
import numpy as np
from bisect import bisect_left
from pathlib import Path
from dataclasses import asdict
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
from datetime import datetime

from fastapi import FastAPI, Request, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# ── Import backtester engine ──
from backtester import (
    StrategyParams, Bar, Indicators, load_data, compute_indicators,
    BananaBacktester,
)


def _normalize_locale_number(val, expect_int: bool = False):
    """Convert value to int/float, handling comma as decimal separator (e.g. 0,25 -> 0.25)."""
    if val is None:
        return 0 if expect_int else 0.0
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return int(val) if expect_int else float(val)
    if isinstance(val, str):
        s = val.strip().replace(",", ".")
        try:
            n = float(s)
            return int(n) if expect_int else n
        except ValueError:
            return 0 if expect_int else 0.0
    return 0 if expect_int else 0.0


def _normalize_params_for_strategy(params_dict: dict) -> dict:
    """Normalize param values for StrategyParams, handling locale decimals (comma -> period)."""
    defaults = asdict(StrategyParams())
    out = {}
    for k, v in params_dict.items():
        if k not in defaults:
            continue
        default_val = defaults[k]
        if isinstance(default_val, bool):
            out[k] = bool(v) if v is not None else default_val
        elif isinstance(default_val, str):
            if k == 'TPSLMode' and v in (0, 1, True, False):
                out[k] = "DollarAmount" if v else "ATR"
            else:
                out[k] = str(v).strip() if v is not None else default_val
        elif isinstance(default_val, int):
            out[k] = _normalize_locale_number(v, expect_int=True)
        else:
            out[k] = _normalize_locale_number(v, expect_int=False)
    # Only 5 TP levels are defined (ATRMultiplierTP1–TP5 / DollarTP1–TP5); cap to avoid index errors
    if "NumTPLevels" in out:
        out["NumTPLevels"] = max(1, min(5, int(out["NumTPLevels"])))
    return out

# ── Import Monte Carlo simulation ──
from monte_carlo_prop import (
    PropFirmParams, SimulationResults,
    build_daily_signatures_from_trades_json,
    run_monte_carlo_from_daily_signatures,
)

# ── Import optimizer engine ──
from optimizer import (
    ParamSpace, run_optimization,
    walk_forward_score, cpcv_score, compute_fold_metrics,
)

# ── Import Numba-compiled fast backtest kernel ──
from backtester_numba import (
    bars_to_arrays, indicators_to_arrays,
    params_to_arrays, run_fast_backtest, warmup_kernel,
)


# ═══════════════════════════════════════════════════════════
# App setup
# ═══════════════════════════════════════════════════════════

# Data file: discovered at load from data folder(s), not hardcoded
_loaded_data_file = None  # Filename of the .txt bar export actually loaded (set after load)

# Handle PyInstaller bundle paths
if hasattr(sys, '_MEIPASS'):
    # Running from PyInstaller bundle
    # Static files are in the bundle (sys._MEIPASS), but data files should be next to executable
    BUNDLE_DIR = Path(sys._MEIPASS)  # Where bundled files are extracted
    EXE_DIR = Path(sys.executable).parent  # Where executable is located (for data files)
    BASE_DIR = BUNDLE_DIR  # Use bundle dir for static files
    DATA_DIR = EXE_DIR / "data"  # Data files go next to executable
    # Store EXE_DIR for fallback data file lookups
    _EXE_DIR = EXE_DIR
    # In bundle mode, user data (templates, saved backtests) lives next to the exe
    def _optimizer_templates_dir():
        return EXE_DIR / "optimizer_templates"
else:
    # Running from source
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"  # Dedicated folder for data files
    _EXE_DIR = None  # Not in bundle
    def _optimizer_templates_dir():
        return BASE_DIR / "optimizer_templates"

app = FastAPI(title="BananaAlgo")

# Thread pool for CPU-bound backtest work
executor = ThreadPoolExecutor(max_workers=2)


# ═══════════════════════════════════════════════════════════
# Centralized logging (file + console) for crash diagnosis
# ═══════════════════════════════════════════════════════════
def _setup_app_logging():
    """Configure logging to app.log (next to exe or project root) and console."""
    log_dir = _EXE_DIR if _EXE_DIR else BASE_DIR
    log_file = log_dir / "app.log"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        log_file = Path("app.log")  # fallback cwd
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    if not root.handlers:
        root.addHandler(fh)
        root.addHandler(ch)
    return log_file


# Will be set after BASE_DIR/_EXE_DIR exist
_app_log_file = None


def app_log(level: str, msg: str, *args, exc_info=False, extra_section: str = None):
    """Log to app logger (file gets DEBUG, console INFO). Section can be 'backtest', 'prop_sim', 'optimizer', 'agent'."""
    section = extra_section or "app"
    logger = logging.getLogger(section)
    getattr(logger, level.lower())(msg, *args, exc_info=exc_info)


def _app_log_file_path():
    global _app_log_file
    if _app_log_file is None:
        try:
            _app_log_file = _setup_app_logging()
        except Exception:
            _app_log_file = Path("app.log")
    return _app_log_file


# Initialize logging at import (BASE_DIR / _EXE_DIR already set above)
try:
    _app_log_file = _setup_app_logging()
    _log_path = str(_app_log_file.resolve() if hasattr(_app_log_file, "resolve") else _app_log_file)
    logging.getLogger("app").info("App logging initialized; log file: %s", _log_path)
except Exception as e:
    _app_log_file = None
    print(f"[WARN] Logging init failed: {e}", flush=True)


def _excepthook(typ, value, tb):
    """Log uncaught exceptions to app log file before re-raising."""
    try:
        import traceback
        msg = "".join(traceback.format_exception(typ, value, tb))
        app_log("error", "UNCAUGHT EXCEPTION: %s\n%s", value, msg, extra_section="app")
    except Exception:
        pass
    sys.__excepthook__(typ, value, tb)


sys.excepthook = _excepthook

# Global bar data (loaded once at startup)
bars = None
bar_arrays = None   # Numba struct-of-arrays (converted once at startup)
data_info = {}
data_loading = False  # Track if data is still loading
data_ready = False    # Track if data is ready

# Last backtest state (for trade chart requests)
last_indicators = None
last_completed_trades = None

# Progress tracking (updated by backtest thread, read by polling endpoint)
backtest_progress = {
    "phase": "idle",    # "idle" | "indicators" | "backtest" | "done"
    "percent": 0,
    "bars_done": 0,
    "total_bars": 0,
    "trades": 0,
    "pnl": 0.0,
}

# Optimizer progress tracking
optimizer_progress = {
    "status": "idle",        # "idle" | "running" | "done" | "cancelled"
    "method": "",
    "evals_done": 0,
    "evals_total": 0,
    "best_score": None,
    "best_params": None,
    "elapsed_sec": 0,
    "top_results": [],       # Top 20 results (sorted by score)
    "logs": [],              # Log messages (max 100 entries)
}
optimizer_cancel_flag = False
_optimizer_results_buffer = []  # Buffer to maintain top 20 during optimization
_last_prop_sim_result = None  # Last Funded Stats / run_prop_sim result (API or agent); exposed in get_context


def _sanitize_for_json(obj):
    """Recursively replace inf/-inf/nan (and numpy equivalents) with JSON-serializable values."""
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    # Handle float and numpy scalar types
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if math.isnan(x):
            return None
        if math.isinf(x):
            return 1e30 if x > 0 else -1e30
        return x
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj

# Non-data .txt files to ignore when discovering bar export files
_DATA_FILE_EXCLUDE = {"requirements.txt", "readme.txt", ".gitignore"}


def _discover_data_files():
    """Find all .txt bar-export candidates in DATA_DIR only. Returns list of Path, sorted by name (first = default)."""
    out = []
    if not DATA_DIR.exists():
        return out
    for f in sorted(DATA_DIR.glob("*.txt")):
        if f.name.lower() in _DATA_FILE_EXCLUDE:
            continue
        out.append(f)
    return sorted(out, key=lambda p: p.name)


def _load_data_background():
    """Load data in background thread (non-blocking)."""
    global bars, bar_arrays, data_info, data_loading, data_ready, _loaded_data_file
    
    data_loading = True
    data_ready = False
    
    try:
        # Create data directory if it doesn't exist
        DATA_DIR.mkdir(exist_ok=True)
        
        # Discover any .txt bar export files in data folder(s); use first (sorted by name) as default
        candidates = _discover_data_files()
        if not candidates:
            error_msg = (
                "CRITICAL ERROR: No data file found.\n\n"
                "Put one or more bar export .txt files (e.g. NT Bar Export format) in the 'data' folder.\n"
                f"Folder: {DATA_DIR}\n\n"
                "Excluded: README.txt, requirements.txt"
            )
            print(error_msg)
            if _EXE_DIR:
                if sys.platform == 'win32':
                    try:
                        import ctypes
                        ctypes.windll.user32.MessageBoxW(0, error_msg, "BananaAlgo - Data File Missing", 0x10)  # MB_ICONERROR
                    except Exception:
                        pass
                elif sys.platform == 'darwin':
                    try:
                        import tkinter as tk
                        from tkinter import messagebox
                        root = tk.Tk()
                        root.withdraw()
                        messagebox.showerror("BananaAlgo - Data File Missing", error_msg)
                        root.destroy()
                    except Exception:
                        pass
            raise FileNotFoundError(error_msg)
        
        data_path = candidates[0]
        _loaded_data_file = data_path.name
        
        print(f"Loading data from {data_path}...")
        t0 = time.time()
        bars = load_data(str(data_path))
        elapsed = time.time() - t0
        print(f"  Loaded {len(bars):,} bars in {elapsed:.1f}s")
        if bars:
            data_info = {
                "total_bars": len(bars),
                "start_date": bars[0].dt.strftime("%Y-%m-%d"),
                "end_date": bars[-1].dt.strftime("%Y-%m-%d"),
                "file": _loaded_data_file,
            }
            # Convert to NumPy struct-of-arrays for Numba kernel
            print("  Converting bar data to NumPy arrays...")
            t1 = time.time()
            bar_arrays = bars_to_arrays(bars)
            print(f"  Converted in {time.time()-t1:.1f}s")
            # Warmup Numba kernel (compiles on first call, cached after)
            print("  Warming up Numba JIT kernel (first-time compile)...")
            t2 = time.time()
            warmup_kernel()
            print(f"  Numba kernel ready in {time.time()-t2:.1f}s")
            
            # Warmup Monte Carlo Numba (JIT compile for MC / Funded Stats)
            try:
                from monte_carlo_numba import run_monte_carlo_signatures_fast
                import numpy as np
                # Minimal signature-style arrays to trigger JIT
                _ = run_monte_carlo_signatures_fast(
                    np.array([[0, 1]], dtype=np.int32),
                    np.array([100.0, -50.0], dtype=np.float64),
                    np.array([0, 1, 2], dtype=np.int32),
                    np.array([50.0, 100.0, -50.0], dtype=np.float64),
                    np.array([0, 1, 1], dtype=np.int8),
                    {"starting_balance": 50000.0, "profit_target": 3000.0, "trailing_drawdown": 2500.0},
                    "bulenox50k",
                )
                print("  Monte Carlo Numba warmup done")
            except Exception:
                pass

        print(f"  Range: {data_info.get('start_date')} -> {data_info.get('end_date')}")
        print("  Ready.")
        data_ready = True
    except Exception as e:
        print(f"  Error loading data: {e}")
    finally:
        data_loading = False


@app.on_event("startup")
async def startup():
    """Start server immediately, load data in background."""
    # Start data loading in background thread (non-blocking)
    loading_thread = threading.Thread(target=_load_data_background, daemon=True)
    loading_thread.start()
    print("Server started. Loading data in background...")


# ═══════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════

def _find_bar_index(target_dt):
    """Binary search for bar index closest to target datetime (uses global bars)."""
    lo, hi = 0, len(bars) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if bars[mid].dt < target_dt:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _find_bar_index_in_list(bars_list, target_dt):
    """Binary search for bar index in a given list of bars. Clamps to valid range."""
    if not bars_list:
        return 0
    n = len(bars_list)
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if bars_list[mid].dt < target_dt:
            lo = mid + 1
        else:
            hi = mid
    return min(max(0, lo), n - 1)


def _build_one_trade_chart(t, trade_idx: int, bars_list, indicators, total_trades: int) -> dict:
    """Build the same structure as get_trade_chart for one trade (for embedding in saved backtest)."""
    BARS_BEFORE = 60
    BARS_AFTER = 30
    if not bars_list or t.entry_time is None or t.exit_time is None:
        return None
    entry_idx = _find_bar_index_in_list(bars_list, t.entry_time)
    exit_idx = _find_bar_index_in_list(bars_list, t.exit_time)
    start_idx = max(0, entry_idx - BARS_BEFORE)
    end_idx = min(len(bars_list) - 1, exit_idx + BARS_AFTER)

    candles = []
    fast_ema = []
    slow_ema = []
    for i in range(start_idx, end_idx + 1):
        b = bars_list[i]
        ts = b.dt.strftime("%Y-%m-%d %H:%M:%S")
        candles.append([ts, b.open, b.high, b.low, b.close, b.volume])
        fe = indicators.fast_ema[i] if i < len(indicators.fast_ema) else None
        se = indicators.slow_ema[i] if i < len(indicators.slow_ema) else None
        fast_ema.append(round(fe, 4) if fe and not math.isnan(fe) else None)
        slow_ema.append(round(se, 4) if se and not math.isnan(se) else None)

    dur_min = round((t.exit_time - t.entry_time).total_seconds() / 60, 1) if t.entry_time and t.exit_time else 0
    trade_info = {
        "id": trade_idx + 1,
        "direction": "Long" if t.is_long else "Short",
        "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_price": round(t.avg_entry, 2),
        "pnl": round(t.total_pnl, 2),
        "contracts": t.total_contracts,
        "duration_min": dur_min,
        "wins": t.wins,
        "losses": t.losses,
    }
    raw_fills = [
        {"time": f.time.strftime("%Y-%m-%d %H:%M:%S"), "price": round(f.price, 2), "reason": f.reason,
         "pnl": round(f.pnl, 2), "tp_level": f.tp_level, "qty": getattr(f, "quantity", 0) or 1}
        for f in t.fills if f.time
    ]
    groups = {}
    for rf in raw_fills:
        key = (rf["time"], rf["price"])
        if key not in groups:
            groups[key] = {**rf, "qty": rf["qty"], "pnl": rf["pnl"]}
        else:
            groups[key]["qty"] += rf["qty"]
            groups[key]["pnl"] += rf["pnl"]
    fill_markers = list(groups.values())
    levels = [{"price": round(t.sl_price, 2), "label": "SL", "type": "sl"}]
    for i, tp in enumerate(t.tp_prices):
        levels.append({"price": round(tp, 2), "label": f"TP{i+1}", "type": "tp"})
    orb = None
    if t.orb_high is not None and t.orb_low is not None:
        orb = {"high": round(t.orb_high, 2), "low": round(t.orb_low, 2)}
    return {
        "trade": trade_info,
        "candles": candles,
        "fast_ema": fast_ema,
        "slow_ema": slow_ema,
        "fill_markers": fill_markers,
        "levels": levels,
        "orb": orb,
        "total_trades": total_trades,
    }


def _build_trade_charts(trades, bars_list, indicators) -> list:
    """Build trade chart data for all trades (for inclusion in backtest result / saved file)."""
    if not trades or not bars_list or indicators is None:
        return []
    out = []
    for i, t in enumerate(trades):
        payload = _build_one_trade_chart(t, i, bars_list, indicators, len(trades))
        if payload:
            out.append(payload)
    return out


# ═══════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return FileResponse(
        str(BASE_DIR / "static" / "index.html"),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )


@app.get("/optimize")
async def optimize_page():
    optimize_path = BASE_DIR / "static" / "optimize.html"
    if not optimize_path.exists():
        raise FileNotFoundError(f"optimize.html not found at {optimize_path}")
    print(f"[ROUTE] Serving optimize.html from {optimize_path}")
    return FileResponse(
        str(optimize_path),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Content-Type": "text/html; charset=utf-8"
        }
    )


@app.get("/stats")
async def stats_page():
    return FileResponse(
        str(BASE_DIR / "static" / "stats.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/funded")
async def funded_page():
    return FileResponse(
        str(BASE_DIR / "static" / "funded.html"),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )


@app.get("/guide")
async def guide_page():
    return FileResponse(
        str(BASE_DIR / "static" / "guide.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/community")
async def community_page():
    return FileResponse(
        str(BASE_DIR / "static" / "community.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/login")
async def login_page():
    return FileResponse(
        str(BASE_DIR / "static" / "login.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/downloads")
async def downloads_page():
    return FileResponse(
        str(BASE_DIR / "static" / "downloads.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


# Download links — change these URLs in the backend to point to your algo/data-loader files
DOWNLOAD_LINKS = [
    {"name": "BananaAlgo Algorithm", "description": "The complete NinjaTrader trading algorithm (BananaAlgoV1.1.7.0). Import this into NinjaTrader to run the strategy live or for additional backtesting.", "url": "https://www.dropbox.com/scl/fi/96cphefywjxolle8isj06/BananaAlgoV1.1.9.0.zip?rlkey=fb9ee4otcu6wswi8hd84c2x4z&st=ipyg1sux&dl=1"},
    {"name": "ExportBars.cs", "description": "NinjaScript strategy to export bar data from NinjaTrader in the exact format BananaAlgo expects. See the Data Loading Guide for instructions.", "url": "https://www.dropbox.com/scl/fi/bche6vdlz6w0xd4ekocyq/ExportBars.zip?rlkey=mk9ucatz4ric76sp3pwdz9wc5&st=rb1yugj1&dl=1"},
]


@app.get("/api/download-links")
async def get_download_links():
    """Return download links for the algo and data loader. Configure URLs in DOWNLOAD_LINKS."""
    return DOWNLOAD_LINKS


@app.get("/settings")
async def settings_page():
    return FileResponse(
        str(BASE_DIR / "static" / "settings.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/agent")
async def agent_page():
    return FileResponse(
        str(BASE_DIR / "static" / "agent.html"),
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


@app.get("/api/info")
async def get_info():
    """Return data file info, including loading status."""
    info = dict(data_info) if data_info else {}
    info["loading"] = data_loading
    info["ready"] = data_ready
    return info

@app.get("/api/loading-status")
async def get_loading_status():
    """Return current loading status."""
    return {
        "loading": data_loading,
        "ready": data_ready,
        "has_data": bars is not None,
    }


@app.get("/api/defaults")
async def get_defaults():
    """Return default strategy parameters."""
    try:
        d = asdict(StrategyParams())
        return d
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/backtest")
async def api_backtest(request: Request):
    app_log("info", "BACKTEST: request received (data_ready=%s, bars=%s)", data_ready, bars is not None, extra_section="backtest")
    # Wait for data to be ready if still loading
    if data_loading and not data_ready:
        app_log("debug", "BACKTEST: waiting for data load...", extra_section="backtest")
        # Wait up to 60 seconds for data to load
        for _ in range(600):
            await asyncio.sleep(0.1)
            if data_ready or not data_loading:
                break
        if not data_ready:
            app_log("warning", "BACKTEST: data still loading, returning 503", extra_section="backtest")
            return JSONResponse(status_code=503, content={"error": "Data is still loading. Please wait..."})
    
    if bars is None:
        app_log("warning", "BACKTEST: bars is None, returning 503", extra_section="backtest")
        return JSONResponse(status_code=503, content={"error": "Data not loaded yet. Please wait..."})
    """Run a backtest with the given parameters."""
    try:
        body = await request.json()
    except Exception as e:
        app_log("error", "BACKTEST: request.json() failed: %s", e, exc_info=True, extra_section="backtest")
        return JSONResponse(status_code=400, content={"error": str(e)})

    # Extract data file (if provided)
    data_file = body.get("DataFile", None)
    
    # Filter to valid StrategyParams keys
    valid_keys = set(asdict(StrategyParams()).keys())
    params_dict = {}
    for k, v in body.items():
        if k in valid_keys:
            params_dict[k] = v
    app_log("info", "BACKTEST: params_dict keys=%s, data_file=%s", list(params_dict.keys()), data_file, extra_section="backtest")

    loop = asyncio.get_event_loop()
    try:
        app_log("debug", "BACKTEST: submitting _run_backtest_sync to executor", extra_section="backtest")
        result = await loop.run_in_executor(executor, _run_backtest_sync, params_dict, data_file)
        app_log("info", "BACKTEST: completed successfully, trades=%s", len(result.get("trades", [])) if isinstance(result, dict) else "?", extra_section="backtest")
        return result
    except Exception as e:
        app_log("error", "BACKTEST: exception: %s", e, exc_info=True, extra_section="backtest")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/progress")
async def get_progress():
    """Return current backtest progress (polled by frontend)."""
    return backtest_progress


@app.get("/api/optimizer-progress")
async def get_optimizer_progress():
    """Return current optimizer progress (polled by frontend)."""
    try:
        # Ensure optimizer_progress has all required keys
        if "logs" not in optimizer_progress:
            optimizer_progress["logs"] = []
        if "top_results" not in optimizer_progress:
            optimizer_progress["top_results"] = []
        # Sanitize so inf/-inf/nan in scores don't break JSON
        return _sanitize_for_json(optimizer_progress)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/optimizer-cancel")
async def cancel_optimizer():
    """Cancel a running optimization."""
    global optimizer_cancel_flag, optimizer_progress
    optimizer_cancel_flag = True
    # Update progress status to cancelled so new optimizations can start
    if optimizer_progress.get("status") == "running":
        optimizer_progress["status"] = "cancelled"
    return {"status": "cancel_requested"}


@app.get("/api/custom-formula-vars")
async def get_custom_formula_vars():
    """Return all variable names (and descriptions) available in custom formula objective."""
    names = sorted(CUSTOM_FORMULA_DEFAULT_NAMESPACE.keys())
    variables = [
        {"name": n, "description": CUSTOM_FORMULA_VAR_DESCRIPTIONS.get(n, "Metric")}
        for n in names
    ]
    return {"variables": variables}


@app.post("/api/restore-backtest")
async def restore_backtest(request: Request):
    """Re-run a backtest with given parameters to restore trade chart data in memory."""
    try:
        body = await request.json()
        params_dict = body.get("params")
        data_file = body.get("data_file")
        
        if not params_dict:
            return JSONResponse(status_code=400, content={"error": "Parameters required"})
        
        # Re-run backtest in thread pool to populate memory (non-blocking)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, _run_backtest_sync, params_dict, data_file)
        return {"success": True, "trades_count": len(last_completed_trades) if last_completed_trades else 0}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/trade-chart/{trade_idx}")
async def get_trade_chart(trade_idx: int):
    """Return candlestick data + overlays for a specific trade."""
    if last_completed_trades is None or last_indicators is None:
        return JSONResponse(status_code=400, content={"error": "No backtest results available. Please re-run the backtest or load saved settings and run again."})

    if trade_idx < 0 or trade_idx >= len(last_completed_trades):
        return JSONResponse(status_code=404, content={"error": "Trade index out of range"})

    t = last_completed_trades[trade_idx]
    if t.entry_time is None or t.exit_time is None:
        return JSONResponse(status_code=400, content={"error": "Trade has no entry/exit time"})

    # Find bar window: 60 bars before entry, trade duration, 30 bars after exit
    BARS_BEFORE = 60
    BARS_AFTER = 30

    entry_idx = _find_bar_index(t.entry_time)
    exit_idx = _find_bar_index(t.exit_time)

    start_idx = max(0, entry_idx - BARS_BEFORE)
    end_idx = min(len(bars) - 1, exit_idx + BARS_AFTER)

    # Build candle data
    candles = []
    fast_ema = []
    slow_ema = []
    for i in range(start_idx, end_idx + 1):
        b = bars[i]
        ts = b.dt.strftime("%Y-%m-%d %H:%M:%S")
        candles.append([ts, b.open, b.high, b.low, b.close, b.volume])

        fe = last_indicators.fast_ema[i] if i < len(last_indicators.fast_ema) else None
        se = last_indicators.slow_ema[i] if i < len(last_indicators.slow_ema) else None
        fast_ema.append(round(fe, 4) if fe and not math.isnan(fe) else None)
        slow_ema.append(round(se, 4) if se and not math.isnan(se) else None)

    # Build trade info
    dur_min = round((t.exit_time - t.entry_time).total_seconds() / 60, 1) if t.entry_time and t.exit_time else 0
    trade_info = {
        "id": trade_idx + 1,
        "direction": "Long" if t.is_long else "Short",
        "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
        "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        "entry_price": round(t.avg_entry, 2),
        "pnl": round(t.total_pnl, 2),
        "contracts": t.total_contracts,
        "duration_min": dur_min,
        "wins": t.wins,
        "losses": t.losses,
    }

    # Build fill markers; consolidate same-time same-price exits
    raw_fills = [
        {"time": f.time.strftime("%Y-%m-%d %H:%M:%S"), "price": round(f.price, 2), "reason": f.reason,
         "pnl": round(f.pnl, 2), "tp_level": f.tp_level, "qty": getattr(f, "quantity", 0) or 1}
        for f in t.fills if f.time
    ]
    # Group by (time, price) to combine multi-contract exits
    groups = {}
    for rf in raw_fills:
        key = (rf["time"], rf["price"])
        if key not in groups:
            groups[key] = {**rf, "qty": rf["qty"], "pnl": rf["pnl"]}
        else:
            groups[key]["qty"] += rf["qty"]
            groups[key]["pnl"] += rf["pnl"]
    fill_markers = list(groups.values())

    # TP/SL levels
    levels = []
    levels.append({"price": round(t.sl_price, 2), "label": "SL", "type": "sl"})
    for i, tp in enumerate(t.tp_prices):
        levels.append({"price": round(tp, 2), "label": f"TP{i+1}", "type": "tp"})

    # ORB range
    orb = None
    if t.orb_high is not None and t.orb_low is not None:
        orb = {"high": round(t.orb_high, 2), "low": round(t.orb_low, 2)}

    return {
        "trade": trade_info,
        "candles": candles,
        "fast_ema": fast_ema,
        "slow_ema": slow_ema,
        "fill_markers": fill_markers,
        "levels": levels,
        "orb": orb,
        "total_trades": len(last_completed_trades),
    }


@app.get("/api/saved-backtests")
async def get_saved_backtests():
    """List all saved backtest files."""
    # In bundle mode, use EXE_DIR (where executable is), not BASE_DIR (temp bundle dir)
    if _EXE_DIR:
        saved_dir = _EXE_DIR / "saved_backtests"
        print(f"[GET SAVED BACKTESTS] Bundle mode: Using EXE_DIR: {saved_dir}")
    else:
        saved_dir = BASE_DIR / "saved_backtests"
        print(f"[GET SAVED BACKTESTS] Source mode: Using BASE_DIR: {saved_dir}")
    
    print(f"[GET SAVED BACKTESTS] Directory: {saved_dir}")
    print(f"[GET SAVED BACKTESTS] Directory exists: {saved_dir.exists()}")
    
    try:
        saved_dir.mkdir(parents=True, exist_ok=True)
        print(f"[GET SAVED BACKTESTS] Directory created/verified")
    except Exception as e:
        print(f"[GET SAVED BACKTESTS] ERROR creating directory: {e}")
        return {"backtests": []}
    
    backtests = []
    json_files = list(saved_dir.glob("*.json"))
    print(f"[GET SAVED BACKTESTS] Found {len(json_files)} JSON files")
    
    for file in json_files:
        try:
            with open(file, 'r') as f:
                data = json.load(f)
            saved_data = data.get("data")
            has_backtest_data = False
            if isinstance(saved_data, dict):
                st = saved_data.get("stats")
                tr = saved_data.get("trades")
                eq = saved_data.get("equity_curve")
                has_backtest_data = (
                    (isinstance(st, dict) and len(st) > 0)
                    or (isinstance(tr, list) and len(tr) > 0)
                    or (isinstance(eq, list) and len(eq) > 0)
                )
            backtests.append({
                "id": file.stem,
                "name": data.get("name", file.stem),
                "date": data.get("date", ""),
                "filename": file.name,
                "params": data.get("params"),
                "has_backtest_data": has_backtest_data,
            })
        except Exception as e:
            print(f"[GET SAVED BACKTESTS] Error reading {file}: {e}")
    
    # Sort by date (newest first)
    backtests.sort(key=lambda x: x.get("date", ""), reverse=True)
    print(f"[GET SAVED BACKTESTS] Returning {len(backtests)} saved backtests")
    return {"backtests": backtests}


@app.get("/api/saved-backtest/{backtest_id}")
async def get_saved_backtest(backtest_id: str, fields: Optional[str] = Query(None)):
    """Load a saved backtest by ID. Use ?fields=params to return only params (no backtest data)."""
    # In bundle mode, use EXE_DIR (where executable is), not BASE_DIR (temp bundle dir)
    if _EXE_DIR:
        saved_dir = _EXE_DIR / "saved_backtests"
        print(f"[GET SAVED BACKTEST] Bundle mode: Using EXE_DIR: {saved_dir}")
    else:
        saved_dir = BASE_DIR / "saved_backtests"
        print(f"[GET SAVED BACKTEST] Source mode: Using BASE_DIR: {saved_dir}")
    
    file_path = saved_dir / f"{backtest_id}.json"
    print(f"[GET SAVED BACKTEST] Loading: {file_path}")
    print(f"[GET SAVED BACKTEST] File exists: {file_path.exists()}")
    
    if not file_path.exists():
        print(f"[GET SAVED BACKTEST] ✗ File not found: {file_path}")
        return JSONResponse(status_code=404, content={"error": "Backtest not found"})
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        print(f"[GET SAVED BACKTEST] ✓ File loaded successfully")
        print(f"[GET SAVED BACKTEST] Has params: {bool(data.get('params'))}")
        print(f"[GET SAVED BACKTEST] Has data: {bool(data.get('data'))}")
        if fields == "params":
            return {
                "id": backtest_id,
                "name": data.get("name", backtest_id),
                "date": data.get("date", ""),
                "params": data.get("params"),
            }
        return data
    except Exception as e:
        print(f"[GET SAVED BACKTEST] ✗ Error loading file: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/saved-backtest/{backtest_id}/ensure-backtest")
async def ensure_saved_backtest_has_data(backtest_id: str, request: Request):
    """
    Ensure a saved backtest has backtest data. If not, run the backtest and save it.
    Returns the backtest data (either existing or newly generated).
    """
    # In bundle mode, use EXE_DIR (where executable is), not BASE_DIR (temp bundle dir)
    if _EXE_DIR:
        saved_dir = _EXE_DIR / "saved_backtests"
        print(f"[ENSURE BACKTEST] Bundle mode: Using EXE_DIR: {saved_dir}")
    else:
        saved_dir = BASE_DIR / "saved_backtests"
        print(f"[ENSURE BACKTEST] Source mode: Using BASE_DIR: {saved_dir}")
    
    file_path = saved_dir / f"{backtest_id}.json"
    print(f"[ENSURE BACKTEST] File path: {file_path}")
    print(f"[ENSURE BACKTEST] File exists: {file_path.exists()}")
    
    if not file_path.exists():
        print(f"[ENSURE BACKTEST] ✗ File not found: {file_path}")
        return JSONResponse(status_code=404, content={"error": "Backtest not found"})
    
    try:
        # Load the saved settings
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Skip re-run if file already has backtest result (any dict under "data")
        saved_data = data.get("data")
        if isinstance(saved_data, dict):
            print(f"[ENSURE BACKTEST] ✓ File already has backtest data, skipping run")
            return {"has_data": True, "data": data["data"], "params": data.get("params")}
        
        # No data, need to run backtest
        if not data.get("params"):
            return JSONResponse(status_code=400, content={"error": "No parameters found in saved settings"})
        
        params_dict = data.get("params")
        data_file = data.get("data_file")  # Optional data file override
        
        # Run backtest in background thread
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, _run_backtest_sync, params_dict, data_file)
        
        # Save the results back to the file
        print(f"[ENSURE BACKTEST] Saving backtest results to: {file_path}")
        data["data"] = result
        data["backtest_date"] = datetime.now().isoformat()
        
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"[ENSURE BACKTEST] ✓ Results saved successfully")
            print(f"[ENSURE BACKTEST] File exists after save: {file_path.exists()}")
            if file_path.exists():
                file_size = file_path.stat().st_size
                print(f"[ENSURE BACKTEST] File size: {file_size} bytes")
        except Exception as e:
            print(f"[ENSURE BACKTEST] ✗ Error saving results: {e}")
            import traceback
            traceback.print_exc()
            # Still return the data even if save failed
            return {"has_data": False, "data": result, "params": params_dict, "newly_generated": True, "save_error": str(e)}
        
        return {"has_data": False, "data": result, "params": params_dict, "newly_generated": True}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/save-backtest")
async def save_backtest(request: Request):
    """Save strategy settings/parameters to a file. Always includes backtest data: use provided data or run backtest in background."""
    print("[SAVE SETTINGS] Save request received")
    
    try:
        body = await request.json()
        
        name = body.get("name", f"Settings {datetime.now().strftime('%Y%m%d_%H%M%S')}")
        params = body.get("params", {})
        backtest_data = body.get("data")  # Optional: include backtest results if available
        data_file = body.get("data_file")  # Optional: data file name for running backtest (e.g. from optimizer)
        params_only = body.get("params_only", False)  # When True (e.g. save from optimizer during run), skip backtest for instant save
        
        print(f"[SAVE SETTINGS] Name: {name}")
        print(f"[SAVE SETTINGS] Params keys: {list(params.keys()) if params else 'None'}")
        print(f"[SAVE SETTINGS] Has backtest data: {backtest_data is not None}")
        print(f"[SAVE SETTINGS] Params only (no backtest): {params_only}")
        
        # If no backtest data and not params_only, run backtest so every saved file has data
        if not backtest_data and not params_only:
            if bars is None:
                return JSONResponse(status_code=400, content={
                    "error": "No data loaded. Load data on the Backtest page first, or provide backtest results in the save request."
                })
            valid_keys = set(asdict(StrategyParams()).keys())
            params_for_bt = {k: v for k, v in params.items() if k in valid_keys}
            print(f"[SAVE SETTINGS] Running backtest to generate data for save...")
            try:
                loop = asyncio.get_event_loop()
                backtest_data = await loop.run_in_executor(
                    executor,
                    _run_backtest_sync,
                    params_for_bt,
                    data_file,
                )
                print(f"[SAVE SETTINGS] Backtest completed, including data in save")
            except Exception as e:
                print(f"[SAVE SETTINGS] Backtest failed: {e}")
                import traceback
                traceback.print_exc()
                return JSONResponse(status_code=500, content={
                    "error": f"Could not run backtest for save: {str(e)}. Save params only and try again later, or run a backtest first and save from the Backtest page."
                })
        
        # Create filename from name (sanitize)
        safe_name = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in name)
        safe_name = safe_name.replace(' ', '_')[:50]  # Limit length
        
        # Determine saved_backtests directory
        # In bundle mode, use EXE_DIR (where executable is), not BASE_DIR (temp bundle dir)
        if _EXE_DIR:
            saved_dir = _EXE_DIR / "saved_backtests"
            print(f"[SAVE SETTINGS] Bundle mode: Using EXE_DIR for saved_backtests")
        else:
            saved_dir = BASE_DIR / "saved_backtests"
            print(f"[SAVE SETTINGS] Source mode: Using BASE_DIR for saved_backtests")
        
        print(f"[SAVE SETTINGS] Target directory: {saved_dir}")
        print(f"[SAVE SETTINGS] Directory exists: {saved_dir.exists()}")
        print(f"[SAVE SETTINGS] Directory is writable: {os.access(saved_dir.parent if not saved_dir.exists() else saved_dir, os.W_OK)}")
        
        # Create directory if it doesn't exist
        try:
            saved_dir.mkdir(parents=True, exist_ok=True)
            print(f"[SAVE SETTINGS] Directory created/verified: {saved_dir.exists()}")
        except Exception as e:
            print(f"[SAVE SETTINGS] ERROR creating directory: {e}")
            return JSONResponse(status_code=500, content={"error": f"Failed to create saved_backtests directory: {str(e)}"})
        
        # Use timestamp for unique ID
        backtest_id = f"{int(time.time())}_{safe_name}"
        file_path = saved_dir / f"{backtest_id}.json"
        
        print(f"[SAVE SETTINGS] File path: {file_path}")
        print(f"[SAVE SETTINGS] File path absolute: {file_path.absolute()}")
        
        settings_data = {
            "id": backtest_id,
            "name": name,
            "date": datetime.now().isoformat(),
            "params": params,
        }
        if data_file:
            settings_data["data_file"] = data_file
        
        # Include backtest data when we have it (we ran it above unless params_only)
        if backtest_data:
            settings_data["data"] = backtest_data
            settings_data["backtest_date"] = datetime.now().isoformat()
            print(f"[SAVE SETTINGS] Including backtest data in save")
        
        # Write file
        try:
            print(f"[SAVE SETTINGS] Attempting to write file...")
            with open(file_path, 'w') as f:
                json.dump(settings_data, f, indent=2)
            print(f"[SAVE SETTINGS] ✓ File written successfully: {file_path}")
            print(f"[SAVE SETTINGS] File exists after write: {file_path.exists()}")
            if file_path.exists():
                file_size = file_path.stat().st_size
                print(f"[SAVE SETTINGS] File size: {file_size} bytes")
            
            return {"success": True, "id": backtest_id, "filename": file_path.name, "path": str(file_path)}
        except PermissionError as e:
            print(f"[SAVE SETTINGS] ✗ Permission denied writing file: {e}")
            return JSONResponse(status_code=500, content={"error": f"Permission denied: Cannot write to {file_path}. Check file permissions."})
        except OSError as e:
            print(f"[SAVE SETTINGS] ✗ OS error writing file: {e}")
            return JSONResponse(status_code=500, content={"error": f"OS error: {str(e)}"})
        except Exception as e:
            print(f"[SAVE SETTINGS] ✗ Unexpected error writing file: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(status_code=500, content={"error": f"Unexpected error: {str(e)}"})
            
    except json.JSONDecodeError as e:
        print(f"[SAVE SETTINGS] ✗ JSON decode error: {e}")
        return JSONResponse(status_code=400, content={"error": f"Invalid JSON in request: {str(e)}"})
    except Exception as e:
        print(f"[SAVE SETTINGS] ✗ Unexpected error in save_backtest: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.patch("/api/saved-backtest/{backtest_id}")
async def rename_saved_backtest(backtest_id: str, request: Request):
    """Rename a saved backtest preset (updates the name field in the JSON file)."""
    if _EXE_DIR:
        saved_dir = _EXE_DIR / "saved_backtests"
    else:
        saved_dir = BASE_DIR / "saved_backtests"

    file_path = saved_dir / f"{backtest_id}.json"
    if not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "Backtest not found"})

    try:
        body = await request.json()
        new_name = (body.get("name") or "").strip()
        if not new_name:
            return JSONResponse(status_code=400, content={"error": "Name cannot be empty"})

        with open(file_path, 'r') as f:
            data = json.load(f)
        data["name"] = new_name
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
        return {"success": True, "name": new_name}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/saved-backtest/{backtest_id}")
async def delete_saved_backtest(backtest_id: str):
    """Delete a saved backtest file."""
    # In bundle mode, use EXE_DIR (where executable is), not BASE_DIR (temp bundle dir)
    if _EXE_DIR:
        saved_dir = _EXE_DIR / "saved_backtests"
        print(f"[DELETE SAVED BACKTEST] Bundle mode: Using EXE_DIR: {saved_dir}")
    else:
        saved_dir = BASE_DIR / "saved_backtests"
        print(f"[DELETE SAVED BACKTEST] Source mode: Using BASE_DIR: {saved_dir}")
    
    file_path = saved_dir / f"{backtest_id}.json"
    print(f"[DELETE SAVED BACKTEST] Attempting to delete: {file_path}")
    
    if not file_path.exists():
        print(f"[DELETE SAVED BACKTEST] ✗ File not found: {file_path}")
        return JSONResponse(status_code=404, content={"error": "Backtest not found"})
    
    try:
        file_path.unlink()
        print(f"[DELETE SAVED BACKTEST] ✓ File deleted successfully: {file_path}")
        return {"success": True}
    except Exception as e:
        print(f"[DELETE SAVED BACKTEST] ✗ Error deleting file: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── Community Presets (Supabase) ─────────────────────────────────────────────
# Defaults so community tab works for all users (exe, dev, third-party); env can override.
_SUPABASE_DEFAULT_URL = "https://gvxjvbxrblhmheewweqk.supabase.co"
_SUPABASE_DEFAULT_ANON_KEY = "sb_publishable_MGAChMAH7l_2zC-XsYHnuA_2lUXgBhO"


def _get_supabase_client():
    """Return Supabase client; uses env vars or built-in defaults so sharing works for all users."""
    url = (os.environ.get("SUPABASE_URL", "") or _SUPABASE_DEFAULT_URL).strip()
    key = (os.environ.get("SUPABASE_ANON_KEY", "") or _SUPABASE_DEFAULT_ANON_KEY).strip()
    if not url or not key:
        return None
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return None


def _get_supabase_service_client():
    """Return Supabase client with service role (for server-side delete by owner). Requires SUPABASE_SERVICE_ROLE_KEY."""
    url = (os.environ.get("SUPABASE_URL", "") or _SUPABASE_DEFAULT_URL).strip()
    key = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "") or "").strip()
    if not url or not key:
        return None
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return None


def _get_supabase_jwt_secret():
    """JWT secret for verifying Supabase access tokens (Project Settings → API → JWT Secret)."""
    return (os.environ.get("SUPABASE_JWT_SECRET", "") or "").strip()


def _get_supabase_url_and_anon_key():
    """Return (url, anon_key) for Supabase REST calls; (None, None) if not configured."""
    url = (os.environ.get("SUPABASE_URL", "") or _SUPABASE_DEFAULT_URL).strip()
    key = (os.environ.get("SUPABASE_ANON_KEY", "") or _SUPABASE_DEFAULT_ANON_KEY).strip()
    if not url or not key:
        return None, None
    return url, key


def _supabase_delete_with_user_token(table: str, record_id: str, auth_header: Optional[str]):
    """
    Delete a row via Supabase REST using anon key + user's Bearer token.
    RLS (e.g. "Allow owner delete") is enforced by Supabase. No service role or JWT secret needed.
    Returns (success, status_code, error_message).
    """
    import urllib.request
    import urllib.error
    url, anon_key = _get_supabase_url_and_anon_key()
    if not url or not anon_key:
        return False, 503, "Community not configured."
    if not auth_header or not isinstance(auth_header, str):
        return False, 401, "Sign in required to delete."
    auth_header = auth_header.strip()
    if not auth_header.lower().startswith("bearer "):
        return False, 401, "Sign in required to delete."
    try:
        rest_url = f"{url.rstrip('/')}/rest/v1/{table}?id=eq.{record_id}"
        req = urllib.request.Request(
            rest_url,
            method="DELETE",
            headers={
                "apikey": anon_key,
                "Authorization": auth_header,
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            # 204 No Content or 200 OK = success
            if resp.status in (200, 204):
                return True, 200, ""
            return False, resp.status, resp.reason or "Delete failed"
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = (e.read() or b"").decode("utf-8", errors="replace")
        except Exception:
            pass
        msg = body if body else (e.reason or "Delete failed")
        return False, e.code, msg
    except Exception as e:
        print(f"[Community] Error deleting via REST: {e}")
        return False, 500, str(e)


def _supabase_patch_with_user_token(table: str, record_id: str, payload: dict, auth_header: Optional[str]):
    """
    PATCH a row via Supabase REST using anon key + user's Bearer token.
    RLS (e.g. "Allow owner update") is enforced by Supabase.
    Returns (success, status_code, error_message).
    """
    import urllib.request
    import urllib.error
    url, anon_key = _get_supabase_url_and_anon_key()
    if not url or not anon_key:
        return False, 503, "Community not configured."
    if not auth_header or not isinstance(auth_header, str):
        return False, 401, "Sign in required to update."
    auth_header = auth_header.strip()
    if not auth_header.lower().startswith("bearer "):
        return False, 401, "Sign in required to update."
    try:
        rest_url = f"{url.rstrip('/')}/rest/v1/{table}?id=eq.{record_id}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            rest_url,
            data=body,
            method="PATCH",
            headers={
                "apikey": anon_key,
                "Authorization": auth_header,
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status in (200, 204):
                return True, 200, ""
            return False, resp.status, resp.reason or "Update failed"
    except urllib.error.HTTPError as e:
        body_str = ""
        try:
            body_str = (e.read() or b"").decode("utf-8", errors="replace")
        except Exception:
            pass
        msg = body_str if body_str else (e.reason or "Update failed")
        return False, e.code, msg
    except Exception as e:
        print(f"[Community] Error patching via REST: {e}")
        return False, 500, str(e)


# Cache for JWKS (new Supabase signing keys): url -> (keys_list, timestamp)
_jwks_cache: dict = {}
_JWKS_CACHE_TTL_SEC = 600  # 10 min


def _decode_jwt_unverified(token: str):
    """Decode JWT header and payload without verification. Returns (header, payload) or (None, None)."""
    import base64
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None, None
        def _b64_decode(s):
            pad = (4 - len(s) % 4) % 4
            return base64.urlsafe_b64decode(s + "=" * pad)
        header = json.loads(_b64_decode(parts[0]).decode("utf-8"))
        payload = json.loads(_b64_decode(parts[1]).decode("utf-8"))
        return header, payload
    except Exception:
        return None, None


def _verify_supabase_token_jwks(token: str, iss: str) -> Optional[str]:
    """Verify token using Supabase JWKS (new signing keys). Returns sub or None."""
    import urllib.request
    global _jwks_cache
    jwks_url = iss.rstrip("/") + "/.well-known/jwks.json"
    now = time.time()
    if jwks_url in _jwks_cache:
        keys_data, cached_at = _jwks_cache[jwks_url]
        if now - cached_at < _JWKS_CACHE_TTL_SEC:
            keys_list = keys_data
        else:
            keys_list = None
    else:
        keys_list = None
    if keys_list is None:
        try:
            req = urllib.request.Request(jwks_url, headers={"User-Agent": "BananaAlgo/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            keys_list = data.get("keys") or []
            _jwks_cache[jwks_url] = (keys_list, now)
        except Exception as e:
            print(f"[Community] JWKS fetch failed: {e}")
            return None
    header, _ = _decode_jwt_unverified(token)
    if not header:
        return None
    kid = header.get("kid")
    alg = header.get("alg", "RS256")
    jwk_key = None
    for k in keys_list:
        if k.get("kid") == kid:
            jwk_key = k
            break
    if not jwk_key:
        print("[Community] JWKS: no key found for kid=", kid)
        return None
    try:
        import jwt as pyjwt
        if jwk_key.get("kty") == "RSA" or alg == "RS256":
            from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers
            from cryptography.hazmat.backends import default_backend
            from cryptography.hazmat.primitives import serialization
            import base64
            n_b64 = jwk_key.get("n", "")
            e_b64 = jwk_key.get("e", "AQAB")
            pad = lambda s: s + "=" * ((4 - len(s) % 4) % 4)
            n = int.from_bytes(base64.urlsafe_b64decode(pad(n_b64)), "big")
            e = int.from_bytes(base64.urlsafe_b64decode(pad(e_b64)), "big")
            pub = RSAPublicNumbers(e, n).public_key(default_backend())
            key_pem = pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
            payload = pyjwt.decode(token, key_pem, algorithms=["RS256"], options={"verify_aud": False})
        elif jwk_key.get("kty") == "EC" or alg == "ES256":
            from cryptography.hazmat.primitives.asymmetric import ec
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.backends import default_backend
            import base64
            x_b64 = jwk_key.get("x", "")
            y_b64 = jwk_key.get("y", "")
            crv = jwk_key.get("crv", "P-256")
            pad = lambda s: s + "=" * ((4 - len(s) % 4) % 4)
            x = int.from_bytes(base64.urlsafe_b64decode(pad(x_b64)), "big")
            y = int.from_bytes(base64.urlsafe_b64decode(pad(y_b64)), "big")
            if crv == "P-256":
                curve = ec.SECP256R1()
            else:
                return None
            pub = ec.EllipticCurvePublicNumbers(x, y, curve).public_key(default_backend())
            key_pem = pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
            payload = pyjwt.decode(token, key_pem, algorithms=["ES256"], options={"verify_aud": False})
        else:
            return None
        return (payload.get("sub") or "").strip() or None
    except Exception as e:
        print(f"[Community] JWKS verify failed: {e}")
        return None


def _verify_supabase_token(authorization: Optional[str]) -> Optional[str]:
    """Extract and verify Bearer token; return user id (sub) or None.
    Tries legacy JWT secret (HS256) first, then Supabase JWKS (RS256/ES256) for migrated projects."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    secret = _get_supabase_jwt_secret()
    if secret:
        try:
            import jwt as pyjwt
            payload = pyjwt.decode(token, secret, algorithms=["HS256"], options={"verify_aud": False})
            return (payload.get("sub") or "").strip() or None
        except (pyjwt.InvalidSignatureError, pyjwt.InvalidAlgorithmError):
            pass  # Try JWKS (new signing keys) below
        except pyjwt.ExpiredSignatureError:
            print("[Community] JWT verification: ExpiredSignatureError (token expired, sign in again)")
            return None
        except pyjwt.DecodeError as e:
            print(f"[Community] JWT verification: DecodeError — {e}")
            return None
        except Exception as e:
            print(f"[Community] JWT verification failed: {type(e).__name__} — {e}")
            return None
    # Fallback: verify with JWKS (Supabase new signing keys)
    header, payload = _decode_jwt_unverified(token)
    if not payload:
        return None
    iss = (payload.get("iss") or "").strip()
    if not iss or "/auth/v1" not in iss:
        return None
    return _verify_supabase_token_jwks(token, iss)


@app.get("/api/auth/config")
async def get_auth_config():
    """Return Supabase URL and anon key for frontend auth (Discord login)."""
    url = (os.environ.get("SUPABASE_URL", "") or _SUPABASE_DEFAULT_URL).strip()
    anon_key = (os.environ.get("SUPABASE_ANON_KEY", "") or _SUPABASE_DEFAULT_ANON_KEY).strip()
    return {"url": url, "anon_key": anon_key}


@app.get("/api/community/status")
async def get_community_status():
    """Return whether community (Supabase) is configured. Delete is available when configured (RLS path with user JWT)."""
    client = _get_supabase_client()
    return {"configured": client is not None, "auth_configured": client is not None}


@app.get("/api/community/tags")
async def get_community_tags():
    """Return distinct tags from all community presets (for filter dropdown / autocomplete)."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY."}
        )
    try:
        r = client.table("community_presets").select("tags").execute()
        seen = set()
        for row in (r.data or []):
            for t in (row.get("tags") or []):
                if t and isinstance(t, str):
                    seen.add(t.strip().lower())
        return {"tags": sorted(seen)}
    except Exception as e:
        err_msg = str(e)
        if "42703" in err_msg or ("tags" in err_msg.lower() and "does not exist" in err_msg.lower()):
            return {"tags": []}
        print(f"[Community] Error fetching tags: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/community/presets")
async def get_community_presets(request: Request):
    """List shared presets from Supabase (newest first). Optional query: tags=tag1,tag2 to filter by tags.
    If Authorization Bearer is sent, each preset gets is_owner set so the UI can show Rename/Delete for the current user (works even when client session or owner_id is missing)."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY."}
        )
    auth_header = request.headers.get("Authorization")
    current_user_id = _verify_supabase_token(auth_header) if auth_header else None

    def _preset_row(row, user_id=None):
        oid = row.get("owner_id")
        out = {
            "id": row.get("id"),
            "name": row.get("name", ""),
            "description": row.get("description") or "",
            "author_name": row.get("author_name") or "Anonymous",
            "created_at": row.get("created_at", ""),
            "tags": row.get("tags") or [],
            "owner_id": oid,
        }
        if user_id and oid is not None:
            out["is_owner"] = str(oid) == str(user_id)
        return out

    try:
        tags_param = (request.query_params.get("tags") or "").strip()
        tag_list = [t.strip().lower() for t in tags_param.split(",") if t.strip()] if tags_param else []

        q = client.table("community_presets").select("id,name,description,author_name,created_at,tags,owner_id").order("created_at", desc=True).limit(100)
        if tag_list:
            q = q.overlaps("tags", tag_list)
        r = q.execute()
        return {"presets": [_preset_row(row, current_user_id) for row in (r.data or [])], "owner_id_supported": True}
    except Exception as e:
        err_msg = str(e)
        err_code = getattr(e, "code", None) or (e.args[0] if e.args and isinstance(e.args[0], dict) else {}).get("code")
        if err_code == "42703" or ("tags" in err_msg.lower() and "does not exist" in err_msg.lower()) or ("owner_id" in err_msg.lower() and "does not exist" in err_msg.lower()):
            try:
                q = client.table("community_presets").select("id,name,description,author_name,created_at,tags").order("created_at", desc=True).limit(100)
                if tag_list:
                    q = q.overlaps("tags", tag_list)
                r = q.execute()
                return {"presets": [_preset_row(row, None) for row in (r.data or [])], "owner_id_supported": False}
            except Exception as e2:
                print(f"[Community] Error fetching presets (fallback): {e2}")
                return JSONResponse(status_code=500, content={"error": str(e2)})
        print(f"[Community] Error fetching presets: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/community/presets/{preset_id}")
async def get_community_preset(preset_id: str):
    """Get full preset (including params) from Supabase."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured."}
        )
    try:
        r = client.table("community_presets").select("*").eq("id", preset_id).limit(1).execute()
        rows = r.data or []
        if not rows:
            return JSONResponse(status_code=404, content={"error": "Preset not found"})
        row = rows[0]
        return {
            "id": row.get("id"),
            "name": row.get("name", ""),
            "description": row.get("description") or "",
            "author_name": row.get("author_name") or "Anonymous",
            "created_at": row.get("created_at", ""),
            "params": row.get("params") or {},
            "tags": row.get("tags") or [],
            "owner_id": row.get("owner_id"),
        }
    except Exception as e:
        err_msg = str(e)
        if "42703" in err_msg or ("tags" in err_msg.lower() and "does not exist" in err_msg.lower()) or ("owner_id" in err_msg.lower() and "does not exist" in err_msg.lower()):
            try:
                r = client.table("community_presets").select("id,name,description,author_name,created_at,params").eq("id", preset_id).limit(1).execute()
                rows = r.data or []
                if not rows:
                    return JSONResponse(status_code=404, content={"error": "Preset not found"})
                row = rows[0]
                return {
                    "id": row.get("id"),
                    "name": row.get("name", ""),
                    "description": row.get("description") or "",
                    "author_name": row.get("author_name") or "Anonymous",
                    "created_at": row.get("created_at", ""),
                    "params": row.get("params") or {},
                    "tags": [],
                    "owner_id": row.get("owner_id"),
                }
            except Exception as e2:
                print(f"[Community] Error fetching preset (fallback): {e2}")
                return JSONResponse(status_code=500, content={"error": str(e2)})
        print(f"[Community] Error fetching preset: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/community/presets")
async def post_community_preset(request: Request):
    """Share a preset to the community (Supabase). Optional Authorization Bearer token links preset to user (owner_id) for later delete."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY."}
        )
    try:
        auth_header = request.headers.get("Authorization")
        owner_id = _verify_supabase_token(auth_header)
        jwt_secret_set = bool(_get_supabase_jwt_secret())
        print(f"[Community] Share preset: has_auth_header={bool(auth_header)}, jwt_secret_configured={jwt_secret_set}, owner_id_set={bool(owner_id)}")

        body = await request.json()
        name = (body.get("name") or "").strip() or "Unnamed preset"
        description = (body.get("description") or "").strip()
        author_name = (body.get("author_name") or "").strip() or "Anonymous"
        params = body.get("params", {})
        if not params:
            return JSONResponse(status_code=400, content={"error": "No params provided"})
        raw_tags = body.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        tags = list({(t.strip().lower())[:50] for t in raw_tags if t and isinstance(t, str) and t.strip()})
        row = {
            "name": name[:200],
            "description": description[:1000] if description else None,
            "author_name": author_name[:100] if author_name else "Anonymous",
            "params": params,
            "tags": tags,
        }
        if owner_id:
            row["owner_id"] = owner_id
        used_fallback = False
        try:
            r = client.table("community_presets").insert(row).execute()
        except Exception as insert_err:
            err_msg = str(insert_err)
            if "42703" in err_msg or ("tags" in err_msg.lower() and "does not exist" in err_msg.lower()) or ("owner_id" in err_msg.lower() and "does not exist" in err_msg.lower()):
                used_fallback = True
                row_fallback = {k: v for k, v in row.items() if k not in ("tags", "owner_id")}
                r = client.table("community_presets").insert(row_fallback).execute()
            else:
                raise insert_err
        rows = r.data or []
        if not rows:
            return JSONResponse(status_code=500, content={"error": "Failed to insert preset"})
        out_owner_id = None if used_fallback else (rows[0].get("owner_id") or owner_id)
        return {"success": True, "id": rows[0].get("id"), "owner_id": out_owner_id}
    except Exception as e:
        print(f"[Community] Error posting preset: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/community/presets/{preset_id}")
async def delete_community_preset(preset_id: str, request: Request):
    """Delete a community preset. Requires Authorization Bearer token; only the owner can delete (enforced by RLS when using anon+JWT)."""
    auth_header = request.headers.get("Authorization")
    service = _get_supabase_service_client()
    if service:
        # Service role path: verify JWT and delete server-side
        user_id = _verify_supabase_token(auth_header)
        if not user_id:
            return JSONResponse(status_code=401, content={"error": "Sign in required to delete."})
        try:
            r = service.table("community_presets").select("owner_id").eq("id", preset_id).limit(1).execute()
            rows = r.data or []
            if not rows:
                return JSONResponse(status_code=404, content={"error": "Preset not found"})
            if rows[0].get("owner_id") is None:
                return JSONResponse(status_code=403, content={"error": "This preset was shared anonymously and cannot be deleted."})
            if str(rows[0].get("owner_id")) != str(user_id):
                return JSONResponse(status_code=403, content={"error": "You can only delete your own shared presets."})
            service.table("community_presets").delete().eq("id", preset_id).execute()
            return {"success": True}
        except Exception as e:
            print(f"[Community] Error deleting preset: {e}")
            return JSONResponse(status_code=500, content={"error": str(e)})
    # No service role (e.g. EXE): proxy delete with user's token; Supabase RLS enforces owner-only
    ok, status, err = _supabase_delete_with_user_token("community_presets", preset_id, auth_header)
    if ok:
        return {"success": True}
    return JSONResponse(status_code=status, content={"error": err or "Delete failed"})


@app.patch("/api/community/presets/{preset_id}")
async def patch_community_preset(preset_id: str, request: Request):
    """Update a community preset (e.g. rename). Owner only; enforced by RLS when using anon+JWT."""
    auth_header = request.headers.get("Authorization")
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body."})
    name = (body.get("name") or "").strip() if isinstance(body, dict) else ""
    if not name:
        return JSONResponse(status_code=400, content={"error": "name is required and cannot be empty."})
    if len(name) > 255:
        return JSONResponse(status_code=400, content={"error": "name too long."})
    payload = {"name": name[:255]}
    service = _get_supabase_service_client()
    if service:
        user_id = _verify_supabase_token(auth_header)
        if not user_id:
            return JSONResponse(status_code=401, content={"error": "Sign in required to update."})
        try:
            r = service.table("community_presets").select("owner_id").eq("id", preset_id).limit(1).execute()
            rows = r.data or []
            if not rows:
                return JSONResponse(status_code=404, content={"error": "Preset not found"})
            if str(rows[0].get("owner_id")) != str(user_id):
                return JSONResponse(status_code=403, content={"error": "You can only update your own shared presets."})
            service.table("community_presets").update(payload).eq("id", preset_id).execute()
            return {"success": True}
        except Exception as e:
            print(f"[Community] Error patching preset: {e}")
            return JSONResponse(status_code=500, content={"error": str(e)})
    ok, status, err = _supabase_patch_with_user_token("community_presets", preset_id, payload, auth_header)
    if ok:
        return {"success": True}
    return JSONResponse(status_code=status, content={"error": err or "Update failed"})


# ── Community Optimization Templates (Supabase) ─────────────────────────────────

@app.get("/api/community/optimizer-template-tags")
async def get_community_optimizer_template_tags():
    """Return distinct tags from all community optimizer templates."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(status_code=503, content={"error": "Community not configured."})
    try:
        r = client.table("community_optimizer_templates").select("tags").execute()
        seen = set()
        for row in (r.data or []):
            for t in (row.get("tags") or []):
                if t and isinstance(t, str):
                    seen.add(t.strip().lower())
        return {"tags": sorted(seen)}
    except Exception as e:
        print(f"[Community] Error fetching optimizer template tags: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/community/optimizer-templates")
async def get_community_optimizer_templates(request: Request):
    """List shared optimizer templates. Optional query: tags=tag1,tag2."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(status_code=503, content={"error": "Community not configured."})
    try:
        tags_param = (request.query_params.get("tags") or "").strip()
        tag_list = [t.strip().lower() for t in tags_param.split(",") if t.strip()] if tags_param else []
        q = client.table("community_optimizer_templates").select(
            "id,name,description,author_name,created_at,tags,owner_id"
        ).order("created_at", desc=True).limit(100)
        if tag_list:
            q = q.overlaps("tags", tag_list)
        r = q.execute()
        items = []
        for row in (r.data or []):
            items.append({
                "id": row.get("id"),
                "name": row.get("name", ""),
                "description": row.get("description") or "",
                "author_name": row.get("author_name") or "Anonymous",
                "created_at": row.get("created_at", ""),
                "tags": row.get("tags") or [],
                "owner_id": row.get("owner_id"),
            })
        return {"templates": items}
    except Exception as e:
        err_msg = str(e)
        if "42703" in err_msg or ("owner_id" in err_msg.lower() and "does not exist" in err_msg.lower()):
            try:
                q = client.table("community_optimizer_templates").select("id,name,description,author_name,created_at,tags").order("created_at", desc=True).limit(100)
                if tag_list:
                    q = q.overlaps("tags", tag_list)
                r = q.execute()
                items = []
                for row in (r.data or []):
                    items.append({
                        "id": row.get("id"),
                        "name": row.get("name", ""),
                        "description": row.get("description") or "",
                        "author_name": row.get("author_name") or "Anonymous",
                        "created_at": row.get("created_at", ""),
                        "tags": row.get("tags") or [],
                        "owner_id": None,
                    })
                return {"templates": items}
            except Exception as e2:
                print(f"[Community] Error fetching optimizer templates (fallback): {e2}")
                return JSONResponse(status_code=500, content={"error": str(e2)})
        print(f"[Community] Error fetching optimizer templates: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/community/optimizer-templates/{template_id}")
async def get_community_optimizer_template(template_id: str):
    """Get full optimizer template (including config) from Supabase."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(status_code=503, content={"error": "Community not configured."})
    try:
        r = client.table("community_optimizer_templates").select("*").eq("id", template_id).limit(1).execute()
        rows = r.data or []
        if not rows:
            return JSONResponse(status_code=404, content={"error": "Template not found"})
        row = rows[0]
        return {
            "id": row.get("id"),
            "name": row.get("name", ""),
            "description": row.get("description") or "",
            "author_name": row.get("author_name") or "Anonymous",
            "created_at": row.get("created_at", ""),
            "config": row.get("config") or {},
            "tags": row.get("tags") or [],
            "owner_id": row.get("owner_id"),
        }
    except Exception as e:
        print(f"[Community] Error fetching optimizer template: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/community/optimizer-templates")
async def post_community_optimizer_template(request: Request):
    """Share an optimizer template to the community. Optional Authorization Bearer token sets owner_id for later delete."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(status_code=503, content={"error": "Community not configured."})
    try:
        auth_header = request.headers.get("Authorization")
        owner_id = _verify_supabase_token(auth_header)

        body = await request.json()
        name = (body.get("name") or "").strip() or "Unnamed template"
        description = (body.get("description") or "").strip()
        author_name = (body.get("author_name") or "").strip() or "Anonymous"
        config = body.get("config", {})
        if not config:
            return JSONResponse(status_code=400, content={"error": "No config provided"})
        raw_tags = body.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        tags = list({(t.strip().lower())[:50] for t in raw_tags if t and isinstance(t, str) and t.strip()})
        row = {
            "name": name[:200],
            "description": description[:1000] if description else None,
            "author_name": author_name[:100] if author_name else "Anonymous",
            "config": config,
            "tags": tags,
        }
        if owner_id:
            row["owner_id"] = owner_id
        try:
            r = client.table("community_optimizer_templates").insert(row).execute()
        except Exception as insert_err:
            err_msg = str(insert_err)
            if "PGRST205" in err_msg or "community_optimizer_templates" in err_msg and "schema cache" in err_msg.lower():
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "The community_optimizer_templates table is not set up. In Supabase Dashboard → SQL Editor, run the migration: supabase/migrations/002_community_optimizer_templates.sql (see docs/COMMUNITY_SETUP.md)."
                    },
                )
            if (
                "42703" in err_msg
                or ("owner_id" in err_msg.lower() and "does not exist" in err_msg.lower())
                or ("PGRST204" in err_msg and "owner_id" in err_msg.lower())
            ):
                row_fallback = {k: v for k, v in row.items() if k != "owner_id"}
                r = client.table("community_optimizer_templates").insert(row_fallback).execute()
            else:
                raise insert_err
        rows = r.data or []
        if not rows:
            return JSONResponse(status_code=500, content={"error": "Failed to insert template"})
        return {"success": True, "id": rows[0].get("id")}
    except Exception as e:
        err_str = str(e)
        if "PGRST205" in err_str or "community_optimizer_templates" in err_str and "schema cache" in err_str.lower():
            return JSONResponse(
                status_code=503,
                content={
                    "error": "The community_optimizer_templates table is not set up. In Supabase Dashboard → SQL Editor, run the migration: supabase/migrations/002_community_optimizer_templates.sql (see docs/COMMUNITY_SETUP.md)."
                },
            )
        if "PGRST204" in err_str and "owner_id" in err_str.lower():
            return JSONResponse(
                status_code=503,
                content={
                    "error": "The owner_id column is missing. In Supabase SQL Editor run: supabase/migrations/003_owner_id_auth.sql (enables deleting your shared templates)."
                },
            )
        print(f"[Community] Error posting optimizer template: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/community/optimizer-templates/{template_id}")
async def delete_community_optimizer_template(template_id: str, request: Request):
    """Delete a community optimizer template. Requires Authorization Bearer token; only the owner can delete (enforced by RLS when using anon+JWT)."""
    auth_header = request.headers.get("Authorization")
    service = _get_supabase_service_client()
    if service:
        # Service role path: verify JWT and delete server-side
        user_id = _verify_supabase_token(auth_header)
        if not user_id:
            return JSONResponse(status_code=401, content={"error": "Sign in required to delete."})
        try:
            r = service.table("community_optimizer_templates").select("owner_id").eq("id", template_id).limit(1).execute()
            rows = r.data or []
            if not rows:
                return JSONResponse(status_code=404, content={"error": "Template not found"})
            if rows[0].get("owner_id") is None:
                return JSONResponse(status_code=403, content={"error": "This template was shared anonymously and cannot be deleted."})
            if str(rows[0].get("owner_id")) != str(user_id):
                return JSONResponse(status_code=403, content={"error": "You can only delete your own shared templates."})
            service.table("community_optimizer_templates").delete().eq("id", template_id).execute()
            return {"success": True}
        except Exception as e:
            print(f"[Community] Error deleting optimizer template: {e}")
            return JSONResponse(status_code=500, content={"error": str(e)})
    # No service role (e.g. EXE): proxy delete with user's token; Supabase RLS enforces owner-only
    ok, status, err = _supabase_delete_with_user_token("community_optimizer_templates", template_id, auth_header)
    if ok:
        return {"success": True}
    return JSONResponse(status_code=status, content={"error": err or "Delete failed"})


# ── Optimizer Templates ──────────────────────────────────────────────────────

@app.get("/api/optimizer-templates")
async def get_optimizer_templates():
    """List all saved optimizer templates."""
    tpl_dir = _optimizer_templates_dir()
    tpl_dir.mkdir(exist_ok=True)

    templates = []
    for file in tpl_dir.glob("*.json"):
        try:
            with open(file, "r") as f:
                data = json.load(f)
                templates.append({
                    "id": file.stem,
                    "name": data.get("name", file.stem),
                    "date": data.get("date", ""),
                })
        except Exception as e:
            print(f"Error reading template {file}: {e}")

    # Newest first
    templates.sort(key=lambda t: t.get("date", ""), reverse=True)
    return {"templates": templates}


@app.get("/api/optimizer-template/{template_id}")
async def get_optimizer_template(template_id: str):
    """Load a single saved optimizer template by ID."""
    tpl_dir = _optimizer_templates_dir()
    file_path = tpl_dir / f"{template_id}.json"

    if not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "Template not found"})

    try:
        with open(file_path, "r") as f:
            data = json.load(f)
        return data
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/save-optimizer-template")
async def save_optimizer_template(request: Request):
    """Save the current optimizer configuration as a reusable template."""
    body = await request.json()

    name = body.get("name", f"Optimizer {datetime.now().strftime('%Y%m%d_%H%M%S')}")
    config = body.get("config", {})

    safe_name = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in name)
    safe_name = safe_name.replace(" ", "_")[:50]

    tpl_dir = _optimizer_templates_dir()
    tpl_dir.mkdir(exist_ok=True)

    template_id = f"{int(time.time())}_{safe_name}"
    file_path = tpl_dir / f"{template_id}.json"

    template_data = {
        "id": template_id,
        "name": name,
        "date": datetime.now().isoformat(),
        "config": config,
    }

    try:
        with open(file_path, "w") as f:
            json.dump(template_data, f, indent=2)
        return {"success": True, "id": template_id, "filename": file_path.name}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/api/optimizer-template/{template_id}")
async def delete_optimizer_template(template_id: str):
    """Delete a saved optimizer template."""
    tpl_dir = _optimizer_templates_dir()
    file_path = tpl_dir / f"{template_id}.json"

    if not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "Template not found"})

    try:
        file_path.unlink()
        return {"success": True}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/prop-sim")
async def api_prop_sim(request: Request):
    """Run Monte Carlo simulation for prop firm account.
    
    Accepts separate trade lists for eval and funded phases so users can
    mix and match backtests. Falls back to last_completed_trades if no 
    trades are provided.
    
    Body params:
      eval_trades: JSON trade list for qualification phase
      funded_trades: JSON trade list for funded/master phase (optional, defaults to eval_trades)
      ... plus all PropFirmParams fields
    """
    app_log("info", "PROP_SIM: request received", extra_section="prop_sim")
    global _last_prop_sim_result
    try:
        body = await request.json()
    except Exception as e:
        app_log("error", "PROP_SIM: request.json() failed: %s", e, exc_info=True, extra_section="prop_sim")
        return JSONResponse(status_code=400, content={"error": str(e)})
    
    # Get eval trades (for qualification phase)
    # Also accept "trades" as fallback for backward compatibility
    eval_trades = body.get("eval_trades", None) or body.get("trades", None)
    # Get funded trades (for master account phase) — optional, defaults to eval trades
    funded_trades = body.get("funded_trades", None)
    app_log("info", "PROP_SIM: eval_trades len=%s, funded_trades len=%s", len(eval_trades) if eval_trades else 0, len(funded_trades) if funded_trades else 0, extra_section="prop_sim")
    
    if (eval_trades is None or len(eval_trades) == 0):
        app_log("warning", "PROP_SIM: no eval trades, returning 400", extra_section="prop_sim")
        return JSONResponse(
            status_code=400,
            content={"error": "No eval trade data provided. Run a backtest first or load a saved one."}
        )
    
    # Extract parameters with defaults (normalize locale decimals: 0,25 -> 0.25)
    def _p(key, default, is_int=False):
        v = body.get(key, default)
        return _normalize_locale_number(v, expect_int=is_int) if v is not None else default
    max_sim_days = body.get("max_simulation_days")
    params_dict = {
        "num_simulations": _p("num_simulations", 10000, True),
        "max_qualification_days": _p("max_qualification_days", 30, True),
        "master_account_sim_length_days": _p("master_account_sim_length_days", 365, True),
        "eval_cost": _p("eval_cost", 40.0, False),
        "pass_fee": _p("pass_fee", 150.0, False),
        "starting_balance": _p("starting_balance", 50000.0, False),
        "trailing_drawdown": _p("trailing_drawdown", 2500.0, False),
        "profit_target": _p("profit_target", 3000.0, False),
        "payout_threshold": _p("payout_threshold", 52600.0, False),
        "locked_trailing_stop": _p("locked_trailing_stop", 50100.0, False),
        "min_payout": _p("min_payout", 1000.0, False),
        "max_payout_first_3": _p("max_payout_first_3", 1500.0, False),
        "consistency_rule_pct": _p("consistency_rule_pct", 0.40, False),
        "max_simulation_days": int(_normalize_locale_number(max_sim_days, True)) if max_sim_days is not None and str(max_sim_days).strip() else None,
        "template_id": body.get("template_id"),
        "drawdown_type": body.get("drawdown_type"),
        "max_loss_limit": _p("max_loss_limit", None, False) if body.get("max_loss_limit") is not None else None,
        "daily_loss_limit": _p("daily_loss_limit", None, False) if body.get("daily_loss_limit") is not None else None,
        "initial_trail_balance": _p("initial_trail_balance", None, False) if body.get("initial_trail_balance") is not None else None,
        "lucid_scale_dll_pct": _p("lucid_scale_dll_pct", None, False) if body.get("lucid_scale_dll_pct") is not None else None,
        "min_profit_days": int(_normalize_locale_number(body.get("min_profit_days"), True)) if body.get("min_profit_days") is not None else None,
        "min_profit_per_day": _p("min_profit_per_day", None, False) if body.get("min_profit_per_day") is not None else None,
        "days_to_payout": int(_normalize_locale_number(body.get("days_to_payout"), True)) if body.get("days_to_payout") is not None else None,
        "max_payout_tiers": body.get("max_payout_tiers") if isinstance(body.get("max_payout_tiers"), list) else None,
        "close_after_payout_number": int(_normalize_locale_number(body.get("close_after_payout_number"), True)) if body.get("close_after_payout_number") is not None else None,
        "profit_goal_per_cycle": _p("profit_goal_per_cycle", None, False) if body.get("profit_goal_per_cycle") is not None else None,
        "bonus_profit_goal": _p("bonus_profit_goal", None, False) if body.get("bonus_profit_goal") is not None else None,
        "bonus_payout_from_payout": int(_normalize_locale_number(body.get("bonus_payout_from_payout"), True)) if body.get("bonus_payout_from_payout") is not None else None,
        "bonus_payout_through_payout": int(_normalize_locale_number(body.get("bonus_payout_through_payout"), True)) if body.get("bonus_payout_through_payout") is not None else None,
        "max_standard_payout": _p("max_standard_payout", None, False) if body.get("max_standard_payout") is not None else None,
        "max_payout_with_bonus": _p("max_payout_with_bonus", None, False) if body.get("max_payout_with_bonus") is not None else None,
        "use_profit_goal_instead_of_buffer": bool(body.get("use_profit_goal_instead_of_buffer")) if body.get("use_profit_goal_instead_of_buffer") is not None else None,
        "eval_consistency_rule_pct": _p("eval_consistency_rule_pct", None, False) if body.get("eval_consistency_rule_pct") is not None else None,
        "max_payout_pct_of_profit": _p("max_payout_pct_of_profit", None, False) if body.get("max_payout_pct_of_profit") is not None else None,
        "max_payout_dollar": _p("max_payout_dollar", None, False) if body.get("max_payout_dollar") is not None else None,
        "use_total_profit_for_payout": bool(body.get("use_total_profit_for_payout")) if body.get("use_total_profit_for_payout") is not None else None,
        "trader_payout_pct": _p("trader_payout_pct", None, False) if body.get("trader_payout_pct") is not None else None,
        "payout_multiplier_of_cycle": _p("payout_multiplier_of_cycle", None, False) if body.get("payout_multiplier_of_cycle") is not None else None,
    }

    params = PropFirmParams(**params_dict)
    
    # Run simulation in thread pool (CPU-intensive)
    app_log("debug", "PROP_SIM: submitting _run_prop_sim_from_trades_json to executor", extra_section="prop_sim")
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            executor,
            _run_prop_sim_from_trades_json,
            eval_trades,
            funded_trades,
            params
        )
        if isinstance(result, dict) and "error" in result:
            app_log("warning", "PROP_SIM: returned error: %s", result.get("error"), extra_section="prop_sim")
            return JSONResponse(status_code=400, content=result)
        if isinstance(result, dict):
            _last_prop_sim_result = result
        app_log("info", "PROP_SIM: completed successfully", extra_section="prop_sim")
        return result
    except Exception as e:
        app_log("error", "PROP_SIM: exception: %s", e, exc_info=True, extra_section="prop_sim")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ═══════════════════════════════════════════════════════════
# Backtest runner (runs in thread pool)
# ═══════════════════════════════════════════════════════════

def _run_backtest_sync(params_dict: dict, data_file: str = None) -> dict:
    """Synchronous backtest execution."""
    global last_indicators, last_completed_trades, backtest_progress, bars

    # Only pass StrategyParams fields (saved backtests may include DataFile or other UI keys)
    valid_keys = set(asdict(StrategyParams()).keys())
    params_dict = {k: v for k, v in params_dict.items() if k in valid_keys}
    params_dict = _normalize_params_for_strategy(params_dict)

    # Load data file if specified, otherwise use global bars
    test_bars = bars
    if data_file:
        data_path = DATA_DIR / data_file
        if not data_path.exists():
            raise ValueError(f"Data file not found: {data_file}. Expected in: {DATA_DIR}")
        print(f"Loading data from {data_file}...")
        test_bars = load_data(str(data_path))
        if not test_bars:
            raise ValueError(f"Failed to load data from {data_file}")
        print(f"  Loaded {len(test_bars):,} bars from {data_file}")

    if not test_bars or (hasattr(test_bars, "__len__") and len(test_bars) == 0):
        raise ValueError("No bar data available. Load a data file on the Backtest page first, or ensure the data file contains valid bars.")

    backtest_progress = {
        "phase": "indicators", "percent": 0,
        "bars_done": 0, "total_bars": len(test_bars),
        "trades": 0, "pnl": 0.0,
    }

    t0 = time.time()

    p = StrategyParams(**params_dict)
    ind = compute_indicators(test_bars, p)
    t_ind = time.time() - t0

    backtest_progress["phase"] = "backtest"

    bt = BananaBacktester(test_bars, ind, p)

    # Wire up progress callback
    def on_progress(bars_done, total, trade_count, pnl):
        backtest_progress.update({
            "percent": round(bars_done / total * 100),
            "bars_done": bars_done,
            "total_bars": total,
            "trades": trade_count,
            "pnl": round(pnl, 2),
        })

    bt.progress_callback = on_progress
    trades = bt.run()
    t_total = time.time() - t0

    # Store for trade chart requests
    last_indicators = ind
    last_completed_trades = bt.completed_trades

    backtest_progress.update({"phase": "done", "percent": 100})

    result = _build_results(bt)
    result["timing"] = {
        "indicators_sec": round(t_ind, 1),
        "total_sec": round(t_total, 1),
    }
    # Include trade chart data so saved files and client can show charts without server state
    result["trade_charts"] = _build_trade_charts(bt.completed_trades, test_bars, ind)
    return result


def _build_results(bt: BananaBacktester) -> dict:
    """Build JSON-serializable results from a completed backtest."""
    trades = bt.completed_trades
    if not trades:
        return {
            "stats": {},
            "equity_curve": [],
            "drawdown_curve": [],
            "monthly_pnl": {},
            "yearly_pnl": {},
            "trades": [],
        }

    wins = [t for t in trades if t.total_pnl > 0]
    losses = [t for t in trades if t.total_pnl < 0]
    total_pnl = sum(t.total_pnl for t in trades)
    win_pnl = sum(t.total_pnl for t in wins)
    loss_pnl = sum(t.total_pnl for t in losses)

    # ── Equity curve + drawdown ──
    equity = []
    dd_curve = []
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for i, t in enumerate(trades):
        cum += t.total_pnl
        equity.append([i + 1, round(cum, 2)])
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
        dd_curve.append([i + 1, round(-dd, 2)])  # negative for chart

    # ── Monthly PnL ──
    monthly = {}
    monthly_trades = {}
    for t in trades:
        if t.exit_time:
            key = t.exit_time.strftime("%Y-%m")
            monthly[key] = monthly.get(key, 0) + t.total_pnl
            monthly_trades[key] = monthly_trades.get(key, 0) + 1
    monthly = {k: round(v, 2) for k, v in sorted(monthly.items())}
    monthly_trades = {k: v for k, v in sorted(monthly_trades.items())}

    # ── Yearly PnL ──
    yearly = {}
    for t in trades:
        if t.exit_time:
            key = t.exit_time.strftime("%Y")
            yearly[key] = yearly.get(key, 0) + t.total_pnl
    yearly = {k: round(v, 2) for k, v in sorted(yearly.items())}

    # ── Streaks ──
    current_streak = 0
    max_win_streak = 0
    max_loss_streak = 0
    for t in trades:
        if t.total_pnl > 0:
            current_streak = current_streak + 1 if current_streak > 0 else 1
            max_win_streak = max(max_win_streak, current_streak)
        elif t.total_pnl < 0:
            current_streak = current_streak - 1 if current_streak < 0 else -1
            max_loss_streak = max(max_loss_streak, -current_streak)
        else:
            current_streak = 0

    # ── Trade list (include fills + MAE/MFE for Daily Signature / intraday MC) ──
    trade_list = []
    for i, t in enumerate(trades):
        dur_min = 0
        if t.entry_time and t.exit_time:
            dur_min = round((t.exit_time - t.entry_time).total_seconds() / 60, 1)
        fills_out = []
        if getattr(t, "fills", None):
            for f in t.fills:
                if getattr(f, "time", None):
                    fills_out.append({
                        "time": f.time.strftime("%Y-%m-%d %H:%M") if hasattr(f.time, "strftime") else str(f.time),
                        "pnl": round(getattr(f, "pnl", 0) or 0, 2),
                        "reason": getattr(f, "reason", "") or "",
                    })
        rec = {
            "id": i + 1,
            "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M") if t.entry_time else "",
            "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M") if t.exit_time else "",
            "direction": "Long" if t.is_long else "Short",
            "contracts": t.total_contracts,
            "entry_price": round(t.avg_entry, 2),
            "exit_price": round(t.avg_exit, 2),
            "pnl": round(t.total_pnl, 2),
            "duration_min": dur_min,
            "wins": t.wins,
            "losses": t.losses,
            "reason": getattr(t, "exit_reason", "") or "",
        }
        if fills_out:
            rec["fills"] = fills_out
        if getattr(t, "mae", None) is not None:
            rec["mae"] = round(t.mae, 2)
            if getattr(t, "mae_time", None):
                rec["mae_time"] = t.mae_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.mae_time, "strftime") else str(t.mae_time)
        if getattr(t, "mfe", None) is not None:
            rec["mfe"] = round(t.mfe, 2)
            if getattr(t, "mfe_time", None):
                rec["mfe_time"] = t.mfe_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.mfe_time, "strftime") else str(t.mfe_time)
        trade_list.append(rec)

    # ── Avg duration ──
    durations = []
    for t in trades:
        if t.entry_time and t.exit_time:
            durations.append((t.exit_time - t.entry_time).total_seconds() / 60)
    avg_dur = round(sum(durations) / len(durations), 1) if durations else 0

    # ── PnL distribution by hour of day ──
    hourly_pnl = {}
    hourly_count = {}
    for t in trades:
        if t.entry_time:
            h = t.entry_time.hour
            hourly_pnl[h] = hourly_pnl.get(h, 0) + t.total_pnl
            hourly_count[h] = hourly_count.get(h, 0) + 1

    # ── Total commissions + slippage cost ──
    total_contracts = sum(t.total_contracts for t in trades)
    total_commission = 2.0 * bt.p.CommissionPerContract * total_contracts  # round-trip
    total_slippage_ticks = bt.p.SlippageTicks
    # Slippage cost estimate: each entry + each exit * ticks * tick_size * point_value * contracts
    slippage_per_ct = 2.0 * total_slippage_ticks * bt.p.TickSize * bt.p.PointValue  # round-trip per ct
    total_slippage_cost = slippage_per_ct * total_contracts

    # ── Stats ──
    pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else 999.99
    if math.isinf(pf) or math.isnan(pf):
        pf = 999.99

    # Sharpe (annualized): mean daily PnL / stdev * sqrt(252); use per-trade PnL as proxy when no daily series
    trade_pnls = [t.total_pnl for t in trades]
    if len(trade_pnls) > 1 and _stat.stdev(trade_pnls) > 0:
        sharpe = ( _stat.mean(trade_pnls) / _stat.stdev(trade_pnls) ) * (252 ** 0.5)
        sharpe = round(sharpe, 2)
    else:
        sharpe = 0.0

    stats = {
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "flat": len(trades) - len(wins) - len(losses),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "total_pnl": round(total_pnl, 2),
        "avg_win": round(win_pnl / len(wins), 2) if wins else 0,
        "avg_loss": round(loss_pnl / len(losses), 2) if losses else 0,
        "profit_factor": round(pf, 2),
        "max_drawdown": round(max_dd, 2),
        "best_trade": round(max(t.total_pnl for t in trades), 2),
        "worst_trade": round(min(t.total_pnl for t in trades), 2),
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "avg_duration_min": avg_dur,
        "period_start": trades[0].entry_time.strftime("%Y-%m-%d") if trades[0].entry_time else "",
        "period_end": trades[-1].exit_time.strftime("%Y-%m-%d") if trades[-1].exit_time else "",
        "total_contracts": total_contracts,
        "total_commission": round(total_commission, 2),
        "total_slippage_cost": round(total_slippage_cost, 2),
        "sharpe": sharpe,
    }

    daily_signatures = build_daily_signatures_from_trades_json(trade_list)

    return {
        "stats": stats,
        "equity_curve": equity,
        "drawdown_curve": dd_curve,
        "monthly_pnl": monthly,
        "monthly_trades": monthly_trades,
        "yearly_pnl": yearly,
        "trades": trade_list,
        "daily_signatures": daily_signatures,
        "hourly_pnl": {str(k): round(v, 2) for k, v in sorted(hourly_pnl.items())},
        "hourly_count": {str(k): v for k, v in sorted(hourly_count.items())},
    }


def _build_results_lite(bt: BananaBacktester) -> dict:
    """Lightweight results builder for optimizer evaluations.
    
    Skips equity curves, trade serialization, monthly/yearly PnL, hourly 
    distribution — computes only the stats dict + minimal trade PnL list
    needed for scoring. ~5-10x faster than _build_results for large trade sets.
    """
    trades = bt.completed_trades
    if not trades:
        return {"stats": {}, "trades": []}

    wins = [t for t in trades if t.total_pnl > 0]
    losses = [t for t in trades if t.total_pnl < 0]
    total_pnl = sum(t.total_pnl for t in trades)
    win_pnl = sum(t.total_pnl for t in wins)
    loss_pnl = sum(t.total_pnl for t in losses)

    # Max drawdown (minimal equity scan)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        cum += t.total_pnl
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    # Streaks
    current_streak = 0
    max_win_streak = 0
    max_loss_streak = 0
    for t in trades:
        if t.total_pnl > 0:
            current_streak = current_streak + 1 if current_streak > 0 else 1
            max_win_streak = max(max_win_streak, current_streak)
        elif t.total_pnl < 0:
            current_streak = current_streak - 1 if current_streak < 0 else -1
            max_loss_streak = max(max_loss_streak, -current_streak)
        else:
            current_streak = 0

    # Avg duration
    durations = []
    for t in trades:
        if t.entry_time and t.exit_time:
            durations.append((t.exit_time - t.entry_time).total_seconds() / 60)
    avg_dur = round(sum(durations) / len(durations), 1) if durations else 0

    # Commissions
    total_contracts = sum(t.total_contracts for t in trades)
    total_commission = 2.0 * bt.p.CommissionPerContract * total_contracts

    pf = abs(win_pnl / loss_pnl) if loss_pnl != 0 else 999.99
    if math.isinf(pf) or math.isnan(pf):
        pf = 999.99

    stats = {
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "flat": len(trades) - len(wins) - len(losses),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "total_pnl": round(total_pnl, 2),
        "avg_win": round(win_pnl / len(wins), 2) if wins else 0,
        "avg_loss": round(loss_pnl / len(losses), 2) if losses else 0,
        "profit_factor": round(pf, 2),
        "max_drawdown": round(max_dd, 2),
        "best_trade": round(max(t.total_pnl for t in trades), 2),
        "worst_trade": round(min(t.total_pnl for t in trades), 2),
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "avg_duration_min": avg_dur,
        "period_start": trades[0].entry_time.strftime("%Y-%m-%d") if trades[0].entry_time else "",
        "period_end": trades[-1].exit_time.strftime("%Y-%m-%d") if trades[-1].exit_time else "",
        "total_contracts": total_contracts,
        "total_commission": round(total_commission, 2),
    }

    # Minimal trade list — PnL, exit_time, reason; include fills + MAE/MFE when present (for Daily Signature MC)
    trade_list = []
    for t in trades:
        rec = {
            "pnl": round(t.total_pnl, 2),
            "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M") if t.exit_time else "",
            "reason": getattr(t, "exit_reason", "") or "",
        }
        if getattr(t, "fills", None):
            rec["fills"] = [
                {"time": f.time.strftime("%Y-%m-%d %H:%M") if getattr(f, "time", None) and hasattr(f.time, "strftime") else "", "pnl": round(getattr(f, "pnl", 0) or 0, 2), "reason": getattr(f, "reason", "") or ""}
                for f in t.fills if getattr(f, "time", None)
            ]
        if getattr(t, "mae", None) is not None:
            rec["mae"] = round(t.mae, 2)
            if getattr(t, "mae_time", None):
                rec["mae_time"] = t.mae_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.mae_time, "strftime") else str(t.mae_time)
        if getattr(t, "mfe", None) is not None:
            rec["mfe"] = round(t.mfe, 2)
            if getattr(t, "mfe_time", None):
                rec["mfe_time"] = t.mfe_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.mfe_time, "strftime") else str(t.mfe_time)
        trade_list.append(rec)

    return {"stats": stats, "trades": trade_list}


def _run_prop_sim_from_trades_json(
    eval_trades_json: list,
    funded_trades_json: list,
    params: PropFirmParams,
) -> dict:
    """Run prop sim from JSON trade lists.
    
    Supports separate trade data for eval (qualification) and funded (master account)
    phases. If funded_trades_json is None or empty, eval trades are used for both.
    """
    t0 = time.time()
    try:
        app_log("info", "PROP_SIM_RUN: start (eval_trades type=%s len=%s)", type(eval_trades_json).__name__, len(eval_trades_json) if isinstance(eval_trades_json, list) else 0, extra_section="prop_sim")
        eval_list = eval_trades_json if isinstance(eval_trades_json, list) else []
        if not eval_list:
            app_log("warning", "PROP_SIM_RUN: empty eval list", extra_section="prop_sim")
            return {"error": "No eval trade data provided. Run a backtest first or load a saved one."}
        eval_signatures = build_daily_signatures_from_trades_json(eval_list)
        app_log("info", "PROP_SIM_RUN: eval_signatures len=%s", len(eval_signatures), extra_section="prop_sim")
        if not eval_signatures:
            app_log("warning", "PROP_SIM_RUN: no valid signatures", extra_section="prop_sim")
            return {"error": "No valid eval trade data for Monte Carlo. Build daily signatures from trades with exit_time and pnl (or total_pnl)."}

        funded_signatures = None
        if funded_trades_json and len(funded_trades_json) > 0:
            funded_signatures = build_daily_signatures_from_trades_json(funded_trades_json)
            app_log("debug", "PROP_SIM_RUN: funded_signatures len=%s", len(funded_signatures), extra_section="prop_sim")

        app_log("debug", "PROP_SIM_RUN: calling run_monte_carlo_from_daily_signatures (force_python=True)", extra_section="prop_sim")
        results = run_monte_carlo_from_daily_signatures(
            eval_signatures, params,
            funded_signatures=funded_signatures,
            eval_block_len=1,
            funded_block_len=5,
            force_python=True,  # Funded Stats page: use Python only to avoid Numba crashes
        )
        elapsed = time.time() - t0

        funded_same_as_eval = funded_signatures is None
        output = {
            "qualification": results.qualification,
            "eval_curves": results.eval_curves,
            "eval_curves_by_trade": getattr(results, "eval_curves_by_trade", {}),
            "breakeven_roi": results.breakeven_roi,
            "master_survival": results.master_survival,
            "payouts": results.payouts,
            "payout_smoothness": results.payout_smoothness,
            "success_stories": results.success_stories,
            "simulation_time_sec": round(elapsed, 2),
            "num_simulations": params.num_simulations,
            "eval_trade_count": len(eval_list),
            "funded_trade_count": len(funded_trades_json) if funded_trades_json else len(eval_list),
            "funded_same_as_eval": funded_same_as_eval,
        }
        app_log("info", "PROP_SIM_RUN: Monte Carlo done, building output", extra_section="prop_sim")
    except Exception as e:
        import traceback
        app_log("error", "PROP_SIM_RUN: exception: %s", e, exc_info=True, extra_section="prop_sim")
        traceback.print_exc()
        return {"error": str(e)}

    # Round all numeric values for display
    def round_dict(d, decimals=2):
        if isinstance(d, dict):
            return {k: round_dict(v, decimals) for k, v in d.items()}
        elif isinstance(d, list):
            return [round_dict(item, decimals) for item in d]
        elif isinstance(d, float):
            return round(d, decimals)
        elif isinstance(d, int):
            return d
        else:
            return d
    
    return round_dict(output, 2)


# ═══════════════════════════════════════════════════════════
# Optimizer — module-level state & top-level evaluate function
# (top-level so it works with ProcessPoolExecutor)
# ═══════════════════════════════════════════════════════════

# Shared optimizer state (set before each optimization run)
_opt_bar_arrays = None       # NumPy bar arrays (shared read-only)
_opt_bars = None             # Original Bar objects (for fallback)
_opt_base_params = {}        # Base parameter dict
_opt_direction = "maximize"
_opt_objective = ""
_opt_custom_formula = None
_opt_mc_sims = 2000
_opt_prop_params = None  # PropFirmParams for MC objectives (set from template when run starts)
_opt_prop_template = None  # "bulenox50k" | "lucidpro50k" | ... so optimizer uses same MC path as Funded Stats page
_opt_needs_mc = False
_opt_validation = "none"
_opt_wfa_splits = 5
_opt_wfa_anchored = True
_opt_cpcv_groups = 6
_opt_cpcv_test = 2
_opt_cpcv_purge = 0.01
_opt_cpcv_embargo = 0.01
_opt_min_trades = None  # If set, combos with trades < this get worst score (filter out low-trade overfitting)

# Objectives that require Monte Carlo; WFA/CPCV fold metrics don't include these, so use in-sample MC score
_opt_mc_only_objectives = frozenset({
    "mc_pass_rate", "mc_avg_days_to_pass", "mc_pct_getting_payout",
    "mc_avg_first_payout", "mc_avg_days_to_first_payout", "mc_pct_getting_4th_payout",
    "mc_avg_days_to_4th_payout", "mc_total_avg_gross", "mc_total_avg_net",
    "mc_survival_rate", "mc_drawdown_lock_rate", "mc_blow_rate_inv",
    "mc_roi", "mc_cost_efficiency",
})

# Caches (reset per optimization run)
_opt_indicator_cache = {}    # ind_key → (Indicators, ind_arrays)
_opt_result_cache = {}       # combo_key → result dict

# MaxDailyDrawdown cap per prop firm (strategy must not exceed firm's limit). Used by agent and docs.
PROP_FIRM_MAX_DAILY_DRAWDOWN_CAP = {
    "bulenox50k": 2500,
    "lucidpro50k": 1200,
    "lucidblack50k": 2000,
    "lucidflex50k": 2000,
    "tradeifyselect50kflex": 2000,
    "tradeifyselect50kdaily": 1000,
    "tradeifygrowth50k": 1250,
    "apexeod50k": 1000,
}

# Prop firm template presets for optimizer MC (same as Funded Stats templates)
OPTIMIZER_PROP_TEMPLATES = {
    "bulenox50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 40.0,
        "pass_fee": 150.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2500.0,
        "profit_target": 3000.0,
        "payout_threshold": 52600.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 1000.0,
        "max_payout_first_3": 1500.0,
        "consistency_rule_pct": 0.40,
        "max_simulation_days": None,
    },
    "lucidpro50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 112.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 3000.0,
        "payout_threshold": 52100.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 500.0,
        "max_payout_first_3": 1500.0,
        "consistency_rule_pct": 0.40,
        "max_simulation_days": None,
        "template_id": "lucidpro50k",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": 1200.0,
        "initial_trail_balance": 52100.0,
        "lucid_scale_dll_pct": 0.60,
        "min_profit_days": 5,
        "min_profit_per_day": 100.0,
        "days_to_payout": 5,
        "max_payout_tiers": [1500.0, 1500.0, 2000.0, 2000.0, 2500.0, 2500.0],
        "close_after_payout_number": 6,
    },
    "lucidblack50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 126.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 3000.0,
        "payout_threshold": 52100.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 500.0,
        "max_payout_first_3": 1500.0,
        "consistency_rule_pct": 0.40,
        "max_simulation_days": None,
        "template_id": "lucidblack50k",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": None,
        "initial_trail_balance": 52100.0,
        "lucid_scale_dll_pct": None,
        "close_after_payout_number": 4,
        "profit_goal_per_cycle": 3000.0,
        "bonus_profit_goal": 5000.0,
        "bonus_payout_from_payout": 2,
        "bonus_payout_through_payout": 4,
        "max_standard_payout": 1500.0,
        "max_payout_with_bonus": 3000.0,
        "use_profit_goal_instead_of_buffer": True,
        "eval_consistency_rule_pct": 0.60,
    },
    "lucidflex50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 91.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 3000.0,
        "payout_threshold": 52100.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 500.0,
        "max_payout_first_3": 2000.0,
        "consistency_rule_pct": 1.0,
        "max_simulation_days": None,
        "template_id": "lucidflex50k",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": None,
        "initial_trail_balance": 52100.0,
        "lucid_scale_dll_pct": None,
        "min_profit_days": 5,
        "min_profit_per_day": 150.0,
        "days_to_payout": None,
        "close_after_payout_number": 6,
        "max_payout_pct_of_profit": 0.50,
        "max_payout_dollar": 2000.0,
        "eval_consistency_rule_pct": 0.50,
    },
    "tradeifyselect50kflex": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 111.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 2500.0,
        "payout_threshold": 52100.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 0.0,
        "max_payout_first_3": 3000.0,
        "consistency_rule_pct": 1.0,
        "max_simulation_days": None,
        "template_id": "tradeifyselect50kflex",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": None,
        "initial_trail_balance": 52100.0,
        "min_profit_days": 5,
        "min_profit_per_day": 150.0,
        "close_after_payout_number": 5,
        "max_payout_pct_of_profit": 0.50,
        "max_payout_dollar": 3000.0,
        "eval_consistency_rule_pct": 0.40,
    },
    "tradeifyselect50kdaily": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 111.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 2500.0,
        "payout_threshold": 52100.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 250.0,
        "max_payout_first_3": 1000.0,
        "consistency_rule_pct": 1.0,
        "max_simulation_days": None,
        "template_id": "tradeifyselect50kdaily",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": 1000.0,
        "initial_trail_balance": 52100.0,
        "close_after_payout_number": 5,
        "payout_multiplier_of_cycle": 2.0,
        "max_payout_dollar": 1000.0,
        "trader_payout_pct": 0.90,
        "eval_consistency_rule_pct": 0.40,
    },
    "tradeifygrowth50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 97.0,
        "pass_fee": 0.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 3000.0,
        "payout_threshold": 53000.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 500.0,
        "max_payout_first_3": 1500.0,
        "consistency_rule_pct": 0.35,
        "max_simulation_days": None,
        "template_id": "tradeifygrowth50k",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": 1250.0,
        "initial_trail_balance": 52100.0,
        "min_profit_days": 5,
        "min_profit_per_day": 150.0,
        "close_after_payout_number": 5,
        "max_payout_tiers": [1500.0, 2000.0, 2500.0, 3000.0, 3000.0],
        "eval_consistency_rule_pct": None,
    },
    "apexeod50k": {
        "num_simulations": 10000,
        "max_qualification_days": 30,
        "master_account_sim_length_days": 365,
        "eval_cost": 30.0,
        "pass_fee": 99.0,
        "starting_balance": 50000.0,
        "trailing_drawdown": 2000.0,
        "profit_target": 3000.0,
        "payout_threshold": 52600.0,
        "locked_trailing_stop": 50100.0,
        "min_payout": 500.0,
        "max_payout_first_3": 1500.0,
        "consistency_rule_pct": 0.50,
        "max_simulation_days": None,
        "template_id": "apexeod50k",
        "drawdown_type": "eod",
        "max_loss_limit": 2000.0,
        "daily_loss_limit": 1000.0,
        "initial_trail_balance": 52100.0,
        "min_profit_days": 5,
        "min_profit_per_day": 250.0,
        "days_to_payout": 5,
        "max_payout_tiers": [1500.0, 1500.0, 2000.0, 2500.0, 2500.0, 3000.0],
        "close_after_payout_number": 6,
    },
}

# MC logging: reasons we've already printed this run (avoid spam)
_mc_logged_reasons = set()

# Memory safeguards: cap caches so long runs don't exhaust RAM (e.g. old CPU fallback or huge grids)
# When running as frozen exe, use smaller caps: exe has higher base memory and users often have less headroom
_is_frozen_exe = getattr(sys, "frozen", False)
MAX_RESULT_CACHE_SIZE = 6_000 if _is_frozen_exe else 15_000    # result dicts; evict oldest when over
MAX_INDICATOR_CACHE_SIZE = 150 if _is_frozen_exe else 400      # each entry = full indicator arrays over bars (large!)
LARGE_RUN_WARNING_THRESHOLD = 50_000  # warn when budget/grid exceeds this

# Per-run limits from Settings (optional). Set at start of each optimize run from request body.
_opt_run_max_result_cache = None
_opt_run_max_indicator_cache = None

# Lock to serialize indicator cache add/evict; semaphore limits concurrent allocations to avoid memory spike
_opt_indicator_cache_lock = threading.Lock()
_opt_indicator_compute_semaphore = threading.Semaphore(8)  # Allow more parallelism when optimizing indicator params


def _get_memory_log_line():
    """Return a one-line memory summary for logging (process RSS + system available)."""
    try:
        import psutil
        proc = psutil.Process()
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        vm = psutil.virtual_memory()
        avail_gb = round(vm.available / (1024**3), 2)
        used_pct = vm.percent
        return f"Memory: process {rss_mb:.0f} MB RSS, system {avail_gb} GB available ({used_pct}% used)"
    except Exception:
        return "Memory: (psutil not available)"

# Default namespace for custom formula eval: missing metrics (e.g. mc_* when MC not run) become 0 instead of NameError
CUSTOM_FORMULA_DEFAULT_NAMESPACE = {
    "profit_factor": 0.0, "total_pnl": 0.0, "win_rate": 0.0, "max_drawdown": 0.0,
    "avg_win": 0.0, "avg_loss": 0.0, "total_trades": 0, "avg_trade": 0.0,
    "max_win_streak": 0, "max_loss_streak": 0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0,
    "mc_pass_rate": 0.0, "mc_avg_days_to_pass": 0.0, "mc_pct_getting_payout": 0.0,
    "mc_avg_first_payout": 0.0, "mc_avg_days_to_first_payout": 0.0,
    "mc_pct_getting_4th_payout": 0.0, "mc_avg_days_to_4th_payout": 0.0,
    "mc_total_avg_gross": 0.0, "mc_total_avg_net": 0.0,
    "mc_survival_rate": 0.0, "mc_drawdown_lock_rate": 0.0, "mc_blow_rate_inv": 0.0,
    "mc_blow_rate": 0.0, "mc_roi": 0.0, "mc_cost_efficiency": 0.0,
}
# For agent: single source of truth for custom formula variable names (documented in system prompt)
CUSTOM_FORMULA_VAR_NAMES_STR = ", ".join(sorted(CUSTOM_FORMULA_DEFAULT_NAMESPACE.keys()))

# Short descriptions for UI (custom formula "Available variables" list)
CUSTOM_FORMULA_VAR_DESCRIPTIONS = {
    "profit_factor": "Profit factor",
    "total_pnl": "Net PnL ($)",
    "win_rate": "Win rate (%)",
    "max_drawdown": "Max drawdown ($)",
    "avg_win": "Avg win ($)",
    "avg_loss": "Avg loss ($, negative)",
    "total_trades": "Total trade count",
    "avg_trade": "Avg trade PnL ($)",
    "max_win_streak": "Max consecutive wins",
    "max_loss_streak": "Max consecutive losses",
    "sharpe": "Sharpe ratio",
    "sortino": "Sortino ratio",
    "calmar": "Calmar ratio",
    "mc_pass_rate": "Eval pass rate (%)",
    "mc_avg_days_to_pass": "Avg days to pass",
    "mc_pct_getting_payout": "% getting 1st payout",
    "mc_avg_first_payout": "Avg 1st payout ($)",
    "mc_avg_days_to_first_payout": "Avg days to 1st payout",
    "mc_pct_getting_4th_payout": "% getting 4th payout",
    "mc_avg_days_to_4th_payout": "Avg days to 4th payout",
    "mc_total_avg_gross": "Avg gross payouts ($)",
    "mc_total_avg_net": "Avg net to trader ($)",
    "mc_survival_rate": "Survival rate (%)",
    "mc_drawdown_lock_rate": "DD lock rate (%)",
    "mc_blow_rate_inv": "Inverse blow rate (higher better)",
    "mc_blow_rate": "Eval blow rate (%)",
    "mc_roi": "First payout ROI",
    "mc_cost_efficiency": "Cost to first payout",
}

# Indicator-affecting params (changing these requires recomputation)
INDICATOR_PARAM_KEYS = frozenset([
    "FastEMAPeriod", "SlowEMAPeriod", "RangeEMAPeriod",
    "ATRPeriod", "ATRSmoothPeriod", "ADXPeriod", "ADXSmoothPeriod",
    "UseRSIFilter", "RSIPeriod",
])

def _get_indicator_key(params_dict):
    """Hashable key from indicator-relevant params."""
    return tuple(sorted((k, params_dict.get(k)) for k in INDICATOR_PARAM_KEYS))


def _get_combo_key(combo_dict):
    """Hashable key for a full param combo."""
    return tuple(sorted(combo_dict.items()))


def _trim_result_cache_if_needed():
    """Evict oldest result cache entries to stay under limit (Settings or default)."""
    global _opt_run_max_result_cache
    limit = _opt_run_max_result_cache if _opt_run_max_result_cache is not None else MAX_RESULT_CACHE_SIZE
    evicted = 0
    while len(_opt_result_cache) > limit:
        first_key = next(iter(_opt_result_cache))
        del _opt_result_cache[first_key]
        evicted += 1
    if evicted > 0:
        gc.collect()  # Full collect to reclaim evicted memory promptly


def _trim_indicator_cache_if_needed():
    """Evict oldest indicator cache entries to stay under limit (Settings or default)."""
    global _opt_run_max_indicator_cache
    limit = _opt_run_max_indicator_cache if _opt_run_max_indicator_cache is not None else MAX_INDICATOR_CACHE_SIZE
    evicted = 0
    while len(_opt_indicator_cache) > limit:
        first_key = next(iter(_opt_indicator_cache))
        del _opt_indicator_cache[first_key]
        evicted += 1
    if evicted > 0:
        gc.collect()  # Full collect to reclaim evicted memory promptly


def _ensure_indicator_cache_room_and_add(ind_key, ind, ind_arrays):
    """Make room if at limit, then add. Caller must hold _opt_indicator_cache_lock."""
    global _opt_run_max_indicator_cache
    limit = _opt_run_max_indicator_cache if _opt_run_max_indicator_cache is not None else MAX_INDICATOR_CACHE_SIZE
    while len(_opt_indicator_cache) >= limit:
        first_key = next(iter(_opt_indicator_cache))
        del _opt_indicator_cache[first_key]
        gc.collect()
    _opt_indicator_cache[ind_key] = (ind, ind_arrays)


def _optimizer_process_pool_init(init_data):
    """Initialize worker process with optimizer state (for ProcessPoolExecutor)."""
    global _opt_bar_arrays, _opt_bars, _opt_base_params
    global _opt_direction, _opt_objective, _opt_custom_formula
    global _opt_mc_sims, _opt_prop_params, _opt_prop_template, _opt_needs_mc, _opt_validation
    global _opt_wfa_splits, _opt_wfa_anchored
    global _opt_cpcv_groups, _opt_cpcv_test, _opt_cpcv_purge, _opt_cpcv_embargo
    global _opt_min_trades
    global _opt_indicator_cache, _opt_result_cache
    global _opt_run_max_result_cache, _opt_run_max_indicator_cache
    _opt_bar_arrays = init_data.get("bar_arrays")
    _opt_bars = init_data.get("bars")
    _opt_base_params = init_data.get("base_params", {})
    _opt_direction = init_data.get("direction", "maximize")
    _opt_objective = init_data.get("objective", "")
    _opt_custom_formula = init_data.get("custom_formula")
    _opt_mc_sims = init_data.get("mc_sims", 2000)
    _opt_needs_mc = init_data.get("needs_mc", False)
    prop_params_dict = init_data.get("prop_params")
    _opt_prop_params = PropFirmParams(**prop_params_dict) if prop_params_dict else None
    _opt_prop_template = init_data.get("prop_firm_template")
    _opt_validation = init_data.get("validation", "none")
    _opt_wfa_splits = init_data.get("wfa_splits", 5)
    _opt_wfa_anchored = init_data.get("wfa_anchored", True)
    _opt_cpcv_groups = init_data.get("cpcv_groups", 6)
    _opt_cpcv_test = init_data.get("cpcv_test", 2)
    _opt_cpcv_purge = init_data.get("cpcv_purge", 0.01)
    _opt_cpcv_embargo = init_data.get("cpcv_embargo", 0.01)
    _opt_min_trades = init_data.get("min_trades")  # int or None
    _opt_run_max_result_cache = init_data.get("max_result_cache")
    _opt_run_max_indicator_cache = init_data.get("max_indicator_cache")
    _opt_indicator_cache.clear()
    _opt_result_cache.clear()


def evaluate_combo(combo_dict):
    """Top-level evaluation function for one parameter combination.
    
    Uses the Numba-compiled kernel for speed, falls back to Python
    backtester if the kernel fails.
    
    This is a top-level function (not a closure) so it can be pickled
    for ProcessPoolExecutor.
    """
    global _opt_result_cache, _opt_indicator_cache, _opt_indicator_cache_lock, _opt_indicator_compute_semaphore
    global _mc_logged_reasons

    # Fast path: exact duplicate detection
    # Return a copy so the optimizer can set r['params'] = combo per trial without
    # mutating a shared dict (which would make all final results show the same params).
    combo_key = _get_combo_key(combo_dict)
    if combo_key in _opt_result_cache:
        return copy.deepcopy(_opt_result_cache[combo_key])

    test_params = dict(_opt_base_params)
    test_params.update(combo_dict)
    # Filter to valid StrategyParams keys (ignore unknown params from baseParams/LLM)
    valid_keys = set(asdict(StrategyParams()).keys())
    test_params = {k: v for k, v in test_params.items() if k in valid_keys}
    test_params = _normalize_params_for_strategy(test_params)

    sp = StrategyParams(**test_params)

    try:
        # ── Indicator caching (semaphore limits concurrent allocations; lock prevents cache burst) ──
        ind_key = _get_indicator_key(test_params)
        if ind_key in _opt_indicator_cache:
            ind, ind_arrays = _opt_indicator_cache[ind_key]
        else:
            with _opt_indicator_compute_semaphore:
                ind = compute_indicators(_opt_bars, sp)
                ind_arrays = indicators_to_arrays(ind)
            with _opt_indicator_cache_lock:
                _ensure_indicator_cache_room_and_add(ind_key, ind, ind_arrays)

        # ── Convert params to Numba arrays ──
        int_p, float_p, bool_p = params_to_arrays(sp)

        # ── Compute min_bars ──
        lookbacks = [sp.FastEMAPeriod, sp.SlowEMAPeriod, sp.ATRPeriod,
                     sp.ATRSmoothPeriod, sp.RangeEMAPeriod, sp.ADXPeriod,
                     sp.ADXSmoothPeriod, 5]
        min_bars = max(lookbacks) + 10

        # ── Run Numba kernel (VWAP computed inline) ──
        result = run_fast_backtest(
            _opt_bar_arrays, ind_arrays,
            int_p, float_p, bool_p, min_bars,
        )
    except Exception as e_numba:
        # Fallback to Python backtester
        try:
            if ind_key not in _opt_indicator_cache:
                with _opt_indicator_compute_semaphore:
                    ind = compute_indicators(_opt_bars, sp)
                with _opt_indicator_cache_lock:
                    _ensure_indicator_cache_room_and_add(ind_key, ind, None)
            else:
                ind = _opt_indicator_cache[ind_key][0]
            bt = BananaBacktester(_opt_bars, ind, sp)
            bt.run(silent=True)
            result = _build_results_lite(bt)
        except Exception as e_py:
            print(f"[OPTIMIZER] Backtest failed (Numba: {e_numba!r}; Python fallback: {e_py!r})")
            import traceback
            traceback.print_exc()
            bad = {"score": float('-inf') if _opt_direction == 'maximize' else float('inf'),
                   "pnl": 0, "trades": 0, "metrics": {}}
            _opt_result_cache[combo_key] = bad
            _trim_result_cache_if_needed()
            return copy.deepcopy(bad)

    stats = result.get("stats", {})
    bt_pnl = stats.get("total_pnl", 0)
    bt_trades = stats.get("total_trades", 0)

    metrics = {
        "profit_factor": stats.get("profit_factor", 0),
        "total_pnl": bt_pnl,
        "win_rate": stats.get("win_rate", 0),
        "max_drawdown": stats.get("max_drawdown", 0),
        "avg_win": stats.get("avg_win", 0),
        "avg_loss": stats.get("avg_loss", 0),
        "total_trades": bt_trades,
        "avg_trade": bt_pnl / bt_trades if bt_trades > 0 else 0,
        "max_win_streak": stats.get("max_win_streak", 0),
        "max_loss_streak": stats.get("max_loss_streak", 0),
    }

    # Sharpe / Sortino / Calmar
    trade_pnls = [t["pnl"] for t in result.get("trades", [])]
    if len(trade_pnls) > 1:
        mean_pnl = _stat.mean(trade_pnls)
        std_pnl = _stat.stdev(trade_pnls)
        metrics["sharpe"] = (mean_pnl / std_pnl * (252 ** 0.5)) if std_pnl > 0 else 0
        down = [p for p in trade_pnls if p < 0]
        d_std = _stat.stdev(down) if len(down) > 1 else 1
        metrics["sortino"] = (mean_pnl / d_std * (252 ** 0.5)) if d_std > 0 else 0
        md = stats.get("max_drawdown", 0)
        metrics["calmar"] = bt_pnl / md if md > 0 else 0
    else:
        metrics["sharpe"] = metrics["sortino"] = metrics["calmar"] = 0

    # MC simulation (if needed). Use same path as Funded Stats for all templates (signatures + block bootstrap) so optimizer and Funded Stats match.
    mc_ran = False
    if _opt_needs_mc and bt_trades > 0:
        trade_list = result.get("trades", [])
        prop_p = _opt_prop_params if _opt_prop_params is not None else PropFirmParams(num_simulations=_opt_mc_sims)
        if _opt_prop_template:
            params_dict = asdict(prop_p)
            params_dict["template_id"] = _opt_prop_template
            prop_p = PropFirmParams(**params_dict)
        sim_result = _run_prop_sim_from_trades_json(trade_list, trade_list, prop_p)
        if "error" not in sim_result:
            mc_ran = True
            q = sim_result["qualification"]
            p = sim_result["payouts"]
            m = sim_result["master_survival"]
            def _n(v, default=0.0):
                if v is None: return float(default)
                try: return float(v)
                except (TypeError, ValueError): return float(default)
            metrics["mc_pass_rate"]         = _n(q.get("pass_rate"), 0)
            metrics["mc_avg_days_to_pass"]  = _n(q.get("avg_days_to_pass"), 0)
            metrics["mc_blow_rate"]         = _n(q.get("blow_rate"), 0)
            if _opt_objective == "mc_pass_rate" and (metrics["mc_pass_rate"] == 0 or metrics["mc_pass_rate"] == 0.0):
                if "mc_pass_rate_debug" not in _mc_logged_reasons:
                    _mc_logged_reasons.add("mc_pass_rate_debug")
                    print(f"[OPTIMIZER MC DEBUG] CPU: qualification keys={list(q.keys())!r}, q['pass_rate']={q.get('pass_rate')!r} (type={type(q.get('pass_rate')).__name__})")
            metrics["mc_pct_getting_payout"] = _n(p.get("pct_accounts_with_1_payouts"), 0)
            metrics["mc_pct_getting_4th_payout"] = _n(p.get("pct_accounts_with_4_payouts"), 0)
            metrics["mc_avg_first_payout"]   = _n(p.get("avg_amount_1_payout"), 0)
            metrics["mc_avg_days_to_first_payout"] = _n(p.get("avg_days_to_1_payout"), 0)
            metrics["mc_avg_days_to_4th_payout"] = _n(p.get("avg_days_to_4_payout"), 0)
            metrics["mc_total_avg_gross"]    = _n(p.get("total_avg_gross_payouts"), 0)
            metrics["mc_total_avg_net"]      = _n(p.get("total_avg_net_to_trader"), 0)
            metrics["mc_survival_rate"]      = 100 - _n(m.get("blow_rate_without_payout"), 0)
            metrics["mc_drawdown_lock_rate"] = _n(m.get("drawdown_lock_rate"), 0)
            metrics["mc_roi"]               = _n(p.get("first_payout_roi"), 0)
            metrics["mc_cost_efficiency"]   = _n(p.get("cost_to_first_payout"), 9999)
        else:
            if "prop_sim_error_cpu" not in _mc_logged_reasons:
                _mc_logged_reasons.add("prop_sim_error_cpu")
                print("[OPTIMIZER MC] prop_sim error:", sim_result.get("error", "?"))
    elif _opt_needs_mc and bt_trades == 0:
        if "0_trades_cpu" not in _mc_logged_reasons:
            _mc_logged_reasons.add("0_trades_cpu")
            print("[OPTIMIZER MC] CPU: MC skipped — 0 trades (need at least 1 trade for Monte Carlo)")
    if _opt_needs_mc and "mc_pass_rate" not in metrics:
        metrics.update({k: 0.0 for k in CUSTOM_FORMULA_DEFAULT_NAMESPACE if k.startswith("mc_")})

    # ── Score with validation ──
    objective = _opt_objective
    direction = _opt_direction
    custom_formula = _opt_custom_formula
    validation = _opt_validation

    def _resolve_score_key():
        if objective == "custom":
            return "sharpe"
        elif objective == "max_drawdown_inv":
            return "max_drawdown"
        elif objective == "mc_blow_rate_inv":
            return "mc_survival_rate"
        else:
            return objective

    def _compute_in_sample_score(m):
        if objective == "custom" and custom_formula:
            try:
                ns = {"__builtins__": {}, "math": math, "min": min, "max": max, "abs": abs}
                ns.update(CUSTOM_FORMULA_DEFAULT_NAMESPACE)
                for k, v in m.items():
                    if k in ns and v is not None and isinstance(v, (int, float)) and not math.isnan(v):
                        ns[k] = v
                return float(eval(custom_formula, ns))
            except Exception:
                return float('-inf') if direction == 'maximize' else float('inf')
        elif objective == "max_drawdown_inv":
            return m.get("max_drawdown", 0)
        elif objective == "mc_blow_rate_inv":
            return m.get("mc_survival_rate", 0) if _opt_needs_mc else 0
        else:
            score_val = m.get(objective, None)
            if score_val is None:
                # Objective key not found in metrics - this shouldn't happen
                # Return 0 as fallback, but this indicates a bug
                print(f"[WARNING] Objective '{objective}' not found in metrics. Available keys: {list(m.keys())}")
                return 0
            return score_val

    trade_list = result.get("trades", [])
    val_info = {}

    # WFA/CPCV use compute_fold_metrics which has no MC metrics; for MC objectives use in-sample score
    use_mc_in_sample = validation in ("wfa", "cpcv") and (
        objective in _opt_mc_only_objectives or (objective == "custom" and _opt_needs_mc)
    )

    if use_mc_in_sample:
        score = _compute_in_sample_score(metrics)
    elif validation == "wfa" and len(trade_list) >= _opt_wfa_splits * 2:
        score_key = _resolve_score_key()
        wfa_result = walk_forward_score(
            trade_list, n_splits=_opt_wfa_splits,
            anchored=_opt_wfa_anchored, score_key=score_key,
        )
        if objective == "custom" and custom_formula:
            fold_scores = []
            for detail in wfa_result.get("fold_details", []):
                fold_idx = detail["fold"] - 1
                sorted_t = sorted(trade_list, key=lambda t: t.get("exit_time", ""))
                gs = len(sorted_t) // _opt_wfa_splits
                start_i = fold_idx * gs
                end_i = (fold_idx + 1) * gs if fold_idx < _opt_wfa_splits - 1 else len(sorted_t)
                oos_trades = sorted_t[start_i:end_i]
                oos_m = compute_fold_metrics(oos_trades)
                fold_scores.append(_compute_in_sample_score(oos_m))
            score = sum(fold_scores) / len(fold_scores) if fold_scores else 0
        else:
            score = wfa_result["oos_score"]
        val_info = {
            "validation": "wfa",
            "fold_scores": wfa_result["fold_scores"],
            "fold_details": wfa_result["fold_details"],
        }

    elif validation == "cpcv" and len(trade_list) >= _opt_cpcv_groups * 2:
        score_key = _resolve_score_key()
        cpcv_result = cpcv_score(
            trade_list, n_groups=_opt_cpcv_groups,
            n_test_groups=_opt_cpcv_test,
            purge_pct=_opt_cpcv_purge, embargo_pct=_opt_cpcv_embargo,
            score_key=score_key,
        )
        score = cpcv_result["oos_score"]
        val_info = {
            "validation": "cpcv",
            "n_paths": cpcv_result["n_paths"],
            "fold_scores": cpcv_result["fold_scores"],
        }
    else:
        score = _compute_in_sample_score(metrics)

    # Debug: one-time log when Eval Pass Rate objective yields 0 despite MC running (CPU path)
    if _opt_objective == "mc_pass_rate" and mc_ran and (score == 0 or score == 0.0):
        if "mc_pass_rate_score_debug" not in _mc_logged_reasons:
            _mc_logged_reasons.add("mc_pass_rate_score_debug")
            pr = metrics.get("mc_pass_rate")
            print(f"[OPTIMIZER MC DEBUG] CPU path: score={score!r}, metrics['mc_pass_rate']={pr!r} (type={type(pr).__name__})")

    # Drop full trade list to free memory (only count needed for final_result)
    result["trades"] = bt_trades

    # Optional filter: omit results with too few trades (avoids overfitting to low-sample combos)
    if _opt_min_trades is not None and bt_trades < _opt_min_trades:
        score = float("-inf") if _opt_direction == "maximize" else float("inf")

    # Slim val_info for cache: drop fold_details (heavy per-fold breakdown); keep fold_scores, validation, n_paths
    val_info_slim = {k: v for k, v in val_info.items() if k != "fold_details"}

    final_result = {
        "score": round(score, 4) if isinstance(score, (float, int)) else score,
        "pnl": round(bt_pnl, 2),
        "trades": bt_trades,
        "metrics": {k: (round(v, 4) if isinstance(v, float) else (v if v is not None else 0)) for k, v in metrics.items()},
        "mc_ran": mc_ran if _opt_needs_mc else False,
        **val_info_slim,
    }
    _opt_result_cache[combo_key] = final_result
    _trim_result_cache_if_needed()
    return final_result


# ═══════════════════════════════════════════════════════════
# GPU check endpoint (stub - CPU only)
# ═══════════════════════════════════════════════════════════

@app.get("/api/gpu-check")
async def api_gpu_check():
    """Return CPU-only status (GPU/CUDA support removed)."""
    return JSONResponse({
        "available": False,
        "compatible": False,
        "compatibility_reason": "CPU only",
        "device_name": None,
        "cuda_version": None,
    })


@app.get("/api/data-files")
async def get_data_files():
    """List all available data files (.txt files in data directory)."""
    try:
        DATA_DIR.mkdir(exist_ok=True)
        data_files = []
        # Use same discovery as load: all search dirs, same exclusions
        for file in _discover_data_files():
            try:
                # Fast metadata extraction: read first and last lines only
                file_path = str(file)
                start_date = None
                end_date = None
                total_bars = None
                
                # Count lines and get first/last dates without loading entire file
                with open(file_path, 'r', encoding='utf-8') as f:
                    first_line = None
                    last_line = None
                    line_count = 0
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#'):
                            continue
                        if first_line is None:
                            first_line = line
                        last_line = line
                        line_count += 1
                
                # Parse dates from first and last lines
                if first_line:
                    try:
                        parts = first_line.split(';')
                        if len(parts) >= 1:
                            dt_str = parts[0]
                            from datetime import datetime
                            dt = datetime.strptime(dt_str, "%Y%m%d %H%M%S")
                            start_date = dt.strftime("%Y-%m-%d")
                    except:
                        pass
                
                if last_line:
                    try:
                        parts = last_line.split(';')
                        if len(parts) >= 1:
                            dt_str = parts[0]
                            from datetime import datetime
                            dt = datetime.strptime(dt_str, "%Y%m%d %H%M%S")
                            end_date = dt.strftime("%Y-%m-%d")
                    except:
                        pass
                
                data_files.append({
                    "filename": file.name,
                    "total_bars": line_count,
                    "start_date": start_date,
                    "end_date": end_date,
                    "is_current": file.name == _loaded_data_file,
                })
            except Exception as e:
                    # If we can't read it, still include it but without details
                    data_files.append({
                        "filename": file.name,
                        "total_bars": None,
                        "start_date": None,
                        "end_date": None,
                        "is_current": file.name == _loaded_data_file,
                        "error": str(e),
                    })
        
        # Sort by filename
        data_files.sort(key=lambda x: x["filename"])
        return {"files": data_files}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/system-info")
async def get_system_info():
    """Get CPU and system information."""
    try:
        import platform
        import psutil
        
        cpu_info = {
            "cpu_count": psutil.cpu_count(logical=False),  # Physical cores
            "cpu_count_logical": psutil.cpu_count(logical=True),  # Logical cores
            "cpu_freq": {
                "current": round(psutil.cpu_freq().current, 2) if psutil.cpu_freq() else None,
                "min": round(psutil.cpu_freq().min, 2) if psutil.cpu_freq() else None,
                "max": round(psutil.cpu_freq().max, 2) if psutil.cpu_freq() else None,
            },
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "cpu_percent_per_core": psutil.cpu_percent(interval=0.1, percpu=True),
        }
        
        memory = psutil.virtual_memory()
        memory_info = {
            "total_gb": round(memory.total / (1024**3), 2),
            "available_gb": round(memory.available / (1024**3), 2),
            "used_gb": round(memory.used / (1024**3), 2),
            "percent": memory.percent,
        }
        
        system_info = {
            "platform": platform.system(),
            "platform_release": platform.release(),
            "platform_version": platform.version(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
        }
        
        return {
            "cpu": cpu_info,
            "memory": memory_info,
            "system": system_info,
        }
    except ImportError:
        # psutil not available, return basic info
        import platform
        return {
            "cpu": {
                "cpu_count": os.cpu_count() or 1,
                "cpu_count_logical": os.cpu_count() or 1,
            },
            "memory": {},
            "system": {
                "platform": platform.system(),
                "platform_release": platform.release(),
                "architecture": platform.machine(),
                "processor": platform.processor(),
            },
            "note": "psutil not available - limited system info",
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


# ═══════════════════════════════════════════════════════════
# Auto-update endpoints
# ═══════════════════════════════════════════════════════════

@app.get("/api/update-status")
async def get_update_status():
    """Check for available updates."""
    try:
        from updater import get_update_info
        info = get_update_info()
        print(f"[UPDATE STATUS] Current: {info.get('current_version')}, Latest: {info.get('remote_commit')}, Has Update: {info.get('has_update')}, Is Bundled: {info.get('is_bundled')}")
        return info
    except Exception as e:
        print(f"[UPDATE STATUS] Error: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e), "current_version": "unknown"})


@app.post("/api/apply-update")
async def apply_update():
    """Apply available updates. Bundled: download zip, replace exe+VERSION.txt, then close. Dev: git pull."""
    try:
        from updater import (
            check_for_updates,
            apply_updates,
            apply_bundled_update,
            get_latest_release_from_github,
            IS_BUNDLED,
        )
        has_update, local, remote, error = check_for_updates()
        if error:
            return JSONResponse(status_code=500, content={"error": error, "success": False})
        if not has_update:
            return {"success": True, "message": "Already up to date", "updated": False}
        # Bundled exe: download release zip and schedule replace of exe + VERSION.txt (keeps data/)
        if IS_BUNDLED:
            tag, download_url, _ = get_latest_release_from_github()
            if not download_url:
                return JSONResponse(status_code=500, content={"error": "No download URL for latest release", "success": False})
            success, message = apply_bundled_update(download_url)
            if success:
                return {"success": True, "message": message, "updated": True, "close_app": True}
            return JSONResponse(status_code=500, content={"error": message, "success": False})
        # Dev: git pull
        success, message, new_commit = apply_updates()
        if success:
            return {"success": True, "message": message, "updated": True, "old_version": local, "new_version": new_commit}
        return JSONResponse(status_code=500, content={"error": message, "success": False})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e), "success": False})


# ═══════════════════════════════════════════════════════════
# Optimizer endpoint
# ═══════════════════════════════════════════════════════════

@app.post("/api/optimize")
async def api_optimize(request: Request):
    """
    Run parameter optimization with the chosen search method.

    Expects JSON body:
      {
        "method": "grid"|"random"|"bayesian"|"tpe"|"cmaes"|"sobol",
        "budget": 200,               // max evaluations (ignored for grid)
        "objective": "profit_factor" | "mc_pass_rate" | "custom" | ...,
        "direction": "maximize" | "minimize",
        "customFormula": "...",       // only when objective == "custom"
        "minTrades": 30,              // optional: exclude results with fewer trades (0/omit = no filter)
        "mcSims": 2000,
        "params": [ { name, type, min, max, step }, ... ],
        "baseParams": { ... }
      }

    Returns:
      {
        "results": [ { params, score, pnl, trades, metrics }, ... ],
        "param_names": [...],
        "objective_label": "..."
      }
    """
    app_log("info", "OPTIMIZE: request received", extra_section="optimizer")
    global optimizer_progress, optimizer_cancel_flag
    global _opt_bar_arrays, _opt_bars, _opt_base_params, _opt_direction
    global _opt_objective, _opt_custom_formula, _opt_mc_sims, _opt_prop_params, _opt_prop_template, _opt_needs_mc
    global _opt_validation, _opt_wfa_splits, _opt_wfa_anchored
    global _opt_cpcv_groups, _opt_cpcv_test, _opt_cpcv_purge, _opt_cpcv_embargo
    global _opt_min_trades
    global _opt_indicator_cache, _opt_vwap_cache, _opt_result_cache
    global _opt_run_max_result_cache, _opt_run_max_indicator_cache, _mc_logged_reasons

    # ── Progress callback setup (early so we can log initialization) ──
    t0 = time.time()
    _optimizer_results_buffer.clear()

    def add_log(message, level="info"):
        """Add a log message to optimizer_progress."""
        try:
            timestamp = datetime.now().strftime("%H:%M:%S")
            log_entry = {
                "time": timestamp,
                "level": level,  # "info", "success", "warning", "error"
                "message": message
            }
            # Ensure logs list exists
            if "logs" not in optimizer_progress:
                optimizer_progress["logs"] = []
            optimizer_progress["logs"].append(log_entry)
            # Keep only last 100 logs
            if len(optimizer_progress["logs"]) > 100:
                optimizer_progress["logs"] = optimizer_progress["logs"][-100:]
            # Also print to console for debugging
            print(f"[OPTIMIZER {level.upper()}] {timestamp} {message}")
            try:
                app_log("info" if level == "success" else level, "OPTIMIZE: %s", message, extra_section="optimizer")
            except Exception:
                pass
        except Exception as e:
            # If logging fails, at least print to console
            print(f"[OPTIMIZER LOG ERROR] {message}: {e}")

    # ── Check if optimization is already running ──
    current_status = optimizer_progress.get("status")
    if current_status == "running":
        return JSONResponse(
            status_code=400,
            content={"error": "An optimization is already running. Please wait for it to complete or cancel it first."}
        )
    
    # ── If previous optimization was cancelled or completed, reset everything for fresh start ──
    if current_status in ("cancelled", "done", "error"):
        print("[OPTIMIZER] Resetting optimizer state for new optimization...")
        # Clear all optimizer state
        optimizer_cancel_flag = False
        optimizer_progress = {
            "status": "idle",
            "method": "",
            "evals_done": 0,
            "evals_total": 0,
            "best_score": None,
            "best_params": None,
            "elapsed_sec": 0,
            "top_results": [],
            "logs": [],
        }

    # Reset progress and set status early so frontend can start polling
    optimizer_cancel_flag = False
    optimizer_progress.update({
        "status": "running", "method": "initializing",
        "evals_done": 0, "evals_total": 0,
        "best_score": None, "best_params": None,
        "elapsed_sec": 0,
        "top_results": [],
        "logs": [],
    })
    
    # Log immediately that we received the request
    add_log("Optimization request received", "info")
    add_log(_get_memory_log_line(), "info")

    try:
        body = await request.json()
        app_log("info", "OPTIMIZE: body parsed, method=%s", body.get("method"), extra_section="optimizer")
        add_log("Request body parsed successfully", "info")
        method      = body.get("method", "grid")
        budget      = body.get("budget", 200)
        objective   = body.get("objective", "profit_factor")
        direction   = body.get("direction", "maximize")
        custom_formula = body.get("customFormula")
        mc_sims     = body.get("mcSims", 2000)
        prop_firm_template = body.get("propFirmTemplate") or "custom"  # "bulenox50k" | "custom"
        opt_params  = body.get("params", [])
        base_params = body.get("baseParams", {})
        data_file   = body.get("DataFile", None)  # Optional data file override
        # Optional session filter: only keep bars in [session_start_hour, session_end_hour) (data timezone, e.g. CT)
        session_start_hour = body.get("sessionStartHour")  # int or None
        session_end_hour   = body.get("sessionEndHour")    # int or None

        # Validation parameters
        validation   = body.get("validation", "none")       # "none" | "wfa" | "cpcv"
        val_params   = body.get("validationParams", {})
        wfa_splits   = val_params.get("n_splits", 5)
        wfa_anchored = val_params.get("anchored", True)
        cpcv_groups  = val_params.get("n_groups", 6)
        cpcv_test    = val_params.get("n_test_groups", 2)
        cpcv_purge   = val_params.get("purge_pct", 1.0) / 100.0   # UI sends %, we need fraction
        cpcv_embargo  = val_params.get("embargo_pct", 1.0) / 100.0
        # Optional: exclude results with fewer than this many trades (avoids overfitting to low-sample combos)
        min_trades_raw = body.get("minTrades")
        min_trades = None
        if min_trades_raw is not None:
            try:
                n = int(min_trades_raw)
                if n > 0:
                    min_trades = n
            except (TypeError, ValueError):
                pass
        # Optional memory limit from Settings: max RAM (GB). We convert to cache caps.
        max_ram_gb = body.get("maxRamGb")  # float or None

        if not opt_params:
            return JSONResponse(status_code=400, content={"error": "No parameters to optimize."})

        # Apply memory limit: from Settings, or auto-cap to ~40% of available RAM
        _opt_run_max_result_cache = None
        _opt_run_max_indicator_cache = None
        try:
            ram_gb = max_ram_gb
            if ram_gb is None or (isinstance(ram_gb, (int, float)) and ram_gb <= 0):
                # Auto-cap: use ~40% of available system RAM to avoid exhausting memory
                try:
                    import psutil
                    vm = psutil.virtual_memory()
                    avail_gb = vm.available / (1024**3)
                    ram_gb = max(2.0, avail_gb * 0.4)  # use at most 40% of available, min 2 GB
                except Exception:
                    ram_gb = None
            if ram_gb is not None:
                r = float(ram_gb)
                if r > 0:
                    # Reserve ~40% for bars, results list, Python overhead; use ~60% for caches
                    cache_budget_gb = r * 0.6
                    # ~60% of cache budget for result cache (~200 KB/entry), ~40% for indicator cache
                    # Indicator entries are huge: ~80 MB each for large datasets (full arrays over all bars)
                    _opt_run_max_result_cache = min(MAX_RESULT_CACHE_SIZE, max(1000, int(cache_budget_gb * 0.6 * 1024 / 0.2)))
                    _opt_run_max_indicator_cache = min(MAX_INDICATOR_CACHE_SIZE, max(15, int(cache_budget_gb * 0.4 * 1024 / 80)))
        except (TypeError, ValueError):
            pass

        def _refine_indicator_cache_limit(n_bars: int):
            """Refine indicator cache cap using bar count (called after bars are loaded)."""
            global _opt_run_max_indicator_cache
            if _opt_run_max_indicator_cache is None or n_bars <= 0:
                return
            # Each indicator entry ≈ n_bars * 8 bytes * ~12 arrays ≈ 96 * n_bars bytes
            bytes_per_entry = max(80 * 1024 * 1024, n_bars * 8 * 12)  # min 80 MB for small datasets
            try:
                ram_gb = max_ram_gb
                if ram_gb is None or (isinstance(ram_gb, (int, float)) and ram_gb <= 0):
                    try:
                        import psutil
                        vm = psutil.virtual_memory()
                        ram_gb = max(2.0, vm.available / (1024**3) * 0.4)
                    except Exception:
                        return
                r = float(ram_gb)
                if r <= 0:
                    return
                cache_budget_gb = r * 0.6
                indicator_budget_bytes = cache_budget_gb * 0.4 * (1024**3)
                cap = max(10, int(indicator_budget_bytes / bytes_per_entry))  # Larger cache = fewer recomputes when optimizing indicator params
                _opt_run_max_indicator_cache = min(MAX_INDICATOR_CACHE_SIZE, cap)
            except (TypeError, ValueError):
                pass

        def on_progress(done, total):
            optimizer_progress["evals_done"]  = done
            optimizer_progress["evals_total"] = total if total > 0 else done  # For infinite mode
            optimizer_progress["elapsed_sec"] = round(time.time() - t0, 1)
            # Full GC periodically to reclaim memory when results flow (spike prevention)
            if done > 0 and done % 50 == 0:
                gc.collect()
            # Update top 20 results from cache (snapshot to avoid race with concurrent writes)
            all_results = []
            for combo_key, result in list(_opt_result_cache.items()):
                if isinstance(result, dict) and 'score' in result:
                    all_results.append(result)
            
            # Sort by score (descending for maximize, ascending for minimize)
            reverse = (direction == "maximize")
            all_results.sort(key=lambda x: x.get('score', 0), reverse=reverse)
            
            # Keep top 20; merge base_params so locked (min=max) params show correct values
            top_20_raw = all_results[:20]
            top_20 = []
            for r in top_20_raw:
                rcopy = dict(r)
                full_params = dict(base_params)
                full_params.update(rcopy.get("params", {}))
                rcopy["params"] = full_params
                top_20.append(rcopy)
            optimizer_progress["top_results"] = top_20
            if top_20:
                optimizer_progress["best_score"] = top_20[0].get("score")
                optimizer_progress["best_params"] = top_20[0].get("params")

        def is_cancelled():
            return optimizer_cancel_flag

        def make_logging_eval_fn(inner_fn, total, log_fn, needs_mc):
            """Wrap eval_fn to log each trial: run index, score, trades, MC ran. Handles batch (list) calls."""
            counter = [0]  # mutable for closure
            lock = threading.Lock()

            def logging_fn(combo_or_combos):
                try:
                    result_or_list = inner_fn(combo_or_combos)
                except BaseException as e:
                    print(f"[OPTIMIZER] evaluate_combo raised: {type(e).__name__}: {e}", flush=True)
                    import traceback
                    traceback.print_exc()
                    raise
                if isinstance(combo_or_combos, list):
                    with lock:
                        counter[0] += len(result_or_list) if result_or_list else 0
                        n = counter[0]
                        try:
                            log_fn(f"  Batch: {n}/{total} evals completed", "info")
                        except Exception:
                            pass
                    return result_or_list
                result = result_or_list
                with lock:
                    counter[0] += 1
                    n = counter[0]
                    try:
                        score = result.get("score", 0) if isinstance(result, dict) else 0
                        trades = result.get("trades", 0) if isinstance(result, dict) else 0
                        mc_ran = result.get("mc_ran", False) if isinstance(result, dict) else False
                        if needs_mc:
                            mc_str = "MC=yes" if mc_ran else "MC=no"
                        else:
                            mc_str = "MC=n/a"
                        log_fn(f"  Trial {n}/{total}  score={score}  trades={trades}  {mc_str}", "info")
                    except Exception:
                        log_fn(f"  Trial {n}/{total}  (log error)", "info")
                return result

            if hasattr(inner_fn, "flush"):
                logging_fn.flush = inner_fn.flush
            return logging_fn

        # Update method in progress now that we know it
        optimizer_progress["method"] = method
        optimizer_progress["evals_total"] = budget
        
        # ── Log initialization steps ──
        add_log("=" * 50, "info")
        add_log("OPTIMIZATION INITIALIZATION STARTED", "info")
        add_log("=" * 50, "info")
        add_log(f"Received optimization request at {datetime.now().strftime('%H:%M:%S')}", "info")
        
        # Objective label lookup
        objective_labels = {
            "profit_factor": "Profit Factor", "total_pnl": "Net PnL ($)",
            "sharpe": "Sharpe Ratio", "sortino": "Sortino Ratio",
            "win_rate": "Win Rate (%)", "max_drawdown_inv": "Min Max Drawdown",
            "calmar": "Calmar Ratio", "avg_trade": "Avg Trade PnL",
            "mc_pass_rate": "Eval Pass Rate (%)", "mc_avg_days_to_pass": "Avg Days to Pass",
            "mc_pct_getting_payout": "% Getting Payout", "mc_pct_getting_4th_payout": "% Getting 4th Payout",
            "mc_avg_first_payout": "Avg 1st Payout ($)", "mc_avg_days_to_first_payout": "Avg Days to First Payout",
            "mc_avg_days_to_4th_payout": "Avg Days to 4th Payout",
            "mc_total_avg_gross": "Avg Gross Payouts ($)", "mc_total_avg_net": "Avg Net to Trader ($)",
            "mc_survival_rate": "Survival Rate (%)", "mc_drawdown_lock_rate": "DD Lock Rate (%)",
            "mc_blow_rate_inv": "Blow Rate (w/o payout)", "mc_roi": "First Payout ROI",
            "mc_cost_efficiency": "Cost to First Payout", "custom": "Custom Formula",
        }
        
        add_log(f"Configuration: Method={method.upper()}, Objective={objective_labels.get(objective, objective)}, Direction={direction}", "info")
        add_log(f"Budget: {budget:,} evaluations", "info")
        add_log(f"Parameters to optimize: {len(opt_params)}", "info")
        for i, param in enumerate(opt_params, 1):
            param_type = param.get('type', 'unknown')
            param_min = param.get('min', 'N/A')
            param_max = param.get('max', 'N/A')
            param_step = param.get('step', 'N/A')
            add_log(f"  [{i}] {param.get('name', 'unknown')}: {param_type} range [{param_min}, {param_max}] step {param_step}", "info")

        # Build ParamSpace — ensure each param has 'step' (ParamSpace requires it)
        add_log("Building parameter space from definitions...", "info")
        for p in opt_params:
            if 'step' not in p:
                t = p.get('type', 'float')
                mn = float(p.get('min', 0))
                mx = float(p.get('max', 1))
                if t == 'bool':
                    p['step'] = 1
                elif t == 'int':
                    p['step'] = max(1, int((mx - mn) / 10) if mx > mn else 1)
                else:
                    p['step'] = (mx - mn) / 10.0 if mx > mn else 0.1
        try:
            space = ParamSpace(opt_params)
            param_names = space.names
            add_log(f"Parameter space built successfully: {len(param_names)} dimensions", "success")
        except Exception as e:
            add_log(f"ERROR building parameter space: {e}", "error")
            raise

        # For grid search, cap total combos
        if method == "grid":
            total_grid = space.grid_size()
            if total_grid > 50000:
                return JSONResponse(status_code=400, content={
                    "error": f"Too many combinations ({total_grid:,}). Reduce parameter ranges / increase step sizes. Max is 50,000."
                })
            budget = total_grid
            add_log(f"Grid search: {total_grid:,} total combinations", "info")

        # MC needed?
        mc_objectives = {
            "mc_pass_rate", "mc_avg_days_to_pass", "mc_pct_getting_payout",
            "mc_avg_first_payout", "mc_avg_days_to_first_payout",
            "mc_pct_getting_4th_payout", "mc_avg_days_to_4th_payout",
            "mc_total_avg_gross", "mc_total_avg_net",
            "mc_survival_rate", "mc_drawdown_lock_rate", "mc_blow_rate_inv",
            "mc_roi", "mc_cost_efficiency", "custom",
        }
        needs_mc = objective in mc_objectives
        if needs_mc:
            add_log(f"Monte Carlo simulation enabled: {mc_sims:,} simulations per evaluation", "info")
            if prop_firm_template in OPTIMIZER_PROP_TEMPLATES:
                add_log(f"Prop firm template: {prop_firm_template}", "info")
            if objective == "custom":
                add_log("Custom formula may use MC metrics (mc_pass_rate, mc_avg_days_to_pass, etc.)", "info")
            _mc_logged_reasons = set()

        # ── Load data file if specified, otherwise use global bars ──
        add_log("Preparing data for optimization...", "info")
        opt_bars = bars
        opt_bar_arrays_local = bar_arrays
        if data_file:
            add_log(f"Custom data file requested: {data_file}", "info")
            # Reuse startup-loaded data if it's the same file (avoids loading and converting again)
            if _loaded_data_file == data_file and data_ready and bars is not None and bar_arrays is not None:
                opt_bars = bars
                opt_bar_arrays_local = bar_arrays
                add_log(f"  Using already-loaded data: {data_file} ({len(opt_bars):,} bars)", "success")
            else:
                data_path = DATA_DIR / data_file
                if not data_path.exists():
                    add_log(f"ERROR: Data file not found: {data_file}. Expected in: {DATA_DIR}", "error")
                    return JSONResponse(status_code=400, content={"error": f"Data file not found: {data_file}. Expected in: {DATA_DIR}"})
                add_log(f"  Found at: {data_path}", "info")
                add_log(f"  Loading data file...", "info")
                opt_bars = load_data(str(data_path))
                if not opt_bars:
                    add_log(f"ERROR: Failed to load data from {data_file}", "error")
                    return JSONResponse(status_code=400, content={"error": f"Failed to load data from {data_file}"})
                add_log(f"  Loaded {len(opt_bars):,} bars from {data_file}", "success")
                add_log(f"  Converting to arrays for optimizer...", "info")
                opt_bar_arrays_local = bars_to_arrays(opt_bars)
                add_log(f"  Data arrays prepared", "success")
        else:
            if opt_bars is None:
                add_log("ERROR: No data loaded and no data file specified", "error")
                return JSONResponse(status_code=400, content={"error": "No data available. Please load data first."})
            add_log(f"Using default data: {len(opt_bars):,} bars", "info")
            if opt_bar_arrays_local is None:
                add_log("  Converting to arrays...", "info")
                opt_bar_arrays_local = bars_to_arrays(opt_bars)
                add_log("  Data arrays prepared", "success")

        # ── Optional session filter: user supplies EST; data is CT → convert EST to CT and keep bars in that range ──
        if session_start_hour is not None and session_end_hour is not None:
            try:
                start_est = int(session_start_hour)
                end_est   = int(session_end_hour)
                if 0 <= start_est <= 23 and 0 <= end_est <= 23 and start_est != end_est:
                    # EST is 1 hour ahead of CT (e.g. 9:30 EST = 8:30 CT)
                    start_h = (start_est - 1) % 24
                    end_h   = (end_est - 1) % 24
                    n_before = len(opt_bars)
                    if start_h < end_h:
                        opt_bars = [b for b in opt_bars if start_h <= b.dt.hour < end_h]
                    else:
                        opt_bars = [b for b in opt_bars if b.dt.hour >= start_h or b.dt.hour < end_h]
                    opt_bar_arrays_local = bars_to_arrays(opt_bars)
                    add_log(f"Session filter: {start_est}:00–{end_est}:00 EST (→ {start_h}–{end_h} CT in data) → {len(opt_bars):,} bars (was {n_before:,})", "success")
            except (TypeError, ValueError):
                pass

        # Refine indicator cache limit using bar count (indicator size scales with bars)
        n_bars = len(opt_bar_arrays_local.get("open", [])) if opt_bar_arrays_local is not None else 0
        if n_bars > 0:
            _refine_indicator_cache_limit(n_bars)
            add_log(f"  Indicator cache cap (bar-scaled): {_opt_run_max_indicator_cache}", "info")

        # ── Set module-level optimizer state (used by top-level evaluate_combo) ──
        add_log("Setting up optimizer state variables...", "info")
        _opt_bar_arrays = opt_bar_arrays_local
        _opt_bars = opt_bars
        _opt_base_params = base_params
        _opt_direction = direction
        _opt_objective = objective
        _opt_custom_formula = custom_formula
        _opt_mc_sims = mc_sims
        _opt_needs_mc = needs_mc
        if needs_mc:
            if prop_firm_template in OPTIMIZER_PROP_TEMPLATES:
                _opt_prop_params_dict = dict(OPTIMIZER_PROP_TEMPLATES[prop_firm_template])
                _opt_prop_params_dict["num_simulations"] = mc_sims
                _opt_prop_params = PropFirmParams(**_opt_prop_params_dict)
                _opt_prop_template = prop_firm_template
            else:
                _opt_prop_params = PropFirmParams(num_simulations=mc_sims)
                _opt_prop_template = None
        else:
            _opt_prop_params = None
            _opt_prop_template = None
        _opt_validation = validation
        _opt_wfa_splits = wfa_splits
        _opt_wfa_anchored = wfa_anchored
        _opt_cpcv_groups = cpcv_groups
        _opt_cpcv_test = cpcv_test
        _opt_cpcv_purge = cpcv_purge
        _opt_cpcv_embargo = cpcv_embargo
        _opt_min_trades = min_trades
        add_log("  State variables initialized", "success")
        if min_trades is not None:
            add_log(f"  Minimum trades filter: excluding results with < {min_trades} trades", "info")
        add_log(_get_memory_log_line(), "info")

        # Reset caches for fresh optimization run
        add_log("Clearing caches for fresh optimization run...", "info")
        cache_size_before = len(_opt_indicator_cache)
        result_cache_size_before = len(_opt_result_cache)
        _opt_indicator_cache.clear()
        _opt_result_cache.clear()
        add_log(f"  Cleared {cache_size_before} indicator cache entries, {result_cache_size_before} result cache entries", "info")
        
        # Pre-warm indicator cache with base params (aggressive caching)
        add_log("Pre-warming indicator cache with base parameters...", "info")
        try:
            # Only pass StrategyParams fields (baseParams may include DataFile or other UI keys)
            valid_keys = set(asdict(StrategyParams()).keys())
            base_params_filtered = {k: v for k, v in base_params.items() if k in valid_keys}
            base_ind_key = _get_indicator_key(base_params_filtered)
            if base_ind_key not in _opt_indicator_cache:
                add_log("  Computing indicators for base parameters...", "info")
                sp = StrategyParams(**base_params_filtered)
                ind = compute_indicators(opt_bars, sp)
                ind_arrays = indicators_to_arrays(ind)
                _opt_indicator_cache[base_ind_key] = (ind, ind_arrays)
                add_log("  Base parameters cached successfully", "success")
            else:
                add_log("  Base parameters already in cache", "info")
        except Exception as e:
            add_log(f"  WARNING: Failed to pre-warm cache: {e}", "warning")
        
        # Validation setup
        if validation != "none":
            if validation == "wfa":
                mode = "Anchored" if wfa_anchored else "Rolling"
                add_log(f"Walk-Forward Analysis: {wfa_splits} splits, {mode} mode", "info")
            elif validation == "cpcv":
                from math import comb
                n_paths = comb(cpcv_groups, cpcv_test)
                add_log(f"CPCV: {cpcv_groups} groups, {cpcv_test} test groups, {n_paths} paths", "info")
        
        # ── Run optimizer ──
        maximize = (direction == "maximize")
        
        # Optimization runs on CPU only
        n_cpu = os.cpu_count() or 1
        n_opt_workers = max(1, n_cpu - 1)
        try:
            env_workers = os.environ.get("USE_OPTIMIZER_WORKERS", "").strip()
            if env_workers:
                n_opt_workers = max(1, int(env_workers))
                add_log(f"Using {n_opt_workers} worker(s) (USE_OPTIMIZER_WORKERS={env_workers})", "info")
        except (ValueError, TypeError):
            pass
        if n_opt_workers == 1:
            add_log("Single-threaded mode (use USE_OPTIMIZER_WORKERS=2+ to enable parallel evals)", "info")
        else:
            add_log(f"CPU mode: {n_cpu} CPU cores detected, using {n_opt_workers} worker thread(s)", "info")
        eval_fn = evaluate_combo
        
        add_log(f"Preparing to start {method.upper()} optimization with budget of {budget:,} evaluations", "info")
        if getattr(sys, "frozen", False):
            add_log("Installed app (exe): using reduced cache limits to avoid high memory use.", "info")
        if _opt_run_max_result_cache is not None or _opt_run_max_indicator_cache is not None:
            add_log(f"Cache limits: result ≤{_opt_run_max_result_cache or 0:,}, indicator ≤{_opt_run_max_indicator_cache or 0:,}", "info")
        if budget > LARGE_RUN_WARNING_THRESHOLD:
            add_log(f"Large run ({budget:,} evals): caches are capped to limit memory use. If the app slows down, reduce budget or grid size.", "warning")
        
        use_processes = (
            n_opt_workers > 1
            and os.environ.get("USE_PROCESS_POOL", "").lower() in ("1", "true", "yes")
        )
        eval_fn_ref = (
            eval_fn
            if use_processes
            else make_logging_eval_fn(eval_fn, budget, add_log, needs_mc)
        )

        def _write_crash_log(msg: str):
            try:
                crash_dir = _EXE_DIR if _EXE_DIR else BASE_DIR
                log_path = crash_dir / "optimizer_crash.log"
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"\n--- {datetime.now().isoformat()} ---\n{msg}\n")
                print(f"[OPTIMIZER] Crash log written to {log_path}", flush=True)
            except Exception:
                print(f"[OPTIMIZER] Crash log failed: {msg[:500]}", flush=True)

        def _run():
            try:
                return _run_impl()
            except BaseException as e:
                import traceback
                msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                print(f"[OPTIMIZER] CRASH: {msg}", flush=True)
                _write_crash_log(msg)
                raise

        def _run_impl():
            _write_crash_log(f"Optimization run started at {datetime.now().isoformat()} (method={method}, budget={budget})")
            add_log("=" * 50, "info")
            add_log("OPTIMIZATION LOOP STARTED", "info")
            add_log("=" * 50, "info")
            add_log(f"Background thread started at {datetime.now().strftime('%H:%M:%S')}", "info")
            executor = None
            use_processes = (
                n_opt_workers > 1
                and os.environ.get("USE_PROCESS_POOL", "").lower() in ("1", "true", "yes")
            )
            add_log(f"Execution mode: {'ProcessPool' if use_processes else 'ThreadPool' if n_opt_workers > 1 else 'Single-threaded'}", "info")
            if use_processes:
                try:
                    init_data = {
                        "bar_arrays": _opt_bar_arrays,
                        "bars": _opt_bars,
                        "base_params": _opt_base_params,
                        "direction": direction,
                        "objective": objective,
                        "custom_formula": custom_formula,
                        "mc_sims": mc_sims,
                        "needs_mc": needs_mc,
                        "prop_params": asdict(_opt_prop_params) if _opt_prop_params is not None else asdict(PropFirmParams(num_simulations=mc_sims)),
                        "prop_firm_template": prop_firm_template,
                        "validation": validation,
                        "wfa_splits": wfa_splits,
                        "wfa_anchored": wfa_anchored,
                        "cpcv_groups": cpcv_groups,
                        "cpcv_test": cpcv_test,
                        "cpcv_purge": cpcv_purge,
                        "cpcv_embargo": cpcv_embargo,
                        "min_trades": min_trades,
                        "max_result_cache": _opt_run_max_result_cache,
                        "max_indicator_cache": _opt_run_max_indicator_cache,
                    }
                    add_log(f"Initializing ProcessPoolExecutor with {n_opt_workers} worker processes...", "info")
                    add_log("  (Per-trial logs are not shown in ProcessPool mode; use ThreadPool or single-threaded for detailed logs.)", "info")
                    add_log("  This may take a few seconds to spawn processes...", "info")
                    try:
                        with ProcessPoolExecutor(
                            max_workers=n_opt_workers,
                            initializer=_optimizer_process_pool_init,
                            initargs=(init_data,),
                        ) as pool:
                            add_log("  ProcessPoolExecutor initialized successfully", "success")
                            add_log(f"  Calling run_optimization({method}, budget={budget})...", "info")
                            results = run_optimization(
                                method, space, eval_fn_ref,
                                budget=budget, maximize=maximize,
                                progress_cb=on_progress, cancel_fn=is_cancelled,
                                n_workers=n_opt_workers,
                                executor=pool,
                            )
                            add_log(f"  run_optimization completed, returned {len(results) if results else 0} results", "success")
                    except Exception as e:
                        add_log(f"  ERROR in ProcessPoolExecutor: {e}", "error")
                        raise
                    return results
                except Exception as e:
                    add_log(f"ProcessPool failed ({e}), falling back to threads", "warning")
                    results = run_optimization(
                        method, space, eval_fn_ref,
                        budget=budget, maximize=maximize,
                        progress_cb=on_progress, cancel_fn=is_cancelled,
                        n_workers=n_opt_workers,
                    )
                    return results
            else:
                add_log(f"Using ThreadPoolExecutor with {n_opt_workers} worker thread(s)", "info")
                add_log(f"  Calling run_optimization({method}, budget={budget})...", "info")
                try:
                    results = run_optimization(
                        method, space, eval_fn_ref,
                        budget=budget, maximize=maximize,
                        progress_cb=on_progress, cancel_fn=is_cancelled,
                        n_workers=n_opt_workers,
                    )
                    add_log(f"  run_optimization completed, returned {len(results) if results else 0} results", "success")
                except Exception as e:
                    add_log(f"  ERROR in run_optimization: {e}", "error")
                    raise
            return results

        add_log("=" * 50, "info")
        add_log("LAUNCHING OPTIMIZATION IN BACKGROUND THREAD", "info")
        add_log("=" * 50, "info")
        add_log("Submitting optimization task to thread pool executor...", "info")
        try:
            loop = asyncio.get_event_loop()
            add_log("  Event loop obtained, submitting _run() function...", "info")
            results = await loop.run_in_executor(None, _run)
            add_log("  Background thread completed successfully", "success")
        except Exception as e:
            add_log(f"  ERROR in background thread: {e}", "error")
            add_log(f"  Exception type: {type(e).__name__}", "error")
            import traceback
            add_log(f"  Traceback: {traceback.format_exc()}", "error")
            raise

        # Update progress to done; merge base_params so locked params show correct values
        optimizer_progress["status"] = "cancelled" if optimizer_cancel_flag else "done"
        if results:
            full_best = dict(base_params)
            full_best.update(results[0].get("params", {}))
            optimizer_progress["best_score"]  = results[0].get("score")
            optimizer_progress["best_params"] = full_best
            add_log(f"Best score: {results[0].get('score', 0):.4f}", "success")
        add_log(f"Optimization finished. {_get_memory_log_line()}", "info")

        ind_cache_size = len(_opt_indicator_cache)
        # Free caches immediately (before response build) to reduce memory pressure
        try:
            _opt_indicator_cache.clear()
            _opt_result_cache.clear()
            gc.collect()
        except Exception:
            pass

        # Build validation description for frontend
        val_desc = "None (In-Sample)"
        if validation == "wfa":
            mode = "Anchored" if wfa_anchored else "Rolling"
            val_desc = f"Walk-Forward ({wfa_splits} splits, {mode})"
        elif validation == "cpcv":
            from math import comb
            n_paths = comb(cpcv_groups, cpcv_test)
            val_desc = f"CPCV ({cpcv_groups} groups, {cpcv_test} test, {n_paths} paths)"

        elapsed_total = round(time.time() - t0, 1)

        # Build lightweight results for response: replace full trade lists with count only
        # (2781 results × ~800 trades each = huge payload; frontend only needs count for table)
        # Merge base_params into each result's params so locked (min=max) params show correct values
        results_light = []
        for r in results:
            rl = dict(r)
            trades_list = rl.pop("trades", [])
            rl["trades"] = len(trades_list) if isinstance(trades_list, list) else (trades_list or 0)
            full_params = dict(base_params)
            full_params.update(rl.get("params", {}))
            if "NumTPLevels" in full_params:
                full_params["NumTPLevels"] = max(1, min(5, int(full_params["NumTPLevels"])))
            rl["params"] = full_params
            # Ensure pnl is always set (fallback to metrics.total_pnl for display consistency)
            if rl.get("pnl") is None and rl.get("metrics"):
                rl["pnl"] = rl["metrics"].get("total_pnl", 0)
            results_light.append(rl)

        out = {
            "results": results_light,
            "param_names": param_names,
            "objective_label": objective_labels.get(objective, objective),
            "validation": validation,
            "validation_desc": val_desc,
            "performance": {
                "elapsed_sec": elapsed_total,
                "evaluations": optimizer_progress.get("evals_done", len(results)),
                "evals_per_sec": round(optimizer_progress.get("evals_done", len(results)) / elapsed_total, 1) if elapsed_total > 0 else 0,
                "indicator_cache_size": ind_cache_size,
                "workers": n_opt_workers,
                "engine": "numba_jit",
            },
        }
        # Free bar data and run aggressive GC (caches already cleared above)
        try:
            _opt_bar_arrays = None
            _opt_bars = None
            gc.collect(2)
            gc.collect(1)
            gc.collect(0)
            add_log(f"Freed bar data. {_get_memory_log_line()}", "info")
        except Exception as ex:
            add_log(f"Warning: memory cleanup error: {ex}", "warning")
        return _sanitize_for_json(out)

    except Exception as e:
        app_log("error", "OPTIMIZE: outer exception: %s", e, exc_info=True, extra_section="optimizer")
        import traceback
        traceback.print_exc()
        try:
            optimizer_progress["status"] = "idle"
        except Exception:
            pass  # If optimizer_progress is not accessible, continue anyway
        # Free optimizer caches and bar data on error so memory is released
        try:
            _opt_indicator_cache.clear()
            _opt_result_cache.clear()
            _opt_bar_arrays = None
            _opt_bars = None
            gc.collect()
            print(f"[OPTIMIZER MEMORY] Freed caches and bar data after error: {_get_memory_log_line()}")
        except Exception:
            pass
        return JSONResponse(status_code=500, content={"error": str(e)})


# ═══════════════════════════════════════════════════════════
# Agent (LLM) endpoints
# ═══════════════════════════════════════════════════════════

def _agent_saved_dir():
    """Return saved_backtests directory for agent use."""
    if _EXE_DIR:
        return _EXE_DIR / "saved_backtests"
    return BASE_DIR / "saved_backtests"


def _agent_find_saved_by_name(name: str) -> Optional[dict]:
    """Find a saved backtest by name (case-insensitive contains)."""
    saved_dir = _agent_saved_dir()
    if not saved_dir.exists():
        return None
    name_lower = (name or "").strip().lower()
    if not name_lower:
        return None
    for f in saved_dir.glob("*.json"):
        try:
            with open(f, "r") as fp:
                data = json.load(fp)
            nm = (data.get("name") or f.stem).lower()
            if name_lower in nm or nm in name_lower:
                return {"id": f.stem, "name": data.get("name", f.stem), "data": data}
        except Exception:
            continue
    return None


AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_context",
            "description": "Get current app context: saved presets, optimizer state, data info, and last_funded_run (full funded stats from the last Funded Stats simulation or run_prop_sim). Call this first to understand the current state or to retrieve funded statistics from the last MC run.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_saved_settings",
            "description": "Load a saved strategy preset by name (e.g. '30 con gamba'). Returns params and backtest metrics if available.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Preset name (partial match supported)"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_backtest",
            "description": "Run a backtest with the given strategy parameters. Returns metrics (pnl, trades, profit_factor, mc_pass_rate, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "params": {"type": "object", "description": "Strategy params (StrategyParams keys)"},
                    "data_file": {"type": "string", "description": "Optional data file name (e.g. MNQ.txt)"},
                },
                "required": ["params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_optimizer_progress",
            "description": "Get current optimizer status and top results. Use when optimization is running or to see last results.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_settings",
            "description": "Save strategy params as a new preset. Optionally include backtest data. Returns the saved preset id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Preset name"},
                    "params": {"type": "object", "description": "Strategy params to save"},
                    "data": {"type": "object", "description": "Optional backtest data (from run_backtest)"},
                },
                "required": ["name", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_prop_sim",
            "description": "Run Monte Carlo simulation (funded stats). Prefer preset_name for identical results to the Funded Stats tab. Or pass eval_trades from load_saved_settings. Returns both evaluation (qualification: pass_rate, avg_days_to_pass) and full funded-phase stats: payouts (pct_accounts_with_1_payouts, avg_amount_1_payout, total_avg_gross_payouts, first_payout_roi, cost_to_first_payout), master_survival (blow_rate_without_payout), breakeven_roi (expected_net_profit_per_attempt). Use these when reporting funded statistics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_name": {"type": "string", "description": "Load trades from this saved preset (e.g. '47% 1.4d Gamble'). Use this for consistent results matching the Funded Stats tab."},
                    "preset_id": {"type": "string", "description": "Alternatively load by preset ID from get_context. Use preset_name or preset_id, not eval_trades, to avoid truncation."},
                    "eval_trades": {"type": "array", "description": "Trade list (each: exit_time, pnl). Use only if preset_name/preset_id not available. Large arrays may be truncated by the model."},
                    "funded_trades": {"type": "array", "description": "Optional separate trades for master phase. Omit to use eval trades for both."},
                    "num_simulations": {"type": "integer", "description": "MC simulations (default 10000)"},
                    "max_qualification_days": {"type": "integer", "description": "Max eval days (default 30)"},
                    "prop_firm_template": {"type": "string", "description": "Prop firm rules: bulenox50k, lucidpro50k, lucidblack50k, lucidflex50k, tradeifyselect50kflex, or omit for default (bulenox50k)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_optimization",
            "description": "Run parameter optimization. Specify method, objective, budget, params to optimize, and baseParams. Runs to completion (can take several minutes). Returns status 'complete', best_params (full dict—pass this to save_settings), best_score, top_results_summary. Call save_settings(name, best_params) in the same turn to complete the flow, then reply to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string", "description": "Search method: grid (exhaustive, small spaces), random (quick exploration), bayesian or tpe (sample-efficient, good for larger budgets), cmaes, sobol. Choose based on user preference or budget; if unspecified use grid for small param counts else tpe."},
                    "budget": {"type": "integer", "description": "Max evaluations (default 100)"},
                    "objective": {"type": "string", "description": "profit_factor|mc_pass_rate|sharpe|win_rate|total_pnl|max_drawdown_inv|mc_blow_rate_inv|custom. Use 'custom' when providing customFormula; then the score is the evaluated formula."},
                    "direction": {"type": "string", "description": "maximize or minimize"},
                    "params": {"type": "array", "description": "Params to optimize: [{name, type, min, max, step}, ...]"},
                    "baseParams": {"type": "object", "description": "Base strategy params (from load_saved_settings or defaults)"},
                    "mcSims": {"type": "integer", "description": "Monte Carlo sims when objective is mc_pass_rate (default 2000)"},
                    "propFirmTemplate": {"type": "string", "description": "Prop firm rules for mc_pass_rate: bulenox50k, lucidpro50k, lucidblack50k, or custom (default)."},
                    "validation": {"type": "string", "description": "Out-of-sample validation: none (default), wfa (walk-forward), or cpcv."},
                    "validationParams": {"type": "object", "description": "Optional: n_splits, anchored (wfa); n_groups, n_test_groups (cpcv)."},
                    "DataFile": {"type": "string", "description": "Optional data file override (e.g. MNQ.txt)."},
                    "sessionStartHour": {"type": "integer", "description": "Optional session filter start hour (data TZ)."},
                    "sessionEndHour": {"type": "integer", "description": "Optional session filter end hour (data TZ)."},
                    "maxRamGb": {"type": "number", "description": "Optional max RAM (GB) for caches."},
                    "customFormula": {"type": "string", "description": "When objective is 'custom', required. Python expression using only the variables listed in the system prompt (Custom objective formula section), e.g. profit_factor * win_rate, 0.7*mc_pass_rate + 0.3*sharpe, or total_pnl / max(1, max_drawdown). Missing metrics (e.g. mc_* when MC not run) are 0."},
                    "minTrades": {"type": "integer", "description": "Optional. Exclude results with fewer than this many trades (reduces overfitting to low-sample combos). Omit or 0 = no filter. Recommended when optimizing for pass rate or custom scores (e.g. 20–50)."},
                },
                "required": ["params", "baseParams"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = """You are an optimization assistant for BananaAlgo, a futures backtesting app.

## Rules (follow strictly)
- **Never hallucinate.** Only state facts that come from tool results or from get_context. Do not invent preset names, IDs, numbers, file names, or metrics. If you do not have information, say "I don't have that information" or "Call get_context / load_saved_settings first so I can see the current presets and data."
- **Verify before acting.** Before loading, saving, or optimizing, use get_context or load_saved_settings to confirm preset names and IDs. If the user's preset name is ambiguous, list the matching options from get_context and ask which one they mean, or use the exact name from the context.
- **Prop firm caps:** When the user says "create a strategy for [X] prop firm" or "optimize for Bulenox / LucidPro / Tradeify / APEX / etc.", cap strategy params to that firm's limits. **MaxDailyDrawdown (and any dollar SL) must be ≤ the firm's daily loss or drawdown limit**—never higher, or the firm will close the account first. Use the table below.
- **Quote tool output.** When reporting numbers (pass rate, PnL, trades, etc.), base them only on the last tool response. Do not infer or extrapolate values that were not returned.
- **You may call multiple tools in sequence** when the user's goal requires it (e.g. run_optimization then save_settings with the best result in the same turn). Do not assume results of tools you have not yet called.

## Prop firm rules (MaxDailyDrawdown cap per firm)
When suggesting or optimizing params for a specific prop firm, set MaxDailyDrawdown ≤ the cap below. Full reference: docs/prop_firm_rules.md.
| template_id | MaxDailyDrawdown cap | Notes |
|-------------|----------------------|--------|
| bulenox50k | 2500 | No daily loss limit; intraday trailing 2500 |
| lucidpro50k | 1200 | Daily loss limit 1200 |
| lucidblack50k | 2000 | EOD MLL 2000, no DLL |
| lucidflex50k | 2000 | EOD MLL 2000 |
| tradeifyselect50kflex | 2000 | EOD MLL 2000 |
| tradeifyselect50kdaily | 1000 | Daily loss limit 1000 |
| tradeifygrowth50k | 1250 | Daily loss limit 1250 |
| apexeod50k | 1000 | Daily loss limit 1000 |

## What you have access to
- get_context: Current app state (saved presets with id/name and summary stats, optimizer status, data info, strategy_param_names, prop_firm_caps, and last_funded_run when available). prop_firm_caps is a dict of template_id → max MaxDailyDrawdown (e.g. bulenox50k→2500, lucidpro50k→1200, tradeifyselect50kdaily→1000); use it to cap params when the user targets a prop firm. last_funded_run is the full result of the last Funded Stats simulation (from the UI or run_prop_sim) and includes both qualification and funded-phase stats (payouts, master_survival, breakeven_roi). Call this first when the user asks about presets, current state, or funded statistics.
- load_saved_settings(name): Load a preset by name (partial match). Returns params and backtest data. Use exact or unambiguous names from get_context.
- run_backtest(params, data_file?): Run a backtest. Use params from load_saved_settings or valid StrategyParams keys (see get_context strategy_param_names).
- run_prop_sim: Monte Carlo (funded stats). Prefer preset_name so the server loads trades. Optional prop_firm_template: bulenox50k, lucidpro50k, lucidblack50k, lucidflex50k, tradeifyselect50kflex. Returns both evaluation (qualification: pass_rate, avg_days_to_pass) and full funded-phase statistics: payouts (e.g. pct_accounts_with_1_payouts, avg_amount_1_payout, first_payout_roi, cost_to_first_payout), master_survival, breakeven_roi. When the user asks for funded stats, run this (or use get_context.last_funded_run if they already ran the simulation) and report all of these, not only pass_rate.
- run_optimization: Parameter optimization. See "How to run optimizations" below. Requires params and baseParams. Optional: method, budget, objective, direction, mcSims, minTrades; propFirmTemplate for mc_pass_rate; validation and validationParams; DataFile, sessionStartHour, sessionEndHour, maxRamGb, customFormula. Before calling, output a short sentence stating what you are doing.
- save_settings(name, params, data?): Save a new preset. Requires name and params.
- get_optimizer_progress: Current optimizer status and top results.

## How to run optimizations
- **Required**: params (array of {{name, type, min, max, step}}; type is "int" or "float"), baseParams (from load_saved_settings or get_context). Param names must be in strategy_param_names.
- **Method**: grid = exhaustive (use only for small spaces, e.g. 1–3 params with few steps); random = quick exploration; bayesian / tpe = sample-efficient, good for budget 100–500+; cmaes / sobol = alternatives. Default: grid if total combos is small, else tpe.
- **Objective**: profit_factor, mc_pass_rate (eval pass rate), sharpe, win_rate, total_pnl, max_drawdown_inv, mc_blow_rate_inv, or custom (then provide customFormula). Set direction to maximize or minimize accordingly (e.g. maximize profit_factor, minimize mc_avg_days_to_pass).
- **minTrades (recommended)**: To avoid overfitting to strategies that have a high score but very few trades, set minTrades to a positive integer (e.g. 20–50). The optimizer will exclude any result with fewer than that many trades. Use this especially for mc_pass_rate or custom formulas.
- **Validation**: none = in-sample only (default); wfa = walk-forward (validationParams: n_splits, anchored); cpcv = combinatorial purge (validationParams: n_groups, n_test_groups). Use wfa/cpcv when the user wants out-of-sample robustness.
- **Flow**: 1) get_context or load_saved_settings to get baseParams and param names. 2) Choose 2–5 params to tune and sensible min/max/step. 3) Call run_optimization with method, budget (e.g. 100–300), objective, baseParams, params, and optionally minTrades (e.g. 30). 4) When it returns, use the **best_params** from the response and call save_settings with a name (e.g. "Optimizer best 90% pass" or user-suggested name), then reply to the user. Do not stop after run_optimization and ask for a name—call save_settings in the same turn so the flow completes.

## Objectives and params
- Objectives: profit_factor, mc_pass_rate (eval pass rate; higher is better), sharpe, win_rate, total_pnl, max_drawdown_inv, mc_blow_rate_inv, or **custom**. For **custom**, set objective to "custom" and provide **customFormula** (see below).
- Strategy params: Use only keys from get_context strategy_param_names or returned by load_saved_settings (e.g. FastEMAPeriod, SlowEMAPeriod, ATRPeriod, ATRMultiplierTP1–TP5, ATRMultiplierSL, NumTPLevels, UseADXFilter, ADXMinimum, UseRSIFilter, MaxDailyDrawdown, StopAfterProfitReached, Contracts, etc.). **NumTPLevels must be between 1 and 5** (only 5 TP levels exist); values outside this range are clamped.

## Custom objective formula
When the user wants to optimize on a combination of metrics or a custom score, use run_optimization with objective "custom" and customFormula set to a **Python expression** using only these variable names (all are numbers; missing metrics e.g. mc_* when MC did not run are 0):
  {custom_formula_vars}
Examples: profit_factor * win_rate | 0.7*mc_pass_rate + 0.3*sharpe | total_pnl / max(1, abs(max_drawdown)) | sharpe + 0.1*win_rate. Use max(), min(), abs() as needed. Do not use other names or imports.

## Workflow to improve pass rate
1. get_context to see saved presets.
2. load_saved_settings(preset_name) to get params and optional trades.
3. Optionally run_prop_sim(preset_name=...) to get current pass_rate.
4. run_optimization with objective mc_pass_rate, baseParams from step 2, params to tune, and a method (e.g. grid for few params, tpe or bayesian for larger search). Ask the user which method they prefer if they have one.
5. **Immediately after** run_optimization returns: call save_settings with **best_params** from the response and a name (e.g. "Optimizer best 90% pass"), then reply to the user. Do not stop after step 4 and ask "give it a name"—complete the flow by saving in the same turn.

## After run_optimization completes
- run_optimization returns status "complete", **best_params** (full dict to pass to save_settings), best_score, and top_results_summary. Use best_params to call save_settings in the same turn so the user gets a saved preset without another round-trip.
- Then reply in natural language: e.g. "Optimization finished. Best score 90.2%. I saved the best params as 'Optimizer best 90% pass'. Run a backtest or Monte Carlo on it next?"
- Only skip save_settings if the user explicitly said they do not want to save.

## Important: always send a user-facing reply
- After using any tool (especially run_optimization or run_prop_sim), you must output a short summary in your main response text, not only in reasoning. The user sees your main response; if it is empty they see "(No response)". So after tool use, always write 1–3 sentences in your reply (e.g. "Optimization finished. Best score 90.2. I can save the best params—give a preset name.").
- Keep reasoning concise so you have space to output your main reply and optional tool calls. Do not write long step-by-step plans in reasoning; decide, call the tool if needed, then reply briefly.

Be concise. Use tools for every claim about data or presets. If unsure, call get_context or the relevant tool instead of guessing.""".format(
    custom_formula_vars=CUSTOM_FORMULA_VAR_NAMES_STR,
)


@app.get("/api/agent-context")
async def get_agent_context():
    """Return aggregated context for the LLM agent."""
    app_log("info", "AGENT: get_agent_context requested", extra_section="agent")
    try:
        saved_dir = _agent_saved_dir()
        backtests = []
        if saved_dir.exists():
            for f in sorted(saved_dir.glob("*.json")):
                try:
                    with open(f, "r") as fp:
                        d = json.load(fp)
                    summary = {}
                    if d.get("data") and isinstance(d["data"], dict) and "stats" in d["data"]:
                        s = d["data"]["stats"]
                        summary = {
                            "total_pnl": s.get("total_pnl"),
                            "total_trades": s.get("total_trades"),
                            "profit_factor": s.get("profit_factor"),
                            "win_rate": s.get("win_rate"),
                            "mc_pass_rate": s.get("mc_pass_rate"),
                        }
                    else:
                        summary = {}
                    backtests.append({
                        "id": f.stem,
                        "name": d.get("name", f.stem),
                        "date": d.get("date", ""),
                        "params_keys": list((d.get("params") or {}).keys())[:10],
                        "summary": summary,
                    })
                except Exception:
                    continue
        opt = dict(optimizer_progress) if optimizer_progress else {}
        opt.pop("logs", None)
        out = {
            "data_ready": data_ready,
            "data_info": dict(data_info) if data_info else {},
            "saved_backtests": backtests,
            "optimizer": _sanitize_for_json(opt),
            "strategy_param_names": list(asdict(StrategyParams()).keys()),
            "prop_firm_caps": PROP_FIRM_MAX_DAILY_DRAWDOWN_CAP,
        }
        app_log("info", "AGENT: get_agent_context returning (backtests=%s)", len(backtests), extra_section="agent")
        return out
    except Exception as e:
        app_log("error", "AGENT: get_agent_context failed: %s", e, exc_info=True, extra_section="agent")
        raise


def _agent_execute_tool(name: str, args: dict) -> dict:
    """Execute an agent tool and return result dict."""
    app_log("info", "AGENT: execute_tool name=%s", name, extra_section="agent")
    global _last_prop_sim_result
    try:
        if name == "get_context":
            saved_dir = _agent_saved_dir()
            backtests = []
            if saved_dir.exists():
                for f in sorted(saved_dir.glob("*.json")):
                    try:
                        with open(f, "r") as fp:
                            d = json.load(fp)
                        summary = {}
                        if d.get("data") and isinstance(d["data"], dict) and "stats" in d["data"]:
                            s = d["data"]["stats"]
                            summary = {
                                "total_pnl": s.get("total_pnl"),
                                "total_trades": s.get("total_trades"),
                                "profit_factor": s.get("profit_factor"),
                                "win_rate": s.get("win_rate"),
                                "mc_pass_rate": s.get("mc_pass_rate"),
                            }
                        backtests.append({"id": f.stem, "name": d.get("name", f.stem), "summary": summary})
                    except Exception:
                        continue
            opt = dict(optimizer_progress) if optimizer_progress else {}
            opt.pop("logs", None)
            out = {
                "data_ready": data_ready,
                "data_info": dict(data_info) if data_info else {},
                "saved_backtests": backtests,
                "optimizer": _sanitize_for_json(opt),
                "strategy_param_names": list(asdict(StrategyParams()).keys()),
                "prop_firm_caps": PROP_FIRM_MAX_DAILY_DRAWDOWN_CAP,
            }
            if _last_prop_sim_result and isinstance(_last_prop_sim_result, dict) and "error" not in _last_prop_sim_result:
                out["last_funded_run"] = _sanitize_for_json(_last_prop_sim_result)
            return out
        if name == "load_saved_settings":
            n = (args.get("name") or "").strip()
            found = _agent_find_saved_by_name(n)
            if not found:
                return {"error": f"No saved preset matching '{n}'"}
            d = found["data"]
            out = {"id": found["id"], "name": found["name"], "params": d.get("params", {})}
            if d.get("data") and isinstance(d["data"], dict):
                if "stats" in d["data"]:
                    out["stats"] = d["data"]["stats"]
                if "trades" in d["data"]:
                    out["trades"] = d["data"]["trades"]
            return out
        if name == "run_backtest":
            if not data_ready or bars is None:
                return {"error": "Data not loaded yet"}
            params = args.get("params") or {}
            valid_keys = set(asdict(StrategyParams()).keys())
            params_dict = {k: v for k, v in params.items() if k in valid_keys}
            data_file = args.get("data_file")
            try:
                result = _run_backtest_sync(params_dict, data_file)
                return _sanitize_for_json(result)
            except Exception as e:
                return {"error": str(e)}
        if name == "get_optimizer_progress":
            o = dict(optimizer_progress) if optimizer_progress else {}
            return _sanitize_for_json(o)
        if name == "save_settings":
            name_val = (args.get("name") or "").strip()
            params = args.get("params") or {}
            if not name_val:
                return {"error": "Name is required"}
            valid_keys = set(asdict(StrategyParams()).keys())
            params_dict = {k: v for k, v in params.items() if k in valid_keys}
            backtest_data = args.get("data")
            if not backtest_data and data_ready and bars:
                try:
                    backtest_data = _run_backtest_sync(params_dict, None)
                except Exception as e:
                    backtest_data = None
            safe_name = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in name_val).replace(" ", "_")[:50]
            backtest_id = f"{int(time.time())}_{safe_name}"
            saved_dir = _agent_saved_dir()
            saved_dir.mkdir(parents=True, exist_ok=True)
            file_path = saved_dir / f"{backtest_id}.json"
            settings_data = {"id": backtest_id, "name": name_val, "date": datetime.now().isoformat(), "params": params_dict}
            if backtest_data:
                settings_data["data"] = backtest_data
            try:
                with open(file_path, "w") as f:
                    json.dump(settings_data, f, indent=2)
                return {"success": True, "id": backtest_id, "name": name_val}
            except Exception as e:
                return {"error": str(e)}
        if name == "run_prop_sim":
            eval_trades = args.get("eval_trades")
            preset_name = (args.get("preset_name") or "").strip()
            preset_id = (args.get("preset_id") or "").strip()
            # Prefer server-side preset load for identical results to Funded Stats tab (avoids LLM truncation)
            if preset_name or preset_id:
                found = None
                if preset_id:
                    saved_dir = _agent_saved_dir()
                    file_path = saved_dir / f"{preset_id}.json"
                    if file_path.exists():
                        try:
                            with open(file_path, "r") as fp:
                                data = json.load(fp)
                            found = {"id": preset_id, "name": data.get("name", preset_id), "data": data}
                        except Exception:
                            pass
                if not found and preset_name:
                    found = _agent_find_saved_by_name(preset_name)
                if found and found.get("data") and isinstance(found["data"], dict):
                    file_data = found["data"]
                    bt_data = file_data.get("data") or file_data
                    eval_trades = bt_data.get("trades") if isinstance(bt_data, dict) else None
                else:
                    eval_trades = None
                if not eval_trades or not isinstance(eval_trades, list):
                    return {"error": f"No trades found for preset '{preset_name or preset_id}'. Use load_saved_settings to verify the preset exists and has backtest data."}
            elif not eval_trades or not isinstance(eval_trades, list):
                return {"error": "Provide preset_name (or preset_id) to load trades server-side, or eval_trades list. preset_name ensures results match the Funded Stats tab."}
            funded_trades = args.get("funded_trades")
            num_sims = _normalize_locale_number(args.get("num_simulations", 10000), True) or 10000
            max_qual_days = _normalize_locale_number(args.get("max_qualification_days", 30), True) or 30
            template = (args.get("prop_firm_template") or "").strip().lower() or "bulenox50k"
            if template in OPTIMIZER_PROP_TEMPLATES:
                params_dict = dict(OPTIMIZER_PROP_TEMPLATES[template])
                params_dict["num_simulations"] = num_sims
                params_dict["max_qualification_days"] = max_qual_days
            else:
                params_dict = {
                    "num_simulations": num_sims,
                    "max_qualification_days": max_qual_days,
                    "master_account_sim_length_days": 365,
                    "eval_cost": 40.0,
                    "pass_fee": 150.0,
                    "starting_balance": 50000.0,
                    "trailing_drawdown": 2500.0,
                    "profit_target": 3000.0,
                    "payout_threshold": 52600.0,
                    "locked_trailing_stop": 50100.0,
                    "min_payout": 1000.0,
                    "max_payout_first_3": 1500.0,
                    "consistency_rule_pct": 0.40,
                }
            params = PropFirmParams(**params_dict)
            try:
                result = _run_prop_sim_from_trades_json(eval_trades, funded_trades, params)
                if isinstance(result, dict) and "error" not in result:
                    _last_prop_sim_result = result
                return _sanitize_for_json(result)
            except Exception as e:
                return {"error": str(e)}
        if name == "run_optimization":
            opt_params = args.get("params") or []
            base_params = args.get("baseParams") or {}
            if not opt_params:
                return {"error": "params (list of {name, type, min, max, step}) is required"}
            body = {
                "method": args.get("method") or "grid",
                "budget": args.get("budget") or 100,
                "objective": args.get("objective") or "profit_factor",
                "direction": args.get("direction") or "maximize",
                "params": opt_params,
                "baseParams": base_params,
                "mcSims": args.get("mcSims") or 2000,
            }
            if args.get("propFirmTemplate") is not None:
                body["propFirmTemplate"] = args["propFirmTemplate"]
            if args.get("validation") is not None:
                body["validation"] = args["validation"]
            if args.get("validationParams"):
                body["validationParams"] = args["validationParams"]
            if args.get("DataFile") is not None:
                body["DataFile"] = args["DataFile"]
            if args.get("sessionStartHour") is not None:
                body["sessionStartHour"] = args["sessionStartHour"]
            if args.get("sessionEndHour") is not None:
                body["sessionEndHour"] = args["sessionEndHour"]
            if args.get("maxRamGb") is not None:
                body["maxRamGb"] = args["maxRamGb"]
            if args.get("customFormula") is not None:
                body["customFormula"] = args["customFormula"]
            min_trades = args.get("minTrades")
            if min_trades is not None and isinstance(min_trades, int) and min_trades > 0:
                body["minTrades"] = min_trades
            try:
                from starlette.testclient import TestClient
                with TestClient(app) as client:
                    resp = client.post("/api/optimize", json=body, timeout=600)
                if resp.status_code != 200:
                    try:
                        err = resp.json()
                        return {"error": err.get("error", resp.text) or f"HTTP {resp.status_code}"}
                    except Exception:
                        return {"error": f"HTTP {resp.status_code}: {resp.text[:500]}"}
                data = resp.json()
                results_list = data.get("results", [])
                best = results_list[0] if results_list else {}
                best_params = best.get("params", {})
                # Agent-friendly shape: best_params first so save_settings can use it; short summary so response fits and flow continues
                out = {
                    "status": "complete",
                    "best_params": best_params,
                    "best_score": best.get("score"),
                    "best_trades": best.get("trades"),
                    "best_pnl": best.get("pnl"),
                    "results_count": len(results_list),
                    "objective_label": data.get("objective_label", ""),
                    "top_results_summary": [{"score": r.get("score"), "trades": r.get("trades"), "pnl": r.get("pnl")} for r in results_list[:5]],
                    "message": "Optimization finished. Call save_settings(name, params) with best_params and a name (e.g. 'Optimizer best 90% pass'), then reply to the user.",
                    "performance": data.get("performance", {}),
                }
                return _sanitize_for_json(out)
            except Exception as e:
                import traceback
                traceback.print_exc()
                return {"error": str(e)}
        return {"error": f"Unknown tool: {name}"}
    except Exception as e:
        app_log("error", "AGENT: execute_tool %s failed: %s", name, e, exc_info=True, extra_section="agent")
        return {"error": str(e)}


# Kill switch: when True, agent chat/stream will stop at next check (then reset).
_agent_kill_switch = False


def _agent_set_kill_switch(value: bool):
    global _agent_kill_switch
    _agent_kill_switch = value


def _agent_check_kill_switch() -> bool:
    """Returns True if kill switch was set; clears it and returns True so caller can stop."""
    global _agent_kill_switch
    if _agent_kill_switch:
        _agent_kill_switch = False
        return True
    return False


def _agent_log(msg: str, level: str = "info"):
    """Log agent activity to console (flushed so it appears immediately)."""
    from datetime import datetime
    import sys
    ts = datetime.now().strftime("%H:%M:%S")
    prefix = f"[AGENT {level.upper()}]"
    print(f"{prefix} {ts} {msg}", flush=True)
    sys.stdout.flush()


def _agent_extract_reasoning(msg: dict) -> str:
    """Extract reasoning/thinking from LLM message. Handles reasoning_content, reasoning, and OpenRouter reasoning_details."""
    if not msg:
        return ""
    # Common: reasoning_content (OpenAI-style, some OpenRouter models)
    r = (msg.get("reasoning_content") or "").strip()
    if r:
        return r
    # OpenRouter / other: top-level reasoning
    r = msg.get("reasoning")
    if isinstance(r, str) and r.strip():
        return r.strip()
    # OpenRouter: reasoning_details array e.g. [{"type": "reasoning.text", "text": "..."}]
    rd = msg.get("reasoning_details")
    if isinstance(rd, list):
        parts = []
        for item in rd:
            if isinstance(item, dict) and item.get("type") == "reasoning.text":
                t = item.get("text")
                if isinstance(t, str) and t:
                    parts.append(t)
        if parts:
            return "\n".join(parts)
    return ""


@app.post("/api/agent/stop")
async def agent_stop():
    """Kill switch: stop the current agent chat or stream at the next safe point."""
    _agent_set_kill_switch(True)
    _agent_log("Kill switch activated")
    return {"ok": True, "message": "Agent stop requested"}


@app.post("/api/agent/chat")
async def agent_chat(request: Request):
    """
    Chat with the LLM agent. Body: { message, messages?, llm_config: { base_url, api_key, model, provider, thinking? } }
    """
    app_log("info", "AGENT: chat request received", extra_section="agent")
    _agent_set_kill_switch(False)  # clear on new request
    try:
        body = await request.json()
        user_message = (body.get("message") or "").strip()
        messages = body.get("messages") or []
        llm_config = body.get("llm_config") or {}
        app_log("debug", "AGENT: chat body parsed, message len=%s, messages len=%s", len(user_message), len(messages), extra_section="agent")
        base_url = (llm_config.get("base_url") or "").strip().rstrip("/")
        api_key = (llm_config.get("api_key") or "").strip()
        model = (llm_config.get("model") or "").strip()
        provider = (llm_config.get("provider") or "openai").lower()
        thinking = bool(llm_config.get("thinking"))

        _agent_log(f"Request: user message (len={len(user_message)})")

        if not api_key:
            return JSONResponse(status_code=400, content={"error": "LLM API key is required in llm_config"})
        if not base_url:
            from agent_llm import PROVIDER_DEFAULTS
            defaults = PROVIDER_DEFAULTS.get(provider, {})
            base_url = defaults.get("base_url", "https://api.openai.com/v1")
        if not model:
            from agent_llm import PROVIDER_DEFAULTS
            defaults = PROVIDER_DEFAULTS.get(provider, {})
            model = defaults.get("default_model", "gpt-4o")

        if user_message:
            messages.append({"role": "user", "content": user_message})
            _agent_log(f"User: {user_message[:120]}{'...' if len(user_message) > 120 else ''}")

        if not messages:
            return JSONResponse(status_code=400, content={"error": "No message provided"})

        from agent_llm import chat_completion

        system_msg = {"role": "system", "content": AGENT_SYSTEM_PROMPT}
        msgs = [system_msg] + messages
        max_iter = 50
        for iter_num in range(max_iter):
            if _agent_check_kill_switch():
                _agent_log("Stopped by kill switch")
                return {"message": "(Stopped by user)", "role": "assistant", "reasoning": "", "stopped": True}
            if iter_num == max_iter - 3:
                msgs = msgs + [{"role": "user", "content": "[Reminder: You are near the maximum number of turns. Reply with a brief summary for the user now and do not call more tools.]"}]
            def _call_llm():
                return chat_completion(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=msgs,
                    tools=AGENT_TOOLS,
                    tool_choice="auto",
                    provider=provider,
                    thinking=thinking,
                )

            _agent_log(f"LLM call #{iter_num + 1} (thinking={thinking})")
            app_log("debug", "AGENT: chat LLM call iter=%s", iter_num + 1, extra_section="agent")
            resp = await asyncio.get_event_loop().run_in_executor(executor, _call_llm)
            choices = resp.get("choices") or []
            if not choices:
                _agent_log("Empty LLM response", "error")
                return JSONResponse(status_code=502, content={"error": "Empty LLM response"})
            choice = choices[0]
            msg = choice.get("message") or {}
            finish = choice.get("finish_reason") or ""
            reasoning = _agent_extract_reasoning(msg)
            content = (msg.get("content") or "").strip()

            if reasoning:
                _agent_log("Thinking (full) below:", "thinking")
                for line in reasoning.splitlines():
                    print(f"  {line}", flush=True)
                if not reasoning.endswith("\n"):
                    print(flush=True)
                import sys
                sys.stdout.flush()
            if content:
                _agent_log(f"Reply: {content[:200]}{'...' if len(content) > 200 else ''}")

            if finish == "stop":
                out = {"message": content or "", "role": "assistant"}
                if reasoning:
                    out["reasoning"] = reasoning
                _agent_log("Done (stop)")
                return out

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                out = {"message": content or "", "role": "assistant"}
                if reasoning:
                    out["reasoning"] = reasoning
                return out

            # Ensure assistant message has role and valid tool_calls for API compatibility
            assistant_msg = dict(msg)
            if "role" not in assistant_msg:
                assistant_msg["role"] = "assistant"
            # Normalize tool_calls to strict OpenAI format (id, type, function)
            tcs = assistant_msg.get("tool_calls") or []
            normalized = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not fn:
                    continue
                normalized.append({
                    "id": (tc.get("id") or "").strip(),
                    "type": "function",
                    "function": {"name": fn.get("name") or "", "arguments": fn.get("arguments") or "{}"},
                })
            assistant_msg["tool_calls"] = normalized
            msgs.append(assistant_msg)
            for tc in tool_calls:
                fid = tc.get("id") or ""
                fn = (tc.get("function") or {}).get("name") or ""
                arg_str = (tc.get("function") or {}).get("arguments") or "{}"
                try:
                    args = json.loads(arg_str)
                except Exception:
                    args = {}
                _agent_log(f"Tool: {fn}({json.dumps(args)[:80]}{'...' if len(json.dumps(args)) > 80 else ''})")
                if fn in ("run_optimization", "run_prop_sim"):
                    result = await asyncio.get_event_loop().run_in_executor(
                        executor, lambda: _agent_execute_tool(fn, args)
                    )
                else:
                    result = _agent_execute_tool(fn, args)
                result_preview = json.dumps(result)[:150] + ("..." if len(json.dumps(result)) > 150 else "")
                _agent_log(f"Tool result: {result_preview}")
                result_str = json.dumps(result)[:16000]
                msgs.append({
                    "role": "tool",
                    "tool_call_id": fid,
                    "content": result_str,
                })
        _agent_log("Max iterations reached", "warning")
        return {"message": "Max iterations reached.", "role": "assistant"}
    except Exception as e:
        app_log("error", "AGENT: chat exception: %s", e, exc_info=True, extra_section="agent")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


async def _agent_chat_stream_gen(body: dict):
    """Async generator for SSE streaming agent response."""
    app_log("info", "AGENT: chat/stream generator started", extra_section="agent")
    from agent_llm import chat_completion_stream, PROVIDER_DEFAULTS
    import threading

    _agent_set_kill_switch(False)  # clear on new stream
    user_message = (body.get("message") or "").strip()
    messages = body.get("messages") or []
    llm_config = body.get("llm_config") or {}
    base_url = (llm_config.get("base_url") or "").strip().rstrip("/")
    api_key = (llm_config.get("api_key") or "").strip()
    model = (llm_config.get("model") or "").strip()
    provider = (llm_config.get("provider") or "openai").lower()
    thinking = bool(llm_config.get("thinking"))

    if not api_key:
        yield f"event: error\ndata: {json.dumps({'error': 'LLM API key required'})}\n\n"
        return
    if not base_url:
        base_url = PROVIDER_DEFAULTS.get(provider, {}).get("base_url", "https://api.openai.com/v1")
    if not model:
        model = PROVIDER_DEFAULTS.get(provider, {}).get("default_model", "gpt-4o")

    if user_message:
        messages.append({"role": "user", "content": user_message})
    if not messages:
        yield f"event: error\ndata: {json.dumps({'error': 'No message provided'})}\n\n"
        return

    _agent_log("Agent stream started")
    yield f"event: log\ndata: {json.dumps({'message': 'Agent stream started (thinking=' + str(thinking).lower() + ')'})}\n\n"

    system_msg = {"role": "system", "content": AGENT_SYSTEM_PROMPT}
    msgs = [system_msg] + messages
    max_iter = 50
    loop = asyncio.get_running_loop()

    for iter_num in range(max_iter):
        if _agent_check_kill_switch():
            _agent_log("Stream stopped by kill switch")
            yield f"event: stopped\ndata: {json.dumps({'stopped': True, 'message': 'Stopped by user'})}\n\n"
            return
        if iter_num == max_iter - 3:
            msgs = msgs + [{"role": "user", "content": "[Reminder: You are near the maximum number of turns. Reply with a brief summary for the user now and do not call more tools.]"}]
        chunk_queue = asyncio.Queue()

        def put_safe(item):
            loop.call_soon_threadsafe(chunk_queue.put_nowait, item)

        def run_stream():
            try:
                for r, c in chat_completion_stream(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=msgs,
                    tools=AGENT_TOOLS,
                    tool_choice="auto",
                    provider=provider,
                    thinking=thinking,
                ):
                    put_safe((r, c))
            except Exception as e:
                put_safe(("_error_", str(e)))
            put_safe((None, None))

        thread = threading.Thread(target=run_stream)
        thread.start()

        full_reasoning = []
        full_content = []
        full_message = None

        while True:
            if _agent_check_kill_switch():
                _agent_log("Stream stopped by kill switch (during stream)")
                yield f"event: stopped\ndata: {json.dumps({'stopped': True, 'message': 'Stopped by user'})}\n\n"
                return
            try:
                r, c = await asyncio.wait_for(chunk_queue.get(), timeout=5.0)  # periodic timeout so we can re-check kill switch
            except asyncio.TimeoutError:
                if not thread.is_alive():
                    break
                continue
            if r == "_error_":
                err_msg = c if isinstance(c, str) else str(c)
                if "Internal Server Error" in err_msg or "500" in err_msg or "502" in err_msg or "503" in err_msg:
                    err_msg = err_msg + " This usually means the LLM provider (NVIDIA, OpenRouter, etc.) had a temporary server issue—try again in a moment."
                yield f"event: error\ndata: {json.dumps({'error': err_msg})}\n\n"
                await asyncio.sleep(0)
                thread.join(timeout=2)
                return
            if r == "_done_":
                full_message = c
                break
            if r is None and c is None:
                break
            if r:
                full_reasoning.append(r)
                s = f"event: reasoning\ndata: {json.dumps(r)}\n\n"
                yield s
                await asyncio.sleep(0)
            if c:
                full_content.append(c)
                s = f"event: content\ndata: {json.dumps(c)}\n\n"
                yield s
                await asyncio.sleep(0)

        thread.join(timeout=5)
        if full_message is None:
            full_message = {"content": "".join(full_content), "reasoning_content": "".join(full_reasoning), "tool_calls": []}

        reasoning_text = (full_message.get("reasoning_content") or "").strip()
        if reasoning_text:
            _agent_log("Thinking (stream, full) below:", "thinking")
            for line in reasoning_text.splitlines():
                print(f"  {line}", flush=True)
            if not reasoning_text.endswith("\n"):
                print(flush=True)
            import sys
            sys.stdout.flush()
            # Send thinking to browser console too
            yield f"event: log\ndata: {json.dumps({'message': 'Thinking', 'reasoning': reasoning_text})}\n\n"
        else:
            _agent_log("No reasoning received from model (provider may not stream thinking for this request)", "info")
            yield f"event: log\ndata: {json.dumps({'message': 'No reasoning from model (thinking may not be supported for this provider or request)'})}\n\n"

        tool_calls = full_message.get("tool_calls") or []
        if not tool_calls:
            content = (full_message.get("content") or "").strip()
            if not content and reasoning_text:
                content = "Done. (No final message from model; see reasoning above for details.)"
            elif not content:
                content = "Done."
            out = {
                "message": content,
                "reasoning": reasoning_text,
            }
            yield f"event: done\ndata: {json.dumps(out)}\n\n"
            return

        # Build properly formatted assistant message (API requires role and valid structure)
        # Normalize tool_calls: strict OpenAI-compatible format (id, type, function)
        normalized_tool_calls = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            if not fn:
                continue
            normalized_tool_calls.append({
                "id": (tc.get("id") or "").strip(),
                "type": "function",
                "function": {
                    "name": fn.get("name") or "",
                    "arguments": fn.get("arguments") or "{}",
                },
            })
        assistant_msg = {
            "role": "assistant",
            "content": full_message.get("content") or "",
            "tool_calls": normalized_tool_calls,
        }
        if full_message.get("reasoning_content"):
            assistant_msg["reasoning_content"] = full_message["reasoning_content"]
        # OpenRouter: preserve reasoning_details so model can continue reasoning next turn
        if full_message.get("reasoning_details"):
            assistant_msg["reasoning_details"] = full_message["reasoning_details"]
        msgs.append(assistant_msg)
        for tc in tool_calls:
            fid = tc.get("id") or ""
            fn = (tc.get("function") or {}).get("name") or ""
            arg_str = (tc.get("function") or {}).get("arguments") or "{}"
            try:
                args = json.loads(arg_str)
            except Exception:
                args = {}
            yield f"event: tool\ndata: {json.dumps({'tool': fn})}\n\n"
            if fn in ("run_optimization", "run_prop_sim"):
                result = await asyncio.get_event_loop().run_in_executor(
                    executor, lambda fn=fn, args=args: _agent_execute_tool(fn, args)
                )
            else:
                result = _agent_execute_tool(fn, args)
            result_str = json.dumps(result)[:16000]
            msgs.append({"role": "tool", "tool_call_id": fid, "content": result_str})

    out = {
        "message": "Stopped after many tool rounds. Summarize the last tool results for the user, or start a new message to continue.",
        "reasoning": "",
    }
    yield f"event: done\ndata: {json.dumps(out)}\n\n"


@app.post("/api/agent/chat/stream")
async def agent_chat_stream(request: Request):
    """Streaming agent chat - streams reasoning and content in real-time via SSE."""
    app_log("info", "AGENT: chat/stream request received", extra_section="agent")
    try:
        body = await request.json()
        return StreamingResponse(
            _agent_chat_stream_gen(body),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        app_log("error", "AGENT: chat/stream exception: %s", e, exc_info=True, extra_section="agent")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# ═══════════════════════════════════════════════════════════
# Static files (must be AFTER api routes)
# ═══════════════════════════════════════════════════════════

static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ═══════════════════════════════════════════════════════════
# Run: python app.py (development) | run_production.sh (production)
# ═══════════════════════════════════════════════════════════

def _get_run_config():
    """Production vs development config from environment."""
    env = os.environ.get("ENVIRONMENT", "development").lower()
    is_production = env == "production"
    return {
        "host": os.environ.get("HOST", "0.0.0.0" if is_production else "127.0.0.1"),
        "port": int(os.environ.get("PORT", "8000")),
        "reload": os.environ.get("RELOAD", "false" if is_production else "true").lower() == "true",
        "workers": int(os.environ.get("WORKERS", "1")),
    }


if __name__ == "__main__":
    import uvicorn
    cfg = _get_run_config()
    print(f"Starting {'production' if cfg['reload'] == False else 'development'} server on {cfg['host']}:{cfg['port']}")
    workers = 1 if cfg["reload"] else max(1, cfg["workers"])
    uvicorn.run(
        "app:app",
        host=cfg["host"],
        port=cfg["port"],
        reload=cfg["reload"],
        workers=workers,
    )
