"""
BananaAlgo — Web Application
FastAPI backend serving backtest API + static dashboard.
"""
import os
import sys

# ── When frozen (PyInstaller exe), add CUDA bin to DLL search path before numba loads nvvm.dll ──
def _setup_cuda_dll_path_if_frozen():
    if not getattr(sys, "frozen", False) or sys.platform != "win32":
        return
    if not hasattr(os, "add_dll_directory"):
        return
    candidates = []
    cuda_path_env = os.environ.get("CUDA_PATH", "").strip()
    cuda_root = cuda_path_env or "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"
    if os.path.isdir(cuda_root):
        bin_dir = os.path.join(cuda_root, "bin")
        if os.path.isfile(os.path.join(bin_dir, "nvvm.dll")):
            candidates.append(bin_dir)
        else:
            try:
                vers = sorted(os.listdir(cuda_root), reverse=True)
                for v in vers:
                    b = os.path.join(cuda_root, v, "bin")
                    if os.path.isfile(os.path.join(b, "nvvm.dll")):
                        candidates.append(b)
                        break
            except OSError:
                pass
    for part in os.environ.get("PATH", "").split(os.pathsep):
        d = os.path.abspath(part)
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "nvvm.dll")):
            candidates.append(d)
            break
    for d in candidates:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass


if getattr(sys, "frozen", False):
    _setup_cuda_dll_path_if_frozen()

# ── Load environment variables from .env file if it exists ──
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, skip

# ── Auto-disable CUDA simulator mode if enabled (must be before numba imports) ──
if os.environ.get('NUMBA_ENABLE_CUDASIM') == '1':
    print("WARNING: NUMBA_ENABLE_CUDASIM=1 detected. Disabling simulator mode to use real GPU...")
    os.environ.pop('NUMBA_ENABLE_CUDASIM', None)
    print("  Simulator mode disabled. Real GPU will be used.")

import time
import asyncio
import gc
import math
import json
import statistics as _stat
import numpy as np
from bisect import bisect_left
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Import backtester engine ──
from backtester import (
    StrategyParams, Bar, Indicators, load_data, compute_indicators,
    BananaBacktester,
)

# ── Import Monte Carlo simulation ──
from monte_carlo_prop import (
    PropFirmParams, run_monte_carlo_from_daily_pnl, SimulationResults,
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
    is_gpu_available, get_gpu_info, run_gpu_batch_backtest,
)

# ── Import VIX data for optimizer VIX-adaptation ──
from vix_data import (
    load_vix_for_date_range,
    compute_vix_stratified_metrics,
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


def _data_search_dirs():
    """Return list of directories to search for data files (in order of precedence)."""
    if _EXE_DIR:
        return [BASE_DIR / "data", DATA_DIR, _EXE_DIR]
    return [DATA_DIR, BASE_DIR]


def _discover_data_files():
    """Find all .txt bar-export candidates in data search dirs. Returns list of Path, sorted by name (first = default)."""
    seen = set()
    out = []
    for d in _data_search_dirs():
        if not d.exists():
            continue
        for f in sorted(d.glob("*.txt")):
            if f.name.lower() in _DATA_FILE_EXCLUDE:
                continue
            if f.name not in seen:
                seen.add(f.name)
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
            search_dirs = _data_search_dirs()
            error_msg = (
                "CRITICAL ERROR: No data file found.\n\n"
                "Put one or more bar export .txt files (e.g. NT Bar Export format) in a 'data' folder.\n"
                f"Searched: {[str(d) for d in search_dirs]}\n\n"
                "Excluded: README.txt, requirements.txt"
            )
            print(error_msg)
            if _EXE_DIR and sys.platform == 'win32':
                try:
                    import ctypes
                    ctypes.windll.user32.MessageBoxW(0, error_msg, "BananaAlgo - Data File Missing", 0x10)  # MB_ICONERROR
                except:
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
            
            # Warmup Monte Carlo Numba (JIT compile for MC objectives)
            try:
                from monte_carlo_numba import run_monte_carlo_fast
                _ = run_monte_carlo_fast(
                    {"2024-01-01": 100.0}, 100, 30, 365, 50000, 2500, 3000,
                    52600, 50100, 1000, 1500, 0.4, 40, 150
                )
                print("  Monte Carlo Numba warmup done")
            except Exception:
                pass
            
            # Check GPU status
            try:
                gpu_info = get_gpu_info()
                if gpu_info.get("available") and gpu_info.get("compatible"):
                    mem_gb = gpu_info.get('total_memory_mb', 0) // 1024
                    print(f"  GPU: {gpu_info.get('device_name')} ({mem_gb} GB VRAM)")
                elif gpu_info.get("compatibility_reason"):
                    print(f"  GPU: {gpu_info.get('compatibility_reason')}")
            except:
                pass  # GPU check failed, continue anyway
        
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
    """Binary search for bar index closest to target datetime."""
    lo, hi = 0, len(bars) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if bars[mid].dt < target_dt:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ═══════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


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
    return FileResponse(str(BASE_DIR / "static" / "stats.html"))


@app.get("/funded")
async def funded_page():
    return FileResponse(str(BASE_DIR / "static" / "funded.html"))


@app.get("/guide")
async def guide_page():
    return FileResponse(str(BASE_DIR / "static" / "guide.html"))


@app.get("/community")
async def community_page():
    return FileResponse(str(BASE_DIR / "static" / "community.html"))


@app.get("/downloads")
async def downloads_page():
    return FileResponse(str(BASE_DIR / "static" / "downloads.html"))


# Download links — change these URLs in the backend to point to your algo/data-loader files
DOWNLOAD_LINKS = [
    {"name": "BananaAlgo Algorithm", "description": "The complete NinjaTrader trading algorithm (BananaAlgoV1.1.6.0). Import this into NinjaTrader to run the strategy live or for additional backtesting.", "url": "https://www.dropbox.com/scl/fi/zcuxtovbtfped2buebq07/BananaAlgoV1.1.6.0.zip?rlkey=ep9na2kyvyn3kntdiczhtmswq&st=su7ttpi9&dl=1"},
    {"name": "ExportBars.cs", "description": "NinjaScript strategy to export bar data from NinjaTrader in the exact format BananaAlgo expects. See the Data Loading Guide for instructions.", "url": "https://www.dropbox.com/scl/fi/bche6vdlz6w0xd4ekocyq/ExportBars.zip?rlkey=mk9ucatz4ric76sp3pwdz9wc5&st=rb1yugj1&dl=1"},
]


@app.get("/api/download-links")
async def get_download_links():
    """Return download links for the algo and data loader. Configure URLs in DOWNLOAD_LINKS."""
    return DOWNLOAD_LINKS


@app.get("/settings")
async def settings_page():
    return FileResponse(str(BASE_DIR / "static" / "settings.html"))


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
    # Wait for data to be ready if still loading
    if data_loading and not data_ready:
        # Wait up to 60 seconds for data to load
        for _ in range(600):
            await asyncio.sleep(0.1)
            if data_ready or not data_loading:
                break
        if not data_ready:
            return JSONResponse(status_code=503, content={"error": "Data is still loading. Please wait..."})
    
    if bars is None:
        return JSONResponse(status_code=503, content={"error": "Data not loaded yet. Please wait..."})
    """Run a backtest with the given parameters."""
    body = await request.json()

    # Extract data file (if provided)
    data_file = body.get("DataFile", None)
    
    # Filter to valid StrategyParams keys
    valid_keys = set(asdict(StrategyParams()).keys())
    params_dict = {}
    for k, v in body.items():
        if k in valid_keys:
            params_dict[k] = v

    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(executor, _run_backtest_sync, params_dict, data_file)
        return result
    except Exception as e:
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

    # Build fill markers
    fill_markers = []
    for f in t.fills:
        if f.time:
            fill_markers.append({
                "time": f.time.strftime("%Y-%m-%d %H:%M:%S"),
                "price": round(f.price, 2),
                "reason": f.reason,
                "pnl": round(f.pnl, 2),
                "tp_level": f.tp_level,
            })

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
                backtests.append({
                    "id": file.stem,
                    "name": data.get("name", file.stem),
                    "date": data.get("date", ""),
                    "filename": file.name,
                })
        except Exception as e:
            print(f"[GET SAVED BACKTESTS] Error reading {file}: {e}")
    
    # Sort by date (newest first)
    backtests.sort(key=lambda x: x.get("date", ""), reverse=True)
    print(f"[GET SAVED BACKTESTS] Returning {len(backtests)} saved backtests")
    return {"backtests": backtests}


@app.get("/api/saved-backtest/{backtest_id}")
async def get_saved_backtest(backtest_id: str):
    """Load a saved backtest by ID."""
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
        
        # Check if it already has backtest data
        if data.get("data") and isinstance(data.get("data"), dict):
            # Already has data, return it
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
        
        print(f"[SAVE SETTINGS] Name: {name}")
        print(f"[SAVE SETTINGS] Params keys: {list(params.keys()) if params else 'None'}")
        print(f"[SAVE SETTINGS] Has backtest data: {backtest_data is not None}")
        
        # If no backtest data, run backtest so every saved file has data
        if not backtest_data:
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
        
        # Always include backtest data (we ran it above if missing)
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

def _get_supabase_client():
    """Return Supabase client if configured, else None."""
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = os.environ.get("SUPABASE_ANON_KEY", "").strip()
    if not url or not key:
        return None
    try:
        from supabase import create_client
        return create_client(url, key)
    except Exception:
        return None


@app.get("/api/community/status")
async def get_community_status():
    """Return whether community (Supabase) is configured."""
    client = _get_supabase_client()
    return {"configured": client is not None}


@app.get("/api/community/presets")
async def get_community_presets():
    """List shared presets from Supabase (newest first)."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY."}
        )
    try:
        r = client.table("community_presets").select("id,name,description,author_name,created_at").order("created_at", desc=True).limit(100).execute()
        items = []
        for row in (r.data or []):
            items.append({
                "id": row.get("id"),
                "name": row.get("name", ""),
                "description": row.get("description") or "",
                "author_name": row.get("author_name") or "Anonymous",
                "created_at": row.get("created_at", ""),
            })
        return {"presets": items}
    except Exception as e:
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
        }
    except Exception as e:
        print(f"[Community] Error fetching preset: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/community/presets")
async def post_community_preset(request: Request):
    """Share a preset to the community (Supabase)."""
    client = _get_supabase_client()
    if not client:
        return JSONResponse(
            status_code=503,
            content={"error": "Community sharing not configured. Set SUPABASE_URL and SUPABASE_ANON_KEY."}
        )
    try:
        body = await request.json()
        name = (body.get("name") or "").strip() or "Unnamed preset"
        description = (body.get("description") or "").strip()
        author_name = (body.get("author_name") or "").strip() or "Anonymous"
        params = body.get("params", {})
        if not params:
            return JSONResponse(status_code=400, content={"error": "No params provided"})
        row = {
            "name": name[:200],
            "description": description[:1000] if description else None,
            "author_name": author_name[:100] if author_name else "Anonymous",
            "params": params,
        }
        r = client.table("community_presets").insert(row).execute()
        rows = r.data or []
        if not rows:
            return JSONResponse(status_code=500, content={"error": "Failed to insert preset"})
        return {"success": True, "id": rows[0].get("id")}
    except Exception as e:
        print(f"[Community] Error posting preset: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})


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
    body = await request.json()
    
    # Get eval trades (for qualification phase)
    # Also accept "trades" as fallback for backward compatibility
    eval_trades = body.get("eval_trades", None) or body.get("trades", None)
    # Get funded trades (for master account phase) — optional, defaults to eval trades
    funded_trades = body.get("funded_trades", None)
    
    if (eval_trades is None or len(eval_trades) == 0):
        return JSONResponse(
            status_code=400,
            content={"error": "No eval trade data provided. Run a backtest first or load a saved one."}
        )
    
    # Extract parameters with defaults
    params_dict = {
        "num_simulations": body.get("num_simulations", 10000),
        "max_qualification_days": body.get("max_qualification_days", 30),
        "master_account_sim_length_days": body.get("master_account_sim_length_days", 365),
        "eval_cost": body.get("eval_cost", 40.0),
        "pass_fee": body.get("pass_fee", 150.0),
        "starting_balance": body.get("starting_balance", 50000.0),
        "trailing_drawdown": body.get("trailing_drawdown", 2500.0),
        "profit_target": body.get("profit_target", 3000.0),
        "payout_threshold": body.get("payout_threshold", 52600.0),
        "locked_trailing_stop": body.get("locked_trailing_stop", 50100.0),
        "min_payout": body.get("min_payout", 1000.0),
        "max_payout_first_3": body.get("max_payout_first_3", 1500.0),
        "consistency_rule_pct": body.get("consistency_rule_pct", 0.40),
        "max_simulation_days": body.get("max_simulation_days"),
    }
    
    params = PropFirmParams(**params_dict)
    
    # Run simulation in thread pool (CPU-intensive)
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            executor,
            _run_prop_sim_from_trades_json,
            eval_trades,
            funded_trades,
            params
        )
        return result
    except Exception as e:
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

    # Load data file if specified, otherwise use global bars
    test_bars = bars
    if data_file:
        # Try data directory first, then fallback to base directory
        data_path = DATA_DIR / data_file
        if not data_path.exists():
            if _EXE_DIR:
                data_path = _EXE_DIR / data_file  # Check next to executable in bundle mode
            else:
                data_path = BASE_DIR / data_file  # Check base dir in source mode
        if not data_path.exists():
            raise ValueError(f"Data file not found: {data_file}")
        print(f"Loading data from {data_file}...")
        test_bars = load_data(str(data_path))
        if not test_bars:
            raise ValueError(f"Failed to load data from {data_file}")
        print(f"  Loaded {len(test_bars):,} bars from {data_file}")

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

    # ── Trade list ──
    trade_list = []
    for i, t in enumerate(trades):
        dur_min = 0
        if t.entry_time and t.exit_time:
            dur_min = round((t.exit_time - t.entry_time).total_seconds() / 60, 1)
        trade_list.append({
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
        })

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
    }

    return {
        "stats": stats,
        "equity_curve": equity,
        "drawdown_curve": dd_curve,
        "monthly_pnl": monthly,
        "monthly_trades": monthly_trades,
        "yearly_pnl": yearly,
        "trades": trade_list,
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

    # Minimal trade list — only PnL + exit_time (for scoring / validation splits)
    trade_list = []
    for t in trades:
        trade_list.append({
            "pnl": round(t.total_pnl, 2),
            "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M") if t.exit_time else "",
        })

    return {"stats": stats, "trades": trade_list}


def _aggregate_trades_json_to_daily_pnl(trades_json: list) -> dict:
    """Convert JSON trade list to daily PnL dict.
    
    Each trade has: { exit_time: "YYYY-MM-DD HH:MM", pnl: float, ... }
    Returns: Dict[str, float] mapping date (YYYY-MM-DD) to total PnL
    """
    from collections import defaultdict
    daily_pnl = defaultdict(float)
    for trade in trades_json:
        exit_time = trade.get("exit_time", "")
        pnl = trade.get("pnl", 0.0)
        if exit_time and pnl is not None:
            date_str = exit_time[:10]  # "YYYY-MM-DD HH:MM" → "YYYY-MM-DD"
            daily_pnl[date_str] += pnl
    return dict(daily_pnl)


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
    
    # Build daily PnL for eval phase
    eval_daily_pnl = _aggregate_trades_json_to_daily_pnl(eval_trades_json)
    if not eval_daily_pnl:
        return {"error": "No valid eval trade data to simulate from."}
    
    # Build daily PnL for funded phase (if different trades provided)
    funded_daily_pnl = None
    if funded_trades_json and len(funded_trades_json) > 0:
        funded_daily_pnl = _aggregate_trades_json_to_daily_pnl(funded_trades_json)
        if not funded_daily_pnl:
            funded_daily_pnl = None  # Fall back to eval trades
    
    # Run simulation with separate eval/funded PnL
    results = run_monte_carlo_from_daily_pnl(eval_daily_pnl, params, funded_daily_pnl)
    elapsed = time.time() - t0
    
    # Metadata so UI can confirm which data was used for each phase
    funded_same_as_eval = funded_daily_pnl is None
    output = {
        "qualification": results.qualification,
        "eval_curves": results.eval_curves,
        "breakeven_roi": results.breakeven_roi,
        "master_survival": results.master_survival,
        "payouts": results.payouts,
        "payout_smoothness": results.payout_smoothness,
        "success_stories": results.success_stories,
        "simulation_time_sec": round(elapsed, 2),
        "num_simulations": params.num_simulations,
        "eval_trade_count": len(eval_trades_json),
        "funded_trade_count": len(funded_trades_json) if funded_trades_json else len(eval_trades_json),
        "funded_same_as_eval": funded_same_as_eval,
    }
    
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
_opt_vix_by_date = {}        # date_int -> VIX value (for VIX filter + analysis)
_opt_vix_array = None        # Pre-computed VIX array (same length as bars, for performance)
_opt_base_params = {}        # Base parameter dict
_opt_direction = "maximize"
_opt_objective = ""
_opt_custom_formula = None
_opt_mc_sims = 2000
_opt_needs_mc = False
_opt_validation = "none"
_opt_wfa_splits = 5
_opt_wfa_anchored = True
_opt_cpcv_groups = 6
_opt_cpcv_test = 2
_opt_cpcv_purge = 0.01
_opt_cpcv_embargo = 0.01

# Caches (reset per optimization run)
_opt_indicator_cache = {}    # ind_key → (Indicators, ind_arrays)
_opt_result_cache = {}       # combo_key → result dict

# MC logging: reasons we've already printed this run (avoid spam)
_mc_logged_reasons = set()

# Memory safeguards: cap caches so long runs don't exhaust RAM (e.g. old CPU fallback or huge grids)
MAX_RESULT_CACHE_SIZE = 30_000   # result dicts hold trades/stats; evict oldest when over (lowered to reduce memory on low-RAM PCs)
MAX_INDICATOR_CACHE_SIZE = 1_000  # each entry = full indicator arrays over bars; evict oldest when over
LARGE_RUN_WARNING_THRESHOLD = 50_000  # warn when budget/grid exceeds this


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
    "mc_avg_first_payout": 0.0, "mc_total_avg_gross": 0.0, "mc_total_avg_net": 0.0,
    "mc_survival_rate": 0.0, "mc_drawdown_lock_rate": 0.0, "mc_blow_rate_inv": 0.0,
    "mc_blow_rate": 0.0, "mc_roi": 0.0, "mc_cost_efficiency": 0.0,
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
    """Evict oldest result cache entries to stay under MAX_RESULT_CACHE_SIZE (memory safeguard)."""
    while len(_opt_result_cache) > MAX_RESULT_CACHE_SIZE:
        first_key = next(iter(_opt_result_cache))
        del _opt_result_cache[first_key]


def _trim_indicator_cache_if_needed():
    """Evict oldest indicator cache entries to stay under MAX_INDICATOR_CACHE_SIZE (memory safeguard)."""
    while len(_opt_indicator_cache) > MAX_INDICATOR_CACHE_SIZE:
        first_key = next(iter(_opt_indicator_cache))
        del _opt_indicator_cache[first_key]


def _optimizer_process_pool_init(init_data):
    """Initialize worker process with optimizer state (for ProcessPoolExecutor)."""
    global _opt_bar_arrays, _opt_bars, _opt_vix_by_date, _opt_vix_array, _opt_base_params
    global _opt_direction, _opt_objective, _opt_custom_formula
    global _opt_mc_sims, _opt_needs_mc, _opt_validation
    global _opt_wfa_splits, _opt_wfa_anchored
    global _opt_cpcv_groups, _opt_cpcv_test, _opt_cpcv_purge, _opt_cpcv_embargo
    global _opt_indicator_cache, _opt_result_cache
    _opt_bar_arrays = init_data.get("bar_arrays")
    _opt_bars = init_data.get("bars")
    _opt_vix_by_date = init_data.get("vix_by_date", {})
    _opt_vix_array = init_data.get("vix_array")  # Pre-computed VIX array
    _opt_base_params = init_data.get("base_params", {})
    _opt_direction = init_data.get("direction", "maximize")
    _opt_objective = init_data.get("objective", "")
    _opt_custom_formula = init_data.get("custom_formula")
    _opt_mc_sims = init_data.get("mc_sims", 2000)
    _opt_needs_mc = init_data.get("needs_mc", False)
    _opt_validation = init_data.get("validation", "none")
    _opt_wfa_splits = init_data.get("wfa_splits", 5)
    _opt_wfa_anchored = init_data.get("wfa_anchored", True)
    _opt_cpcv_groups = init_data.get("cpcv_groups", 6)
    _opt_cpcv_test = init_data.get("cpcv_test", 2)
    _opt_cpcv_purge = init_data.get("cpcv_purge", 0.01)
    _opt_cpcv_embargo = init_data.get("cpcv_embargo", 0.01)
    _opt_indicator_cache.clear()
    _opt_result_cache.clear()


def create_gpu_batch_evaluator(space, progress_cb, cancel_fn):
    """
    Create a GPU batch evaluator that batches multiple parameter combinations
    and evaluates them on GPU in parallel.
    
    This wrapper intercepts individual evaluate_combo calls, batches them,
    and processes them on GPU when the batch is full.
    """
    from numba import cuda
    batch = []
    batch_results = {}
    batch_lock = threading.Lock()  # protect batch/batch_results when n_workers > 1
    # Auto-size batch from VRAM: 2GB->2048, 4GB->4096, 8GB+->8192
    try:
        gpu_info = get_gpu_info()
        total_mb = gpu_info.get("total_memory_mb") or 0
        if total_mb >= 8192:
            BATCH_SIZE = 8192
        elif total_mb >= 4096:
            BATCH_SIZE = 4096
        elif total_mb >= 2048:
            BATCH_SIZE = 2048
        else:
            BATCH_SIZE = 1024
    except Exception:
        BATCH_SIZE = 2048
    
    # Process partial batches when we have at least this many (avoids 1-by-1 GPU launches)
    MIN_PARTIAL_BATCH = min(32, BATCH_SIZE)
    
    def gpu_batch_eval(combo_dict):
        nonlocal batch, batch_results
        
        combo_key = _get_combo_key(combo_dict)
        
        # Check cache first (no lock needed; cache is read-only for this key)
        if combo_key in _opt_result_cache:
            return _opt_result_cache[combo_key]
        
        with batch_lock:
            # Already processed in a previous batch
            if combo_key in batch_results:
                return batch_results[combo_key]
            
            # Add to batch
            batch.append((combo_key, combo_dict))
            
            # Decide whether to process this batch (hold lock only for this)
            to_process = None
            if len(batch) >= BATCH_SIZE or len(batch) >= MIN_PARTIAL_BATCH:
                to_process = list(batch)
                batch.clear()
            elif combo_key not in batch_results:
                # Partial batch: process now so we can return
                to_process = list(batch)
                batch.clear()
        
        if to_process:
            _process_batch_on_gpu(to_process, batch_results, progress_cb, cancel_fn)
        
        return batch_results[combo_key]
    
    # Cache device arrays (bar + ind) to avoid re-copying each batch
    gpu_bar_device = [None]  # mutable for closure
    gpu_ind_device_cache = {}

    def _process_batch_on_gpu(combos, results_dict, progress_cb, cancel_fn):
        """Process a batch of parameter combinations on GPU."""
        if not combos or (cancel_fn and cancel_fn()):
            return
        
        # Group by indicator key (same indicators can share computation)
        ind_groups = {}
        for combo_key, combo_dict in combos:
            test_params = dict(_opt_base_params)
            test_params.update(combo_dict)
            ind_key = _get_indicator_key(test_params)
            if ind_key not in ind_groups:
                ind_groups[ind_key] = []
            ind_groups[ind_key].append((combo_key, combo_dict))
        
        # Process each indicator group
        for ind_key, group_combos in ind_groups.items():
            # Get or compute indicators
            if ind_key in _opt_indicator_cache:
                ind, ind_arrays = _opt_indicator_cache[ind_key]
            else:
                test_params = dict(_opt_base_params)
                test_params.update(group_combos[0][1])
                sp = StrategyParams(**test_params)
                ind = compute_indicators(_opt_bars, sp)
                ind_arrays = indicators_to_arrays(ind)
                _opt_indicator_cache[ind_key] = (ind, ind_arrays)
                _trim_indicator_cache_if_needed()
            
            # Keep bar/ind resident on GPU (copy once, reuse)
            if gpu_bar_device[0] is None:
                bar_arr = _opt_bar_arrays
                gpu_bar_device[0] = {
                    'open': cuda.to_device(bar_arr['open']), 'high': cuda.to_device(bar_arr['high']),
                    'low': cuda.to_device(bar_arr['low']), 'close': cuda.to_device(bar_arr['close']),
                    'volume': cuda.to_device(bar_arr['volume']), 'hour': cuda.to_device(bar_arr['hour']),
                    'minute': cuda.to_device(bar_arr['minute']), 'second': cuda.to_device(bar_arr['second']),
                    'date_int': cuda.to_device(bar_arr['date_int']), 'session_id': cuda.to_device(bar_arr['session_id']),
                    'epoch': cuda.to_device(bar_arr['epoch']),
                }
            if ind_key not in gpu_ind_device_cache:
                gpu_ind_device_cache[ind_key] = {
                    'fast_ema': cuda.to_device(ind_arrays['fast_ema']), 'slow_ema': cuda.to_device(ind_arrays['slow_ema']),
                    'range_ema': cuda.to_device(ind_arrays['range_ema']), 'atr': cuda.to_device(ind_arrays['atr']),
                    'atr_smooth': cuda.to_device(ind_arrays['atr_smooth']), 'adx': cuda.to_device(ind_arrays['adx']),
                    'adx_smooth': cuda.to_device(ind_arrays['adx_smooth']), 'rsi': cuda.to_device(ind_arrays['rsi']),
                }
            d_bar = gpu_bar_device[0]
            d_ind = gpu_ind_device_cache[ind_key]
            
            # Convert combos to parameter arrays
            int_params_list = []
            float_params_list = []
            bool_params_list = []
            combo_keys_list = []
            min_bars_list = []
            
            for combo_key, combo_dict in group_combos:
                test_params = dict(_opt_base_params)
                test_params.update(combo_dict)
                sp = StrategyParams(**test_params)
                int_p, float_p, bool_p = params_to_arrays(sp)
                int_params_list.append(int_p)
                float_params_list.append(float_p)
                bool_params_list.append(bool_p)
                combo_keys_list.append(combo_key)
                
                lookbacks = [sp.FastEMAPeriod, sp.SlowEMAPeriod, sp.ATRPeriod,
                           sp.ATRSmoothPeriod, sp.RangeEMAPeriod, sp.ADXPeriod,
                           sp.ADXSmoothPeriod, 5]
                min_bars_list.append(max(lookbacks) + 10)
            
            # Convert to numpy arrays
            n_evals = len(int_params_list)
            int_batch_arr = np.array(int_params_list)
            float_batch_arr = np.array(float_params_list)
            bool_batch_arr = np.array(bool_params_list)
            min_bars_val = max(min_bars_list)
            
            # Run GPU batch backtest (bar/ind already on device)
            try:
                gpu_results = run_gpu_batch_backtest(
                    _opt_bar_arrays, ind_arrays,
                    int_batch_arr, float_batch_arr, bool_batch_arr,
                    min_bars_val, d_bar_arrays=d_bar, d_ind_arrays=d_ind
                )
                
                # Convert GPU results to evaluate_combo format
                for i, gpu_result in enumerate(gpu_results):
                    combo_key = combo_keys_list[i]
                    # Process result same way as evaluate_combo does
                    result = _process_gpu_result_to_eval_format(
                        gpu_result, group_combos[i][1]
                    )
                    results_dict[combo_key] = result
                    _opt_result_cache[combo_key] = result
                _trim_result_cache_if_needed()
                    
            except Exception as e:
                # Fallback to CPU for this batch
                err_str = str(e)
                print(f"GPU batch failed, using CPU: {e}")
                if "nvvm" in err_str.lower() or "dynlib" in err_str.lower() or "dll" in err_str.lower():
                    print("  → For GPU support: install NVIDIA CUDA Toolkit (https://developer.nvidia.com/cuda-downloads).")
                    if getattr(sys, "frozen", False):
                        print("  → If using the .exe: add CUDA's 'bin' folder to your PATH, or set CUDA_PATH to the CUDA install (e.g. C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6). Restart the app.")
                    else:
                        print("  → Ensure CUDA is on PATH. The app will continue on CPU.")
                for combo_key, combo_dict in group_combos:
                    result = evaluate_combo(combo_dict)
                    results_dict[combo_key] = result
        
        # Update progress
        if progress_cb:
            progress_cb(len(results_dict), len(results_dict))
    
    # Flush remaining batch when done (in chunks to avoid one huge GPU batch that can hang)
    def flush_batch():
        while True:
            with batch_lock:
                if not batch:
                    break
                chunk = batch[:BATCH_SIZE]
                del batch[:BATCH_SIZE]
            _process_batch_on_gpu(chunk, batch_results, progress_cb, cancel_fn)
    
    # Store flush function for later call
    gpu_batch_eval.flush = flush_batch
    
    return gpu_batch_eval


def _process_gpu_result_to_eval_format(gpu_result, combo_dict):
    """Convert GPU batch result to evaluate_combo format."""
    stats = gpu_result.get("stats", {})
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
    trade_pnls = [t["pnl"] for t in gpu_result.get("trades", [])]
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
    
    # MC simulation (if needed) - use fast Numba path when available
    global _mc_logged_reasons
    if _opt_needs_mc and bt_trades > 0:
        daily_pnl = _aggregate_trades_json_to_daily_pnl(gpu_result.get("trades", []))
        if not daily_pnl:
            if "daily_pnl_empty_gpu" not in _mc_logged_reasons:
                _mc_logged_reasons.add("daily_pnl_empty_gpu")
                print("[OPTIMIZER MC] GPU: MC skipped — daily_pnl empty (trades missing exit_time or pnl?)")
        else:
            from monte_carlo_prop import run_monte_carlo_from_daily_pnl_fast
            mc_r = run_monte_carlo_from_daily_pnl_fast(daily_pnl, PropFirmParams(num_simulations=_opt_mc_sims))
            if mc_r is None:
                mc_r = run_monte_carlo_from_daily_pnl(daily_pnl, PropFirmParams(num_simulations=_opt_mc_sims))
            if mc_r is None:
                if "mc_r_none_gpu" not in _mc_logged_reasons:
                    _mc_logged_reasons.add("mc_r_none_gpu")
                    print("[OPTIMIZER MC] GPU: MC failed — run_monte_carlo returned None (Numba unavailable or error)")
            else:
                q, p, m = mc_r.qualification, mc_r.payouts, mc_r.master_survival
                metrics.update({
                    "mc_pass_rate": q.get("pass_rate", 0),
                    "mc_avg_days_to_pass": q.get("avg_days_to_pass", 0),
                    "mc_pct_getting_payout": p.get("pct_accounts_with_1_payouts", 0),
                    "mc_avg_first_payout": p.get("avg_amount_1_payout", 0),
                    "mc_total_avg_gross": p.get("total_avg_gross_payouts", 0),
                    "mc_total_avg_net": p.get("total_avg_net_to_trader", 0),
                    "mc_survival_rate": m.get("survival_rate", 0),
                    "mc_drawdown_lock_rate": m.get("drawdown_lock_rate", 0),
                    "mc_blow_rate_inv": 100.0 - m.get("blow_rate_without_payout", 0),
                    "mc_roi": p.get("first_payout_roi", 0),
                    "mc_cost_efficiency": p.get("cost_to_first_payout", 9999),
                })
    elif _opt_needs_mc and bt_trades == 0:
        if "0_trades_gpu" not in _mc_logged_reasons:
            _mc_logged_reasons.add("0_trades_gpu")
            print("[OPTIMIZER MC] GPU: MC skipped — 0 trades (need at least 1 trade for Monte Carlo)")
    if _opt_needs_mc and "mc_pass_rate" not in metrics:
        metrics.update({k: 0.0 for k in CUSTOM_FORMULA_DEFAULT_NAMESPACE if k.startswith("mc_")})
    
    # Compute score (reuse logic from evaluate_combo)
    objective = _opt_objective
    direction = _opt_direction
    custom_formula = _opt_custom_formula
    validation = _opt_validation
    
    def _compute_in_sample_score(m):
        if objective == "custom" and custom_formula:
            try:
                ns = {"__builtins__": {}, "math": math, "min": min, "max": max, "abs": abs}
                ns.update(CUSTOM_FORMULA_DEFAULT_NAMESPACE)
                ns.update(m)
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
    
    trade_list = gpu_result.get("trades", [])
    val_info = {}
    
    if validation == "wfa" and len(trade_list) >= _opt_wfa_splits * 2:
        from optimizer import walk_forward_score
        score_key = objective
        if objective == "max_drawdown_inv":
            score_key = "max_drawdown"
        elif objective == "mc_blow_rate_inv":
            score_key = "mc_survival_rate"
        wfa_result = walk_forward_score(
            trade_list, n_splits=_opt_wfa_splits,
            anchored=_opt_wfa_anchored, score_key=score_key,
        )
        if objective == "custom" and custom_formula:
            from optimizer import compute_fold_metrics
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
        from optimizer import cpcv_score
        score_key = objective
        if objective == "max_drawdown_inv":
            score_key = "max_drawdown"
        elif objective == "mc_blow_rate_inv":
            score_key = "mc_survival_rate"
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
    
    final_result = {
        "score": round(score, 4) if isinstance(score, (float, int)) else score,
        "pnl": round(bt_pnl, 2),
        "trades": bt_trades,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        **val_info,
    }
    return final_result


def evaluate_combo(combo_dict):
    """Top-level evaluation function for one parameter combination.
    
    Uses the Numba-compiled kernel for speed, falls back to Python
    backtester if the kernel fails.
    
    This is a top-level function (not a closure) so it can be pickled
    for ProcessPoolExecutor.
    """
    global _opt_result_cache, _opt_indicator_cache, _opt_vix_by_date, _opt_vix_array

    # Fast path: exact duplicate detection
    combo_key = _get_combo_key(combo_dict)
    if combo_key in _opt_result_cache:
        return _opt_result_cache[combo_key]

    test_params = dict(_opt_base_params)
    test_params.update(combo_dict)

    sp = StrategyParams(**test_params)

    try:
        # ── Indicator caching ──
        ind_key = _get_indicator_key(test_params)
        if ind_key in _opt_indicator_cache:
            ind, ind_arrays = _opt_indicator_cache[ind_key]
        else:
            ind = compute_indicators(_opt_bars, sp)
            ind_arrays = indicators_to_arrays(ind)
            _opt_indicator_cache[ind_key] = (ind, ind_arrays)
            _trim_indicator_cache_if_needed()

        # ── Convert params to Numba arrays ──
        int_p, float_p, bool_p = params_to_arrays(sp)

        # ── Compute min_bars ──
        lookbacks = [sp.FastEMAPeriod, sp.SlowEMAPeriod, sp.ATRPeriod,
                     sp.ATRSmoothPeriod, sp.RangeEMAPeriod, sp.ADXPeriod,
                     sp.ADXSmoothPeriod, 5]
        min_bars = max(lookbacks) + 10

        # ── Build bar_vix for VIX filter (when UseVIXFilter) ──
        # Use pre-computed array for performance (no per-evaluation overhead)
        bar_vix = None
        if sp.UseVIXFilter:
            if _opt_vix_array is not None:
                bar_vix = _opt_vix_array  # Reuse pre-computed array
            else:
                bar_vix = np.full(len(_opt_bar_arrays["open"]), np.nan, dtype=np.float64)

        # ── Run Numba kernel (VWAP computed inline) ──
        result = run_fast_backtest(
            _opt_bar_arrays, ind_arrays,
            int_p, float_p, bool_p, min_bars,
            bar_vix=bar_vix,
        )
    except Exception:
        # Fallback to Python backtester
        try:
            if ind_key not in _opt_indicator_cache:
                ind = compute_indicators(_opt_bars, sp)
                _opt_indicator_cache[ind_key] = (ind, None)
                _trim_indicator_cache_if_needed()
            else:
                ind = _opt_indicator_cache[ind_key][0]
            bt = BananaBacktester(_opt_bars, ind, sp)
            bt.run(silent=True)
            result = _build_results_lite(bt)
        except Exception:
            bad = {"score": float('-inf') if _opt_direction == 'maximize' else float('inf'),
                   "pnl": 0, "trades": 0, "metrics": {}}
            _opt_result_cache[combo_key] = bad
            _trim_result_cache_if_needed()
            return bad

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

    # MC simulation (if needed) - use fast Numba path when available
    global _mc_logged_reasons
    if _opt_needs_mc and bt_trades > 0:
        daily_pnl = _aggregate_trades_json_to_daily_pnl(result.get("trades", []))
        if not daily_pnl:
            if "daily_pnl_empty_cpu" not in _mc_logged_reasons:
                _mc_logged_reasons.add("daily_pnl_empty_cpu")
                print("[OPTIMIZER MC] CPU: MC skipped — daily_pnl empty (trades missing exit_time or pnl?)")
        else:
            from monte_carlo_prop import run_monte_carlo_from_daily_pnl_fast
            mc_r = run_monte_carlo_from_daily_pnl_fast(daily_pnl, PropFirmParams(num_simulations=_opt_mc_sims))
            if mc_r is None:
                mc_r = run_monte_carlo_from_daily_pnl(daily_pnl, PropFirmParams(num_simulations=_opt_mc_sims))
            if mc_r is None:
                if "mc_r_none_cpu" not in _mc_logged_reasons:
                    _mc_logged_reasons.add("mc_r_none_cpu")
                    print("[OPTIMIZER MC] CPU: MC failed — run_monte_carlo returned None (Numba unavailable or error)")
            else:
                q = mc_r.qualification
                p = mc_r.payouts
                m = mc_r.master_survival
                metrics["mc_pass_rate"]         = q.get("pass_rate", 0)
                metrics["mc_avg_days_to_pass"]  = q.get("avg_days_to_pass", 0)
                metrics["mc_blow_rate"]         = q.get("blow_rate", 0)
                metrics["mc_pct_getting_payout"] = p.get("pct_accounts_with_1_payouts", 0)
                metrics["mc_avg_first_payout"]   = p.get("avg_amount_1_payout", 0)
                metrics["mc_total_avg_gross"]    = p.get("total_avg_gross_payouts", 0)
                metrics["mc_total_avg_net"]      = p.get("total_avg_net_to_trader", 0)
                metrics["mc_survival_rate"]      = 100 - m.get("blow_rate_without_payout", 0)
                metrics["mc_drawdown_lock_rate"] = m.get("drawdown_lock_rate", 0)
                metrics["mc_roi"]               = p.get("first_payout_roi", 0)
                metrics["mc_cost_efficiency"]   = p.get("cost_to_first_payout", 9999)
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
                ns.update(m)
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

    if validation == "wfa" and len(trade_list) >= _opt_wfa_splits * 2:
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

    final_result = {
        "score": round(score, 4) if isinstance(score, (float, int)) else score,
        "pnl": round(bt_pnl, 2),
        "trades": bt_trades,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        **val_info,
    }
    _opt_result_cache[combo_key] = final_result
    _trim_result_cache_if_needed()
    return final_result


# ═══════════════════════════════════════════════════════════
# GPU check endpoint
# ═══════════════════════════════════════════════════════════

@app.get("/api/gpu-check")
async def api_gpu_check():
    """Check if CUDA GPU is available and get detailed info."""
    try:
        from backtester_numba import get_gpu_info
        info = get_gpu_info()
        return JSONResponse(info)
    except Exception as e:
        return JSONResponse({
            "available": False,
            "compatible": False,
            "compatibility_reason": f"Error: {str(e)}",
            "error": str(e),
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
    global optimizer_progress, optimizer_cancel_flag
    global _opt_bar_arrays, _opt_bars, _opt_base_params, _opt_direction
    global _opt_objective, _opt_custom_formula, _opt_mc_sims, _opt_needs_mc
    global _opt_validation, _opt_wfa_splits, _opt_wfa_anchored
    global _opt_cpcv_groups, _opt_cpcv_test, _opt_cpcv_purge, _opt_cpcv_embargo
    global _opt_indicator_cache, _opt_vwap_cache, _opt_result_cache
    global _opt_vix_array, _opt_vix_by_date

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
        add_log("Request body parsed successfully", "info")
        method      = body.get("method", "grid")
        budget      = body.get("budget", 200)
        objective   = body.get("objective", "profit_factor")
        direction   = body.get("direction", "maximize")
        custom_formula = body.get("customFormula")
        mc_sims     = body.get("mcSims", 2000)
        opt_params  = body.get("params", [])
        base_params = body.get("baseParams", {})
        data_file   = body.get("DataFile", None)  # Optional data file override

        # Validation parameters
        validation   = body.get("validation", "none")       # "none" | "wfa" | "cpcv"
        val_params   = body.get("validationParams", {})
        wfa_splits   = val_params.get("n_splits", 5)
        wfa_anchored = val_params.get("anchored", True)
        cpcv_groups  = val_params.get("n_groups", 6)
        cpcv_test    = val_params.get("n_test_groups", 2)
        cpcv_purge   = val_params.get("purge_pct", 1.0) / 100.0   # UI sends %, we need fraction
        cpcv_embargo  = val_params.get("embargo_pct", 1.0) / 100.0
        gpu_mode    = body.get("gpuMode", False)
        
        # Initialize use_gpu early to avoid UnboundLocalError
        use_gpu = False

        if not opt_params:
            return JSONResponse(status_code=400, content={"error": "No parameters to optimize."})

        def on_progress(done, total):
            optimizer_progress["evals_done"]  = done
            optimizer_progress["evals_total"] = total if total > 0 else done  # For infinite mode
            optimizer_progress["elapsed_sec"] = round(time.time() - t0, 1)
            
            # Update top 20 results from cache
            all_results = []
            for combo_key, result in _opt_result_cache.items():
                if isinstance(result, dict) and 'score' in result:
                    all_results.append(result)
            
            # Sort by score (descending for maximize, ascending for minimize)
            reverse = (direction == "maximize")
            all_results.sort(key=lambda x: x.get('score', 0), reverse=reverse)
            
            # Keep top 20
            top_20 = all_results[:20]
            optimizer_progress["top_results"] = top_20
            if top_20:
                optimizer_progress["best_score"] = top_20[0].get("score")
                optimizer_progress["best_params"] = top_20[0].get("params")

        def is_cancelled():
            return optimizer_cancel_flag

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
            "mc_pct_getting_payout": "% Getting Payout", "mc_avg_first_payout": "Avg 1st Payout ($)",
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

        # Build ParamSpace
        add_log("Building parameter space from definitions...", "info")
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
            "mc_avg_first_payout", "mc_total_avg_gross", "mc_total_avg_net",
            "mc_survival_rate", "mc_drawdown_lock_rate", "mc_blow_rate_inv",
            "mc_roi", "mc_cost_efficiency", "custom",
        }
        needs_mc = objective in mc_objectives
        if needs_mc:
            add_log(f"Monte Carlo simulation enabled: {mc_sims:,} simulations per evaluation", "info")
            if objective == "custom":
                add_log("Custom formula may use MC metrics (mc_pass_rate, mc_avg_days_to_pass, etc.)", "info")
            global _mc_logged_reasons
            _mc_logged_reasons = set()

        # ── Load data file if specified, otherwise use global bars ──
        add_log("Preparing data for optimization...", "info")
        opt_bars = bars
        opt_bar_arrays_local = bar_arrays
        if data_file:
            add_log(f"Custom data file requested: {data_file}", "info")
            # Try data directory first, then fallback to executable/base directory
            data_path = DATA_DIR / data_file
            if not data_path.exists():
                if _EXE_DIR:
                    add_log(f"  Not found in data/ directory, trying executable directory...", "info")
                    data_path = _EXE_DIR / data_file
                else:
                    add_log(f"  Not found in data/ directory, trying base directory...", "info")
                    data_path = BASE_DIR / data_file
            if not data_path.exists():
                add_log(f"ERROR: Data file not found: {data_file}", "error")
                return JSONResponse(status_code=400, content={"error": f"Data file not found: {data_file}"})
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

        # ── Load VIX data for date range (used for VIX analysis + optional VIX filter in backtest) ──
        vix_by_date = {}
        try:
            date_ints = opt_bar_arrays_local["date_int"]
            start_d, end_d = int(np.min(date_ints)), int(np.max(date_ints))
            vix_by_date = load_vix_for_date_range(start_d, end_d, auto_fetch=True)
            if vix_by_date:
                add_log(f"  VIX data loaded: {len(vix_by_date)} days", "success")
            else:
                add_log("  No VIX data available (add data/VIX.csv or ensure network for auto-fetch)", "info")
        except Exception as e:
            add_log(f"  VIX load skipped: {e}", "info")

        # ── Set module-level optimizer state (used by top-level evaluate_combo) ──
        add_log("Setting up optimizer state variables...", "info")
        _opt_bar_arrays = opt_bar_arrays_local
        _opt_bars = opt_bars
        _opt_vix_by_date = vix_by_date
        
        # Pre-compute VIX array for performance (reused across all evaluations)
        if vix_by_date:
            date_ints = opt_bar_arrays_local["date_int"]
            _opt_vix_array = np.array(
                [vix_by_date.get(int(d), np.nan) for d in date_ints],
                dtype=np.float64,
            )
            add_log(f"  Pre-computed VIX array ({len(_opt_vix_array)} bars)", "info")
        else:
            _opt_vix_array = None
        
        _opt_base_params = base_params
        _opt_direction = direction
        _opt_objective = objective
        _opt_custom_formula = custom_formula
        _opt_mc_sims = mc_sims
        _opt_needs_mc = needs_mc
        _opt_validation = validation
        _opt_wfa_splits = wfa_splits
        _opt_wfa_anchored = wfa_anchored
        _opt_cpcv_groups = cpcv_groups
        _opt_cpcv_test = cpcv_test
        _opt_cpcv_purge = cpcv_purge
        _opt_cpcv_embargo = cpcv_embargo
        add_log("  State variables initialized", "success")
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
            base_ind_key = _get_indicator_key(base_params)
            if base_ind_key not in _opt_indicator_cache:
                add_log("  Computing indicators for base parameters...", "info")
                sp = StrategyParams(**base_params)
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
        
        # GPU mode: use GPU batch processing if available
        if gpu_mode:
            add_log("GPU mode requested - checking GPU availability...", "info")
            try:
                gpu_info = get_gpu_info()
                add_log(f"  GPU Info: {gpu_info.get('name', 'Unknown')}", "info")
                use_gpu = is_gpu_available()
                if use_gpu:
                    total_mb = gpu_info.get("total_memory_mb", 0)
                    add_log(f"  GPU detected: {gpu_info.get('name', 'Unknown')} ({total_mb} MB VRAM)", "success")
                else:
                    add_log("  GPU not available, falling back to CPU", "info")
                    use_gpu = False
            except Exception as e:
                add_log(f"  GPU check failed: {e}", "warning")
                use_gpu = False
        else:
            add_log("GPU mode not requested - using CPU", "info")
            use_gpu = False
        
        add_log(f"Preparing to start {method.upper()} optimization with budget of {budget:,} evaluations", "info")
        if budget > LARGE_RUN_WARNING_THRESHOLD:
            add_log(f"Large run ({budget:,} evals): caches are capped to limit memory use. If the app slows down, reduce budget or grid size.", "warning")
        if use_gpu:
            # Use several workers so eval_fn is called in parallel and GPU batch fills quickly.
            # Applies to all optimization types: grid, random, Bayesian, TPE, CMA-ES, Sobol.
            n_opt_workers = min(8, (os.cpu_count() or 1))
            add_log(f"GPU acceleration enabled - batch processing with {n_opt_workers} worker(s) (all methods: grid, random, Bayesian, TPE, CMA-ES, Sobol)", "success")
            # Create GPU batch evaluator wrapper (used by every method's eval_fn calls)
            add_log("Setting up GPU batch evaluator wrapper...", "info")
            try:
                eval_fn = create_gpu_batch_evaluator(space, on_progress, is_cancelled)
                add_log("GPU batch evaluator wrapper created successfully", "success")
            except Exception as e:
                add_log(f"ERROR creating GPU batch evaluator: {e}", "error")
                add_log("Falling back to CPU evaluation", "warning")
                use_gpu = False
                n_cpu = os.cpu_count() or 1
                n_opt_workers = max(1, n_cpu - 1)
                eval_fn = evaluate_combo
        else:
            # CPU mode: use all available CPU cores (leave 1 for the main thread)
            n_cpu = os.cpu_count() or 1
            n_opt_workers = max(1, n_cpu - 1)
            add_log(f"CPU mode: {n_cpu} CPU cores detected, using {n_opt_workers} worker thread(s)", "info")
            eval_fn = evaluate_combo

        # Capture use_gpu in closure for _run function
        use_gpu_flag = use_gpu
        eval_fn_ref = eval_fn

        def _run():
            add_log("=" * 50, "info")
            add_log("OPTIMIZATION LOOP STARTED", "info")
            add_log("=" * 50, "info")
            add_log(f"Background thread started at {datetime.now().strftime('%H:%M:%S')}", "info")
            executor = None
            use_processes = (
                not use_gpu_flag
                and n_opt_workers > 1
                and os.environ.get("USE_PROCESS_POOL", "").lower() in ("1", "true", "yes")
            )
            add_log(f"Execution mode: {'ProcessPool' if use_processes else 'ThreadPool' if n_opt_workers > 1 else 'Single-threaded'}", "info")
            if use_processes:
                try:
                    init_data = {
                        "bar_arrays": _opt_bar_arrays,
                        "bars": _opt_bars,
                        "vix_by_date": _opt_vix_by_date,
                        "vix_array": _opt_vix_array,  # Pre-computed VIX array for performance
                        "base_params": _opt_base_params,
                        "direction": direction,
                        "objective": objective,
                        "custom_formula": custom_formula,
                        "mc_sims": mc_sims,
                        "needs_mc": needs_mc,
                        "validation": validation,
                        "wfa_splits": wfa_splits,
                        "wfa_anchored": wfa_anchored,
                        "cpcv_groups": cpcv_groups,
                        "cpcv_test": cpcv_test,
                        "cpcv_purge": cpcv_purge,
                        "cpcv_embargo": cpcv_embargo,
                    }
                    add_log(f"Initializing ProcessPoolExecutor with {n_opt_workers} worker processes...", "info")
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
                    # Flush any remaining GPU batch if using GPU mode
                    if use_gpu_flag and hasattr(eval_fn_ref, 'flush'):
                        add_log("Flushing remaining GPU batch...", "info")
                        eval_fn_ref.flush()
                        add_log("GPU batch flushed", "success")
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
            # Flush any remaining GPU batch if using GPU mode
            if use_gpu_flag and hasattr(eval_fn_ref, 'flush'):
                add_log("Flushing remaining GPU batch...", "info")
                eval_fn_ref.flush()
                add_log("GPU batch flushed", "success")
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

        # Update progress to done
        optimizer_progress["status"] = "cancelled" if optimizer_cancel_flag else "done"
        if results:
            optimizer_progress["best_score"]  = results[0].get("score")
            optimizer_progress["best_params"] = results[0].get("params")
            add_log(f"Best score: {results[0].get('score', 0):.4f}", "success")
        add_log(f"Optimization finished. {_get_memory_log_line()}", "info")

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
        ind_cache_size = len(_opt_indicator_cache)

        # ── VIX analysis: discover relationships between VIX and performance ──
        vix_analysis = None
        if results and opt_bars and opt_bar_arrays_local is not None:
            try:
                date_ints = opt_bar_arrays_local["date_int"]
                start_d, end_d = int(np.min(date_ints)), int(np.max(date_ints))
                vix_by_date = load_vix_for_date_range(start_d, end_d, auto_fetch=True)
                if vix_by_date:
                    best_params = dict(base_params)
                    best_params.update(results[0].get("params", {}))
                    sp_best = StrategyParams(**best_params)
                    ind_best = compute_indicators(opt_bars, sp_best)
                    ind_arrays_best = indicators_to_arrays(ind_best)
                    lookbacks = [sp_best.FastEMAPeriod, sp_best.SlowEMAPeriod, sp_best.ATRPeriod,
                                 sp_best.ATRSmoothPeriod, sp_best.RangeEMAPeriod, sp_best.ADXPeriod,
                                 sp_best.ADXSmoothPeriod, 5]
                    min_bars = max(lookbacks) + 10
                    int_p, float_p, bool_p = params_to_arrays(sp_best)
                    bt_result = run_fast_backtest(
                        opt_bar_arrays_local, ind_arrays_best,
                        int_p, float_p, bool_p, min_bars,
                    )
                    trades = bt_result.get("trades", [])
                    if trades:
                        vix_analysis = compute_vix_stratified_metrics(trades, vix_by_date)
                        vix_analysis["vix_days_loaded"] = len(vix_by_date)
            except Exception as e:
                vix_analysis = {"error": str(e)}

        out = {
            "results": results,
            "param_names": param_names,
            "objective_label": objective_labels.get(objective, objective),
            "validation": validation,
            "validation_desc": val_desc,
            "vix_analysis": vix_analysis,
            "performance": {
                "elapsed_sec": elapsed_total,
                "evaluations": len(results),
                "evals_per_sec": round(len(results) / elapsed_total, 1) if elapsed_total > 0 else 0,
                "indicator_cache_size": ind_cache_size,
                "workers": n_opt_workers,
                "engine": "numba_jit",
            },
        }
        # Free optimizer caches and bar data after run to reduce memory (helps low-RAM PCs)
        try:
            add_log(_get_memory_log_line(), "info")
            _opt_indicator_cache.clear()
            _opt_result_cache.clear()
            # Clear large bar data (never cleared before — was major memory leak)
            _opt_bar_arrays = None
            _opt_bars = None
            _opt_vix_array = None
            _opt_vix_by_date = {}
            gc.collect()
            add_log(f"Freed optimizer caches and bar data. {_get_memory_log_line()}", "info")
        except Exception as ex:
            add_log(f"Warning: memory cleanup error: {ex}", "warning")
        return _sanitize_for_json(out)

    except Exception as e:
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
            _opt_vix_array = None
            _opt_vix_by_date = {}
            gc.collect()
            print(f"[OPTIMIZER MEMORY] Freed caches and bar data after error: {_get_memory_log_line()}")
        except Exception:
            pass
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
