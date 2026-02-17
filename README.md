# BananaAlgo Backtester

A high-performance futures trading strategy backtester with GPU acceleration support.

## Features

- **Python Backtester**: Original implementation for single backtests
- **Numba CPU Kernel**: JIT-compiled CPU backtester (~150x faster than Python)
- **Numba CUDA GPU Kernel**: GPU-accelerated batch backtesting for optimization
- **Parameter Optimizer**: Grid search, random search, Bayesian optimization, TPE, CMA-ES, Sobol sequences
- **Monte Carlo Simulation**: Prop firm evaluation and funded account simulation
- **Walk-Forward Analysis & CPCV**: Advanced validation methods

## Setup

1. Install Git LFS (required for data file):
```bash
# Windows (via Chocolatey)
choco install git-lfs

# Or download from: https://git-lfs.github.com/
```

2. Clone the repository and pull LFS files:
```bash
git clone https://github.com/jasfromsolaris/BacktesterFutures.git
cd BacktesterFutures
git lfs pull
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:

**Desktop App (standalone window, no browser):**
```bash
python run_desktop_app.py
```
Opens a native window with the app. No browser tabs or address bar.

*On Linux, you may need:* `sudo apt install python3-gi gir1.2-webkit2-4.1` (or `webkit2gtk`)

**Development (localhost in browser, auto-reload):**
```bash
python app.py
```
Open browser to `http://127.0.0.1:8000`

**Production (network-accessible, no reload):**
```bash
./run_production.sh
```
Or with env overrides:
```bash
ENVIRONMENT=production HOST=0.0.0.0 PORT=8000 ./run_production.sh
```
Access from other machines at `http://<your-ip>:8000`

| Env Variable | Development | Production |
|-------------|-------------|------------|
| `ENVIRONMENT` | development | production |
| `HOST` | 127.0.0.1 | 0.0.0.0 |
| `PORT` | 8000 | 8000 |
| `RELOAD` | true | false |

## GPU Support

The optimizer supports optional GPU acceleration for batch processing. GPU mode is recommended for large optimization runs (1000+ evaluations).

To use GPU:
- Ensure you have an NVIDIA GPU with CUDA support
- The app will automatically detect and enable GPU if available
- Check the "GPU Acceleration" checkbox in the optimizer tab

## Project Structure

- `app.py` - FastAPI backend application
- `backtester.py` - Python backtester implementation
- `backtester_numba.py` - Numba-compiled CPU and CUDA kernels
- `optimizer.py` - Parameter optimization engine
- `monte_carlo_prop.py` - Prop firm Monte Carlo simulation
- `static/` - Frontend web interface
- `NTALGO.cs` - NinjaTrader strategy implementation

## Performance

- **Python Backtester**: Baseline (~12s per backtest)
- **Numba CPU Kernel**: ~150x speedup (~0.08s per backtest)
- **GPU CUDA Kernel**: Optimized for batch processing (1000+ backtests in parallel)
