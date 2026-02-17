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

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place your historical data file (`NT_BarExport.txt`) in the project root

3. Run the application:
```bash
python app.py
```

4. Open browser to `http://127.0.0.1:8000`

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
