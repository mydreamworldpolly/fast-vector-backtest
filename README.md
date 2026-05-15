# Fast Vector Backtest

Fast Vector Backtest (`fastbt`) is a C++ accelerated formula engine and
vectorized rough backtest engine for early-stage quantitative signal screening.

It is built for the stage where you have many candidate formulas or score
matrices and need to quickly find which ones deserve slower, more realistic
research. It is not an event-driven trading simulator.

## Status

Alpha / research preview.

The engine has been validated against an existing production research codebase
on full ETF and industry ETF formula databases, including NaN handling and
rolling out-of-sample results. The public API is intentionally small and may
still change while the project is hardened for broader use.

## What It Does

- Evaluates formula strings on `(time, asset)` factor matrices.
- Supports batch formula evaluation for large candidate pools.
- Builds top-n or threshold signals from score matrices.
- Converts signals to log-return PnL.
- Reports common screening metrics such as total return, Sharpe, Calmar,
  drawdown, win rates, turnover-derived trade counts, and holding duration.
- Provides a small rolling screening helper for train/test formula selection.

## What It Does Not Do

- No order book, queue, partial fill, or intraday execution model.
- No portfolio accounting beyond vectorized weights and fees.
- No survivorship-bias, corporate-action, or data-vendor handling.
- No claim that a high screening score is a tradable strategy.

Use `fastbt` as a fast coarse filter, then re-test survivors in a realistic
research or production backtest stack.

## Installation

From a local checkout:

```powershell
pip install -e .[test]
```

Run the smoke test:

```powershell
pytest
fastbt demo
```

### Build Requirements

`fastbt` builds two native pybind11 modules. You need:

- Python 3.10+
- A C++17 compiler
- CMake 3.20+
- OpenMP
- Eigen3
- pybind11
- scikit-build-core

On Windows with conda, one workable setup is:

```powershell
conda install -c conda-forge cmake ninja eigen pybind11
pip install -e .[test]
```

## Quick Start

```python
import numpy as np

from fastbt import FormulaEngine
from fastbt.backtest import score_to_metrics

n_times, n_assets = 252, 6
rng = np.random.default_rng(7)

returns = rng.normal(0.0002, 0.01, size=(n_times, n_assets))
factors = {
    "return20": rng.normal(size=(n_times, n_assets)),
    "volatility20": np.abs(rng.normal(size=(n_times, n_assets))),
}
trade_filter = np.ones((n_times, n_assets), dtype=bool)
dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + n_times)

engine = FormulaEngine(factors, threads=4, batch_parallel=2)
formulas = [
    "factors['return20'] - factors['volatility20']",
    "cs_rank(factors['return20'])",
]
scores = engine.evaluate_many(formulas)

records = score_to_metrics(
    names=["risk_adjusted_momentum", "rank_momentum"],
    scores=scores,
    returns=returns,
    trade_filter=trade_filter,
    mode="top_n",
    n=2,
    rebalance_every=5,
    fee=0.001,
    dates=dates,
)

print(records[0])
```

## Formula DSL

Formula strings refer to factors with `factors['name']`.

Common operators include:

- Cross-sectional: `cs_rank(x)`, `cs_zscore(x)`, `cs_minmax(x)`
- Time-series: `ts_mean(x, n)`, `ts_sum(x, n)`, `ts_std(x, n)`,
  `ts_min(x, n)`, `ts_max(x, n)`, `ts_rank(x, n)`, `ts_slope(x, n)`,
  `ts_delay(x, n)`, `ts_delta(x, n)`, `ts_zscore(x, n)`,
  `ts_trend_r2(x, n)`
- Signal state: `trend(buy_signal, sell_signal)`, `cross_above(x, y)`,
  `cross_below(x, y)`
- Arithmetic and boolean expressions: `+`, `-`, `*`, `/`, comparisons,
  `&`, `|`, and parentheses

All public Python arrays use `(time, asset)` layout. Native modules may use
another internal memory layout; that is not part of the public API.

## Return Convention

Input returns are log returns. PnL and total return metrics follow that
convention. Fees are subtracted as log-return costs in the vectorized engine.

## CLI

```powershell
fastbt demo
fastbt etf-demo
fastbt benchmark
```

If your shell cannot find the `fastbt` script after installation, use the
module entrypoint:

```powershell
python -m fastbt etf-demo
```

`demo` is a tiny smoke test. `etf-demo` runs an ETF-style rotation screening
example inspired by momentum ETF research workflows. `benchmark`
currently runs the same smoke workload as `demo`.

To save the selected strategy NAV and an equal-weight benchmark NAV:

```powershell
python -m fastbt etf-demo --output nav.csv
```

The ETF demo is fully self-contained. It reads the fixed packaged CSV at
`fastbt/examples/data/sample_etf_ohlcv.csv`, so no data download or API key is
required.

The packaged CSV is a small demonstration sample. For research or production
use, replace it with data you are licensed to use.

## Testing

```powershell
pip install -e .[test]
pytest
```

The open-source tests are self-contained and do not depend on any private
research repository. Migration/equivalence tests against external systems should
live in those systems, not in this package.

## Roadmap

- More standalone NumPy reference tests for operators and edge cases.
- Published wheels for common Python and OS versions.
- More examples with CSV input and report output.
- Clearer benchmark tables across asset counts, formula counts, and windows.

## License

MIT.

## 中文说明

`fastbt` 是一个高速向量化公式粗测/回测引擎，适合在量化研究早期快速筛掉大量弱公式。它的定位不是完整交易回测框架，也不模拟订单簿、撮合、滑点细节或盘中执行。

适合使用的场景：

- 你有很多候选因子公式，需要快速评估。
- 你接受向量化、非事件驱动的粗筛假设。
- 你会把筛出的少数候选再放进更严格的研究框架复测。

不适合使用的场景：

- 需要真实交易撮合、订单状态、组合会计或数据清洗全流程。
- 希望直接把粗测结果当成可交易策略结论。

基本安装：

```powershell
conda install -c conda-forge cmake ninja eigen pybind11
pip install -e .[test]
pytest
python -m fastbt demo
python -m fastbt etf-demo --output nav.csv
```
