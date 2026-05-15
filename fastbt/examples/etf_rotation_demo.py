"""ETF-style formula screening demo with synthetic OHLCV data."""

from __future__ import annotations

import csv
from importlib import resources
from pathlib import Path

import numpy as np

from fastbt import FormulaEngine
from fastbt.backtest import score_to_metrics, signal_to_pnl


def run_demo(output: str | Path | None = None) -> dict:
    dates, _symbols, open_, high, low, close, volume = load_sample_ohlcv()
    n_times, n_assets = close.shape
    returns = forward_log_returns(close)

    factors = {
        "open": open_,
        "close": close,
        "volume": volume,
        "return20": close / shift(close, 20) - 1.0,
        "volatility20": rolling_std(returns, 20),
        "atr20": rolling_mean((high - low) / close, 20),
        "ma20": rolling_mean(close, 20),
        "amihud20": rolling_mean(np.abs(returns) / np.maximum(volume, 1.0), 20),
        "parkinson_vol60": rolling_mean(np.log(high / np.maximum(low, 1e-12)) ** 2, 60),
    }
    formulas = [
        "cs_rank(ts_mean(factors['return20'] / (factors['atr20'] + 1e-6), 5))",
        "cs_rank(factors['parkinson_vol60'] * -1)",
        "cs_rank(ts_mean(factors['amihud20'], 20) / (ts_mean(factors['volatility20'], 20) + 1e-6))",
        "cs_rank(ts_mean(factors['return20'] - factors['volatility20'], 10) / (1 + ts_mean(factors['volatility20'], 10)))",
        "cs_rank(ts_mean((factors['close'] - factors['ma20']) / (factors['atr20'] + 1e-6), 20))",
    ]

    engine = FormulaEngine(factors, threads=4, batch_parallel=2)
    raw_scores = engine.evaluate_many(formulas)
    valid = [(name, score) for name, score in zip(formulas, raw_scores) if score is not None]
    records = score_to_metrics(
        names=[name for name, _score in valid],
        scores=[score for _name, score in valid],
        returns=returns,
        trade_filter=np.isfinite(factors["close"]),
        mode="top_n",
        n=1,
        rebalance_every=5,
        fee=0.001,
        dates=dates,
    )
    best = max(records, key=lambda item: item["sharpe"])
    best_score = dict(valid)[best["name"]]
    strategy_nav = strategy_curve(best_score, returns, np.isfinite(close), rebalance_every=5, fee=0.001)
    benchmark_nav = equal_weight_curve(returns, np.isfinite(close))
    output_path = None if output is None else write_nav_csv(output, dates, strategy_nav, benchmark_nav)
    summary = {
        "n_assets": n_assets,
        "n_formulas": len(formulas),
        "n_valid_formulas": len(valid),
        "best_formula": best["name"],
        "best_total_return": best["total_return"],
        "best_sharpe": best["sharpe"],
        "best_max_drawdown": best["max_drawdown"],
    }
    if output_path is not None:
        summary["nav_csv"] = str(output_path)
    return summary


def strategy_curve(
    score: np.ndarray,
    returns: np.ndarray,
    trade_filter: np.ndarray,
    *,
    rebalance_every: int,
    fee: float,
) -> np.ndarray:
    signal = top_n_signal(score, trade_filter, n=1)
    pnl = signal_to_pnl(signal, returns, rebalance_every=rebalance_every, fee=fee)["pnl"]
    return np.exp(np.cumsum(pnl))


def equal_weight_curve(returns: np.ndarray, trade_filter: np.ndarray) -> np.ndarray:
    weights = trade_filter.astype(np.float64)
    row_sum = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, row_sum, out=np.zeros_like(weights), where=row_sum > 0)
    pnl = np.sum(weights * np.nan_to_num(returns, nan=0.0), axis=1)
    return np.exp(np.cumsum(pnl))


def top_n_signal(score: np.ndarray, trade_filter: np.ndarray, *, n: int) -> np.ndarray:
    signal = np.zeros(score.shape, dtype=np.float64)
    for i in range(score.shape[0]):
        valid = np.flatnonzero(np.isfinite(score[i]) & trade_filter[i])
        if len(valid) == 0:
            continue
        selected = valid[np.argsort(score[i, valid])[-n:]]
        signal[i, selected] = 1.0 / len(selected)
    return signal


def write_nav_csv(
    output: str | Path,
    dates: np.ndarray,
    strategy_nav: np.ndarray,
    benchmark_nav: np.ndarray,
) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "strategy_nav", "equal_weight_nav"])
        for date, strategy_value, benchmark_value in zip(dates, strategy_nav, benchmark_nav):
            writer.writerow([str(date), f"{strategy_value:.10f}", f"{benchmark_value:.10f}"])
    return path.resolve()


def load_sample_ohlcv() -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    data_path = resources.files("fastbt.examples.data").joinpath("sample_etf_ohlcv.csv")
    with data_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rows.append(row)
    dates = sorted({row["date"] for row in rows})
    symbols = sorted({row["symbol"] for row in rows})
    date_index = {date: i for i, date in enumerate(dates)}
    symbol_index = {symbol: i for i, symbol in enumerate(symbols)}
    arrays = {name: np.full((len(dates), len(symbols)), np.nan, dtype=np.float64) for name in ["open", "high", "low", "close", "volume"]}
    for row in rows:
        i = date_index[row["date"]]
        j = symbol_index[row["symbol"]]
        for name in arrays:
            arrays[name][i, j] = float(row[name])
    return (
        np.asarray(dates, dtype="datetime64[D]"),
        symbols,
        arrays["open"],
        arrays["high"],
        arrays["low"],
        arrays["close"],
        arrays["volume"],
    )


def forward_log_returns(close: np.ndarray) -> np.ndarray:
    daily = np.zeros_like(close, dtype=np.float64)
    daily[1:] = np.log(close[1:] / close[:-1])
    out = np.zeros_like(close, dtype=np.float64)
    out[:-1] = daily[1:]
    return out


def shift(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    out[window:] = arr[:-window]
    return out


def rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(window - 1, arr.shape[0]):
        block = arr[i - window + 1 : i + 1]
        complete = np.isfinite(block).all(axis=0)
        out[i, complete] = np.mean(block[:, complete], axis=0)
    return out


def rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(window - 1, arr.shape[0]):
        block = arr[i - window + 1 : i + 1]
        complete = np.isfinite(block).all(axis=0)
        out[i, complete] = np.std(block[:, complete], axis=0)
    return out


if __name__ == "__main__":
    print(run_demo())
