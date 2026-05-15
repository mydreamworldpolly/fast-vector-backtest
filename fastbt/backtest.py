"""Vectorized backtest API."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._native_loader import load_native_module
from .metrics import native_metric_to_record


def _native():
    return load_native_module("_backtest_native")


def _as_matrix_list(values, *, dtype=np.float64) -> tuple[list[np.ndarray], bool]:
    arr = np.asarray(values)
    if arr.ndim == 2:
        return [np.ascontiguousarray(arr, dtype=dtype)], True
    if arr.ndim == 3:
        return [np.ascontiguousarray(arr[i], dtype=dtype) for i in range(arr.shape[0])], False
    return [np.ascontiguousarray(item, dtype=dtype) for item in values], False


def _as_score_list(values) -> tuple[list[np.ndarray], bool]:
    arr = np.asarray(values)
    if arr.ndim == 2:
        return [_as_score_array(arr)], True
    if arr.ndim == 3:
        return [_as_score_array(arr[i]) for i in range(arr.shape[0])], False
    return [_as_score_array(item) for item in values], False


def _as_score_array(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)):
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _date_seconds(dates, n: int) -> list[int]:
    if dates is None:
        base = np.arange("2000-01-01", "2000-01-01", dtype="datetime64[D]")
        dates = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-01") + n)
    values = np.asarray(dates)
    if len(values) != n:
        raise ValueError(f"dates length {len(values)} does not match returns length {n}")
    if np.issubdtype(values.dtype, np.datetime64):
        return values.astype("datetime64[s]").astype(np.int64).tolist()
    return [int(item) for item in values]


def signal_to_pnl(
    signals,
    returns: np.ndarray,
    *,
    rebalance_every: int,
    fee: float = 0.0,
):
    """Convert signal matrices into log-return PnL records."""

    signal_list, single = _as_matrix_list(signals, dtype=np.float64)
    results = _native().run_signal_to_pnl(
        signal_list=signal_list,
        forward_return=np.ascontiguousarray(returns, dtype=np.float64),
        T=int(rebalance_every),
        fee=float(fee),
    )
    records = [
        {
            "pnl": np.asarray(item.pnl),
            "signal_freq": np.asarray(item.signal_freq),
            "avg_turnover": item.avg_turnover,
            "source_index": item.source_index,
        }
        for item in results
    ]
    return records[0] if single else records


def score_to_metrics(
    *,
    names: Sequence[str],
    scores,
    returns: np.ndarray,
    trade_filter: np.ndarray,
    mode: str,
    n: int | None = None,
    threshold: float = 0.0,
    greater_than: bool = True,
    rebalance_every: int,
    fee: float = 0.0,
    start: int = 0,
    end: int | None = None,
    benchmark: np.ndarray | None = None,
    dates=None,
    periods_per_year: int = 252,
) -> list[dict]:
    """Build top-n or threshold signals from scores and return metric records."""

    score_list, _ = _as_score_list(scores)
    if len(names) != len(score_list):
        raise ValueError("names and scores must have the same length")
    returns_arr = np.ascontiguousarray(returns, dtype=np.float64)
    n_times = returns_arr.shape[0]
    end_idx = n_times if end is None else int(end)
    benchmark_arr = np.zeros(n_times, dtype=np.float64) if benchmark is None else np.asarray(benchmark, dtype=np.float64)
    dates_full = _date_seconds(dates, n_times)
    kwargs = dict(
        candidate_formulas=[str(name) for name in names],
        score_list=score_list,
        trade_filter=np.ascontiguousarray(trade_filter, dtype=bool),
        forward_return=returns_arr,
        T=int(rebalance_every),
        fee=float(fee),
        start_idx=int(start),
        end_idx=end_idx,
        pnl_base_full=np.ascontiguousarray(benchmark_arr.reshape(-1, 1), dtype=np.float64),
        dates_full=dates_full,
        dataperyear=int(periods_per_year),
    )
    if mode == "top_n":
        if n is None:
            raise ValueError("n is required when mode='top_n'")
        results = _native().run_scores_to_metrics_top_n_full(n=int(n), **kwargs)
    elif mode == "threshold":
        results = _native().run_scores_to_metrics_threshold_full(
            threshold=float(threshold),
            greater_than=bool(greater_than),
            **kwargs,
        )
    else:
        raise ValueError("mode must be 'top_n' or 'threshold'")
    return [native_metric_to_record(item) for item in results]


def pnl_to_metrics(
    *,
    names: Sequence[str],
    pnl,
    signal_freq,
    benchmark: np.ndarray,
    returns: np.ndarray,
    dates=None,
    periods_per_year: int = 252,
    fee: float = 0.0,
) -> list[dict]:
    """Calculate metric records from existing PnL and signal frequency arrays."""

    pnl_list, _ = _as_matrix_list(pnl, dtype=np.float64)
    freq_list, _ = _as_matrix_list(signal_freq, dtype=np.float64)
    if not (len(names) == len(pnl_list) == len(freq_list)):
        raise ValueError("names, pnl, and signal_freq must have the same length")
    results = _native().run_chunk_analysis(
        candidate_formulas=[str(name) for name in names],
        pnl_window_list=[np.ascontiguousarray(item.reshape(-1, 1), dtype=np.float64) for item in pnl_list],
        signal_freq_window_list=freq_list,
        pnl_base_window=np.ascontiguousarray(np.asarray(benchmark, dtype=np.float64).reshape(-1, 1)),
        day_return_train=np.ascontiguousarray(returns, dtype=np.float64),
        dates=_date_seconds(dates, len(returns)),
        dataperyear=int(periods_per_year),
        fee=float(fee),
    )
    return [native_metric_to_record(item) for item in results]

