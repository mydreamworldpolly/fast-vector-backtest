"""Standalone operator wrappers."""

from __future__ import annotations

import numpy as np

from ._native_loader import load_native_module


def _native():
    return load_native_module("_formula_native")


def _time_asset_to_native(arr: np.ndarray) -> np.ndarray:
    value = np.asarray(arr)
    if value.ndim != 2:
        raise ValueError("operator input must have shape (time, asset)")
    return np.ascontiguousarray(value.T, dtype=np.float64)


def _native_to_time_asset(arr) -> np.ndarray:
    return np.asarray(arr).T


def _window_op(name: str, arr: np.ndarray, window: int) -> np.ndarray:
    return _native_to_time_asset(getattr(_native(), name)(_time_asset_to_native(arr), int(window)))


def ts_mean(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_mean", arr, window)


def ts_sum(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_sum", arr, window)


def ts_std(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_std", arr, window)


def ts_min(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_min", arr, window)


def ts_max(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_max", arr, window)


def ts_rank(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_rank", arr, window)


def ts_slope(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_slope", arr, window)


def ts_trend_r2(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_trend_r2", arr, window)


def ts_delay(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_delay", arr, window)


def ts_delta(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_delta", arr, window)


def ts_zscore(arr: np.ndarray, window: int) -> np.ndarray:
    return _window_op("ts_zscore", arr, window)


def cs_rank(arr: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(_native().cs_rank(_time_asset_to_native(arr)))


def cs_zscore(arr: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(_native().cs_zscore(_time_asset_to_native(arr)))


def cs_minmax(arr: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(_native().cs_minmax(_time_asset_to_native(arr)))


def trend(buy_signal: np.ndarray, sell_signal: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(
        _native().trend(_time_asset_to_native(buy_signal), _time_asset_to_native(sell_signal))
    )


def cross_above(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(_native().cross_above(_time_asset_to_native(x), _time_asset_to_native(y)))


def cross_below(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _native_to_time_asset(_native().cross_below(_time_asset_to_native(x), _time_asset_to_native(y)))

