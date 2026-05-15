from __future__ import annotations

import numpy as np

from fastbt import FormulaEngine
from fastbt.operators import cs_rank, ts_mean


def test_formula_engine_matches_basic_numpy_expression():
    factors = {
        "a": np.arange(20, dtype=np.float64).reshape(5, 4),
        "b": np.ones((5, 4), dtype=np.float64) * 2.0,
    }
    actual = FormulaEngine(factors).evaluate("factors['a'] - factors['b']")
    np.testing.assert_allclose(actual, factors["a"] - factors["b"], rtol=0.0, atol=0.0)


def test_operator_wrappers_use_time_asset_layout():
    arr = np.arange(18, dtype=np.float64).reshape(6, 3)
    assert ts_mean(arr, 3).shape == arr.shape
    assert cs_rank(arr).shape == arr.shape


def test_formula_engine_matches_numpy_references_for_common_operators():
    factors = {
        "return5": np.array(
            [
                [np.nan, 1.0, 2.0],
                [0.5, 1.5, 2.5],
                [1.0, np.nan, 3.0],
                [1.5, 2.5, 3.5],
                [2.0, 3.0, np.nan],
                [2.5, 3.5, 4.5],
            ],
            dtype=np.float64,
        ),
        "volatility5": np.linspace(0.1, 1.8, 18, dtype=np.float64).reshape(6, 3),
    }
    engine = FormulaEngine(factors, threads=2, batch_parallel=2)

    diff = engine.evaluate("factors['return5'] - factors['volatility5']")
    np.testing.assert_allclose(diff, factors["return5"] - factors["volatility5"], equal_nan=True)

    expected_mean = rolling_nanmean(factors["return5"], 3)
    actual_mean = engine.evaluate("ts_mean(factors['return5'], 3)")
    np.testing.assert_allclose(actual_mean, expected_mean, equal_nan=True)

    expected_rank = row_percent_rank(factors["return5"])
    actual_rank = engine.evaluate("cs_rank(factors['return5'])")
    np.testing.assert_allclose(actual_rank, expected_rank, equal_nan=True)


def rolling_nanmean(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for t in range(window - 1, arr.shape[0]):
        window_arr = arr[t - window + 1 : t + 1]
        complete = np.isfinite(window_arr).all(axis=0)
        out[t, complete] = np.mean(window_arr[:, complete], axis=0)
    return out


def row_percent_rank(arr: np.ndarray) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i, row in enumerate(arr):
        valid = np.isfinite(row)
        order = np.argsort(row[valid], kind="mergesort")
        ranks = np.empty(int(valid.sum()), dtype=np.float64)
        ranks[order] = np.arange(1, int(valid.sum()) + 1, dtype=np.float64)
        ranks = ranks / len(ranks)
        out[i, valid] = ranks
    return out
