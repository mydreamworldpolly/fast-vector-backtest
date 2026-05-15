from __future__ import annotations

import numpy as np

from fastbt.backtest import score_to_metrics, signal_to_pnl


def test_signal_to_pnl_matches_all_in_single_asset_reference():
    returns = np.array(
        [
            [0.01, -0.02],
            [0.02, 0.01],
            [-0.01, 0.03],
            [0.00, 0.02],
        ],
        dtype=np.float64,
    )
    signal = np.zeros_like(returns)
    signal[:, 0] = 1.0

    actual = signal_to_pnl(signal, returns, rebalance_every=1, fee=0.0)

    np.testing.assert_allclose(actual["pnl"], returns[:, 0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(actual["signal_freq"], signal, rtol=0.0, atol=1e-12)
    assert actual["avg_turnover"] >= 0.0


def test_top_n_metrics_match_constant_winner_reference():
    n_times = 12
    returns = np.zeros((n_times, 3), dtype=np.float64)
    returns[:, 1] = 0.01
    scores = np.zeros((1, n_times, 3), dtype=np.float32)
    scores[0, :, 1] = 1.0
    dates = np.arange("2024-01-01", "2024-01-13", dtype="datetime64[D]")

    [record] = score_to_metrics(
        names=["winner"],
        scores=scores,
        returns=returns,
        trade_filter=np.ones_like(scores[0], dtype=bool),
        mode="top_n",
        n=1,
        rebalance_every=1,
        fee=0.0,
        dates=dates,
    )

    assert record["name"] == "winner"
    np.testing.assert_allclose(record["total_return"], np.expm1(0.01 * n_times), rtol=1e-12, atol=1e-12)
    assert record["max_drawdown"] == 0.0


def test_threshold_metrics_select_only_positive_scores():
    n_times = 10
    returns = np.zeros((n_times, 2), dtype=np.float64)
    returns[:, 0] = 0.005
    scores = np.full((1, n_times, 2), -1.0, dtype=np.float32)
    scores[0, :, 0] = 1.0

    [record] = score_to_metrics(
        names=["positive_gate"],
        scores=scores,
        returns=returns,
        trade_filter=np.ones((n_times, 2), dtype=bool),
        mode="threshold",
        threshold=0.0,
        greater_than=True,
        rebalance_every=1,
        fee=0.0,
    )

    np.testing.assert_allclose(record["total_return"], np.expm1(0.005 * n_times), rtol=1e-12, atol=1e-12)
    assert record["trade_count"] >= 1
