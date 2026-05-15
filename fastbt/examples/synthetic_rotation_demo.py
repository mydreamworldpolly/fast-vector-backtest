"""Synthetic formula screening demo."""

from __future__ import annotations

import numpy as np

from fastbt import FormulaEngine
from fastbt.backtest import score_to_metrics


def run_demo() -> dict:
    rng = np.random.default_rng(7)
    n_times, n_assets = 180, 8
    returns = rng.normal(0.0002, 0.01, size=(n_times, n_assets))
    trend = np.cumsum(returns, axis=0)
    factors = {
        "return20": trend - np.vstack([np.zeros((20, n_assets)), trend[:-20]]),
        "volatility20": np.abs(rng.normal(0.02, 0.005, size=(n_times, n_assets))),
        "noise": rng.normal(size=(n_times, n_assets)),
    }
    engine = FormulaEngine(factors)
    formulas = [
        "factors['return20'] - factors['volatility20']",
        "cs_rank(factors['return20'])",
        "factors['noise']",
    ]
    scores = np.asarray(engine.evaluate_many(formulas))
    records = score_to_metrics(
        names=["quality", "rank_return", "noise"],
        scores=scores,
        returns=returns,
        trade_filter=np.ones((n_times, n_assets), dtype=bool),
        mode="top_n",
        n=2,
        rebalance_every=5,
        fee=0.001,
        dates=np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + n_times),
    )
    best = max(records, key=lambda item: item["sharpe"])
    return {
        "n_formulas": len(formulas),
        "best_name": best["name"],
        "best_sharpe": best["sharpe"],
        "best_total_return": best["total_return"],
    }


if __name__ == "__main__":
    print(run_demo())

