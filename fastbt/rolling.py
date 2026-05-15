"""Small rolling out-of-sample screening helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .backtest import score_to_metrics


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def run_rolling_screen(
    *,
    names,
    scores,
    returns,
    dates,
    folds: Iterable[Fold | dict],
    mode: str,
    keep: int,
    metric: str,
    trade_filter,
    n: int | None = None,
    threshold: float = 0.0,
    rebalance_every: int = 1,
    fee: float = 0.0,
    periods_per_year: int = 252,
) -> dict:
    """Select formulas in each train window and report test-window metrics."""

    fold_rows = []
    for raw_fold in folds:
        fold = raw_fold if isinstance(raw_fold, Fold) else Fold(**raw_fold)
        train_records = score_to_metrics(
            names=names,
            scores=scores,
            returns=returns,
            trade_filter=trade_filter,
            mode=mode,
            n=n,
            threshold=threshold,
            rebalance_every=rebalance_every,
            fee=fee,
            start=fold.train_start,
            end=fold.train_end,
            dates=dates,
            periods_per_year=periods_per_year,
        )
        ranked = sorted(train_records, key=lambda item: item[metric], reverse=True)[:keep]
        selected_names = [item["name"] for item in ranked]
        selected_indices = [list(names).index(name) for name in selected_names]
        selected_scores = np.asarray(scores)[selected_indices]
        test_records = score_to_metrics(
            names=selected_names,
            scores=selected_scores,
            returns=returns,
            trade_filter=trade_filter,
            mode=mode,
            n=n,
            threshold=threshold,
            rebalance_every=rebalance_every,
            fee=fee,
            start=fold.test_start,
            end=fold.test_end,
            dates=dates,
            periods_per_year=periods_per_year,
        )
        fold_rows.append(
            {
                "train_start": fold.train_start,
                "train_end": fold.train_end,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "selected": selected_names,
                "test_mean_sharpe": float(np.nanmean([item["sharpe"] for item in test_records])),
                "test_mean_total_return": float(np.nanmean([item["total_return"] for item in test_records])),
            }
        )

    folds_df = pd.DataFrame(fold_rows)
    return {
        "folds": folds_df,
        "summary": {
            "n_folds": int(len(folds_df)),
            "mean_test_sharpe": float(folds_df["test_mean_sharpe"].mean()) if not folds_df.empty else np.nan,
            "mean_test_total_return": float(folds_df["test_mean_total_return"].mean()) if not folds_df.empty else np.nan,
        },
    }

