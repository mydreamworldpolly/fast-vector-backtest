"""Metric field helpers."""

from __future__ import annotations

METRIC_FIELDS = [
    "name",
    "total_return",
    "annual_return",
    "max_drawdown",
    "sharpe",
    "calmar",
    "ulcer_index",
    "upi",
    "alpha",
    "ir",
    "relative_win_rate",
    "absolute_win_rate",
    "weekly_relative_win_rate",
    "weekly_absolute_win_rate",
    "monthly_relative_win_rate",
    "monthly_absolute_win_rate",
    "trade_win_rate",
    "trade_count",
    "avg_profit",
    "avg_loss",
    "profit_loss_ratio",
    "avg_holding_days",
]


def native_metric_to_record(item) -> dict:
    return {
        "name": item.formula,
        "total_return": item.strategy_total_return,
        "annual_return": item.strategy_annualized_return,
        "max_drawdown": item.strategy_max_drawdown,
        "sharpe": item.strategy_sharpe_ratio,
        "calmar": item.strategy_calmar_ratio,
        "ulcer_index": item.strategy_ulcer_index,
        "upi": item.strategy_upi,
        "alpha": item.alpha,
        "ir": item.ir,
        "relative_win_rate": item.relative_winrate,
        "absolute_win_rate": item.absolute_winrate,
        "weekly_relative_win_rate": item.weekly_relative_winrate,
        "weekly_absolute_win_rate": item.weekly_absolute_winrate,
        "monthly_relative_win_rate": item.monthly_relative_winrate,
        "monthly_absolute_win_rate": item.monthly_absolute_winrate,
        "trade_win_rate": item.trade_winrate,
        "trade_count": item.trades_count,
        "avg_profit": item.avg_profit,
        "avg_loss": item.avg_loss,
        "profit_loss_ratio": item.profit_loss_ratio,
        "avg_holding_days": item.avg_holding_days,
    }

