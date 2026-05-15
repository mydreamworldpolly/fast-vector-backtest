from __future__ import annotations

import csv

from fastbt.examples.etf_rotation_demo import run_demo as run_etf_demo
from fastbt.examples.etf_rotation_demo import load_sample_ohlcv
from fastbt.examples.synthetic_rotation_demo import run_demo


def test_demo_runs():
    summary = run_demo()
    assert summary["n_formulas"] == 3
    assert isinstance(summary["best_name"], str)


def test_etf_rotation_demo_runs():
    summary = run_etf_demo()
    assert summary["n_assets"] == 4
    assert summary["n_valid_formulas"] >= 3
    assert isinstance(summary["best_formula"], str)


def test_etf_rotation_demo_uses_packaged_csv():
    dates, symbols, _open, _high, _low, close, _volume = load_sample_ohlcv()
    assert len(dates) == 299
    assert symbols == ["159915", "513100", "513130", "518880"]
    assert close.shape == (299, 4)


def test_etf_rotation_demo_writes_nav_csv(tmp_path):
    output = tmp_path / "nav.csv"
    summary = run_etf_demo(output=output)
    assert summary["nav_csv"] == str(output.resolve())
    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 299
    assert set(rows[0]) == {"date", "strategy_nav", "equal_weight_nav"}
    assert float(rows[-1]["strategy_nav"]) > 0
    assert float(rows[-1]["equal_weight_nav"]) > 0
