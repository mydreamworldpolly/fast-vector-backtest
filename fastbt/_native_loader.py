"""Native extension loading helpers."""

from __future__ import annotations

from importlib import import_module


def load_native_module(name: str):
    try:
        return import_module(f"fastbt.{name}")
    except ImportError as exc:
        raise ImportError(
            f"fastbt native module {name!r} is not available. "
            "Build the project with `pip install -e .` from fast-vector-backtest."
        ) from exc

