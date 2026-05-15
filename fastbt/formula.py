"""Formula DSL wrapper."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ._native_loader import load_native_module


class FormulaEngine:
    """Evaluate formula strings on `(time, asset)` factor matrices."""

    def __init__(
        self,
        factors: Mapping[str, np.ndarray],
        *,
        threads: int = 4,
        batch_parallel: int = 1,
        max_memory_mb: int | None = None,
    ) -> None:
        if not factors:
            raise ValueError("factors must not be empty")

        self._native = load_native_module("_formula_native")
        first = np.asarray(next(iter(factors.values())))
        if first.ndim != 2:
            raise ValueError("factor arrays must be 2D with shape (time, asset)")
        self.n_times, self.n_assets = first.shape
        self._arrays: dict[str, np.ndarray] = {}
        self._engine = self._native.ScoreEngine(self.n_assets, self.n_times)
        self._engine.set_num_threads(int(threads))
        self._engine.set_batch_parallel(int(batch_parallel))
        if max_memory_mb is not None:
            self._engine.set_max_memory_mb(int(max_memory_mb))

        for name, value in factors.items():
            arr = np.asarray(value)
            if arr.shape != first.shape:
                raise ValueError(f"factor {name!r} has shape {arr.shape}, expected {first.shape}")
            native_arr = np.ascontiguousarray(arr.T, dtype=np.float64)
            self._arrays[str(name)] = native_arr
            self._engine.register_factor(str(name), native_arr)

    def evaluate(self, formula: str) -> np.ndarray:
        """Evaluate one formula and return a `(time, asset)` score matrix."""

        result = self._engine.evaluate(str(formula))
        return np.asarray(result).T

    def evaluate_many(self, formulas: Sequence[str], *, parallel: bool = True) -> list[np.ndarray | None]:
        """Evaluate many formulas and return score matrices in input order."""

        values = [str(formula) for formula in formulas]
        if parallel:
            results = self._engine.batch_evaluate_parallel(values)
        else:
            results = self._engine.batch_evaluate(values)
        return [None if item is None else np.asarray(item).T for item in results]

    def set_threads(self, threads: int) -> None:
        self._engine.set_num_threads(int(threads))

    def set_batch_parallel(self, batch_parallel: int) -> None:
        self._engine.set_batch_parallel(int(batch_parallel))

    def memory_usage_mb(self) -> float:
        return float(self._engine.get_memory_usage_mb())

