"""Configurations ledger tracking every setting evaluated per fold (Principle 7 / D14)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class LedgerEntry:
    """Single evaluated configuration record."""

    phase: str
    strategy: str
    fold_id: int
    test_year: int
    config_id: str
    params: dict[str, Any]
    val_metric_name: str
    val_metric_value: float
    selected: bool


@dataclass
class ConfigLedger:
    """Append-only ledger of every hyperparameter configuration attempted."""

    entries: list[LedgerEntry] = field(default_factory=list)

    def record(
        self,
        *,
        phase: str,
        strategy: str,
        fold_id: int,
        test_year: int,
        config_id: str,
        params: dict[str, Any],
        val_metric_name: str,
        val_metric_value: float,
        selected: bool,
    ) -> None:
        self.entries.append(
            LedgerEntry(
                phase=phase,
                strategy=strategy,
                fold_id=fold_id,
                test_year=test_year,
                config_id=config_id,
                params=params,
                val_metric_name=val_metric_name,
                val_metric_value=float(val_metric_value),
                selected=selected,
            )
        )

    def to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "phase": e.phase,
                "strategy": e.strategy,
                "fold_id": e.fold_id,
                "test_year": e.test_year,
                "config_id": e.config_id,
                "params_json": json.dumps(e.params, sort_keys=True),
                "val_metric_name": e.val_metric_name,
                "val_metric_value": e.val_metric_value,
                "selected": e.selected,
            }
            for e in self.entries
        ]
        return pd.DataFrame(rows)

    def counts_by_strategy(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self.entries:
            counts[e.strategy] = counts.get(e.strategy, 0) + 1
        return counts

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)
