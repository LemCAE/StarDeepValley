"""Paired real-vs-macro outcome records for future world model training & calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

import orjson


@dataclass
class PairedTransitionRecord:
    task_name: str
    state_before: dict[str, Any]
    action: dict[str, Any]
    real_outcome: dict[str, Any]
    macro_prediction: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    source: str = "real_vs_macro"
    notes: str = ""

    def revenue_error(self) -> float:
        actual = float(self.real_outcome.get("revenue", 0.0))
        pred = float(self.macro_prediction.get("expected_revenue", 0.0))
        return actual - pred


class PairedRecordStore:
    """Append-only JSONL store for (state, action, real_outcome, macro_prediction) tuples."""

    def __init__(self, path: str | Path = "data/experiments/paired_real_macro.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, rec: PairedTransitionRecord) -> None:
        with self.path.open("ab") as fp:
            fp.write(orjson.dumps(asdict(rec)) + b"\n")

    def read_all(self) -> list[PairedTransitionRecord]:
        if not self.path.exists():
            return []
        items = []
        with self.path.open("rb") as fp:
            for line in fp:
                if line.strip():
                    items.append(PairedTransitionRecord(**orjson.loads(line)))
        return items

    def error_summary(self) -> dict[str, float]:
        recs = self.read_all()
        if not recs:
            return {"count": 0.0, "revenue_mae": 0.0, "revenue_bias": 0.0}
        errs = [r.revenue_error() for r in recs]
        return {
            "count": float(len(errs)),
            "revenue_mae": round(sum(abs(e) for e in errs) / len(errs), 4),
            "revenue_bias": round(sum(errs) / len(errs), 4),
        }
