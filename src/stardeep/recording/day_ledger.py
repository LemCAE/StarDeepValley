"""Independent append-only run journal and idempotent day ledger (D13/D14)."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any


class LedgerConflictError(ValueError):
    """Raised when a duplicate event ID carries conflicting payload content."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir(folder: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            rel = p.relative_to(folder).as_posix()
            result[rel] = sha256_file(p)
    return result


def inventory_multiset(items: list[dict[str, Any]]) -> dict[tuple[str, int], int]:
    """Aggregate inventory items by (qualified_item_id, quality) regardless of slot."""
    counts: Counter[tuple[str, int]] = Counter()
    for item in items:
        item_id = str(item.get("item_id", ""))
        qty = int(item.get("quantity", 0))
        quality = int(item.get("quality", 0))
        if item_id and qty > 0:
            counts[(item_id, quality)] += qty
    return dict(counts)


class RunJournal:
    """Atomic manifest + append-only JSONL receipts for actions, options, and days."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "manifest.json"
        self.actions_path = self.run_dir / "actions.jsonl"
        self.options_path = self.run_dir / "options.jsonl"
        self.days_path = self.run_dir / "days.jsonl"

    def write_manifest(self, data: dict[str, Any]) -> None:
        _atomic_write_text(self.manifest_path, json.dumps(data, indent=2, ensure_ascii=False))

    def read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = _canonical_json(record) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def append_action(self, record: dict[str, Any]) -> None:
        self._append_jsonl(self.actions_path, record)

    def append_option(self, record: dict[str, Any]) -> None:
        self._append_jsonl(self.options_path, record)

    def append_day(self, record: dict[str, Any]) -> None:
        self._append_jsonl(self.days_path, record)


class DayLedger:
    """Reconciles daily cash and shipping-bin multisets from evidenced events.

    Cash identity:
        e_d = C_{d+1}^morning - C_d^morning - (B_d + S_d - P_d + O_d)
    """

    def __init__(self, root_id: str, branch: str = "main") -> None:
        self.root_id = root_id
        self.branch = branch
        self._events_by_id: dict[str, str] = {}
        self._events: list[dict[str, Any]] = []
        self._bin_state: Counter[tuple[str, int]] = Counter()
        self._processed_seqs: set[tuple[int, int]] = set()

    def record_event(self, event: dict[str, Any]) -> bool:
        """Record one ledger event. Returns False if exact duplicate, raises on conflict."""
        eid = str(event.get("event_id", ""))
        if not eid:
            raise ValueError("Ledger event requires non-empty event_id")
        payload = {
            "root_id": self.root_id,
            "branch": self.branch,
            "event_id": eid,
            "day": int(event["day"]),
            "seq": int(event["seq"]),
            "kind": str(event["kind"]),
            "cash_delta": int(event.get("cash_delta", 0)),
            "items_in": [list(x) for x in event.get("items_in", [])],
            "items_out": [list(x) for x in event.get("items_out", [])],
            "evidence_tick": event.get("evidence_tick"),
            "meta": event.get("meta", {}),
        }
        canonical = _canonical_json(payload)
        if eid in self._events_by_id:
            if self._events_by_id[eid] != canonical:
                raise LedgerConflictError(f"Event ID '{eid}' replayed with conflicting content")
            return False
        self._events_by_id[eid] = canonical
        self._events.append(payload)
        self._processed_seqs.add((payload["day"], payload["seq"]))
        if payload["kind"] == "ship_in":
            for item_id, quality, qty in payload["items_in"]:
                self._bin_state[(str(item_id), int(quality))] += int(qty)
        elif payload["kind"] in ("ship_out", "shipping_payout"):
            for item_id, quality, qty in payload["items_out"]:
                key = (str(item_id), int(quality))
                self._bin_state[key] -= int(qty)
                if self._bin_state[key] == 0:
                    del self._bin_state[key]
        return True

    def bin_balance(self) -> dict[tuple[str, int], int]:
        return dict(self._bin_state)

    def reconcile_day(
        self,
        *,
        day: int,
        cash_morning: int,
        cash_next_morning: int,
        overlap_detected: bool = False,
        missing_events: bool = False,
    ) -> dict[str, Any]:
        day_events = [e for e in self._events if e["day"] == day]
        B_d = sum(e["cash_delta"] for e in day_events if e["kind"] == "shipping_payout")
        S_d = sum(e["cash_delta"] for e in day_events if e["kind"] == "direct_sale")
        P_d = sum(-e["cash_delta"] for e in day_events if e["kind"] == "shop_buy")
        O_d = sum(e["cash_delta"] for e in day_events if e["kind"] == "other_cash")
        manual_override = any(e["kind"] == "manual_override" for e in day_events)
        expected_delta = B_d + S_d - P_d + O_d
        actual_delta = int(cash_next_morning) - int(cash_morning)
        e_d = actual_delta - expected_delta
        return {
            "root_id": self.root_id,
            "branch": self.branch,
            "day": day,
            "cash_morning": int(cash_morning),
            "cash_next_morning": int(cash_next_morning),
            "B_d": B_d,
            "S_d": S_d,
            "P_d": P_d,
            "O_d": O_d,
            "expected_delta": expected_delta,
            "actual_delta": actual_delta,
            "e_d": e_d,
            "bin_balance": {f"{k[0]}@q{k[1]}": v for k, v in self._bin_state.items()},
            "manual_override": manual_override,
            "overlap_detected": overlap_detected,
            "missing_events": missing_events,
            "event_count": len(day_events),
        }

    def export_events(self) -> list[dict[str, Any]]:
        return list(self._events)
