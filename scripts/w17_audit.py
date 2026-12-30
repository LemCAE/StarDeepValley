"""W17 offline data audit: aggregate D14-D16 real logs into dev/calibration tables & K03 check.

Strict R2 rules:
- All D14-D16 historical logs are tagged `dev_calibration_only` (never W17 confirmation).
- Preserves all failed attempts and missing fields explicitly.
- Never uses salePrice() as actual income; only verified ShippingMenu settlement totals.
- Does NOT reconstruct accelerated task duration by summing repeat_ticks!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNS = ROOT / "data/experiments/runs"

from stardeep.world_model.w17_macro import (
    ACTUAL_SETTLEMENT_G,
    CATALOG_SALE_PRICE_DIAGNOSTIC,
    brier_score,
    compute_beta_stats,
    wilson_ci,
)


def _audit_d16_fish() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    payouts = []
    for session in ("D16fish_new01", "D16fish_new02"):
        sp = RUNS / session / "summary.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for r in data.get("results", []):
            ok = bool(r.get("ok"))
            rid = f"{session}:{r.get('run_id')}"
            rows.append({
                "source": "dev_calibration_only",
                "session": session,
                "root_id": rid,
                "task_kind": "fish_first_catch",
                "ok": ok,
                "wall_s": None,  # Legacy D16fish_new01/02 did not write per-option wall_s!
                "observed_ticks": None,
                "missing_fields": ["wall_s", "observed_ticks"],
                "payout_g": r.get("payout_g"),
                "e_d": r.get("e_d"),
                "error": r.get("error"),
            })
            if r.get("payout_g"):
                payouts.append(int(r["payout_g"]))
    return rows, {"total_attempts": len(rows), "ok": sum(r["ok"] for r in rows), "payouts_g": payouts}


def _audit_d16_shop() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for session in ("D16shop_new01", "D16shop_new02"):
        sp = RUNS / session / "summary.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for r in data.get("results", []):
            ok = bool(r.get("ok"))
            rows.append({
                "source": "dev_calibration_only",
                "session": session,
                "root_id": f"{session}:{r.get('run_id')}",
                "task_kind": "buy_and_plant",
                "ok": ok,
                "spent_g": r.get("spent_g"),
                "bought_qty": r.get("bought_qty"),
                "planted_qty": r.get("planted_qty"),
                "wall_s": None,
                "observed_ticks": None,
                "missing_fields": ["wall_s", "observed_ticks"],
                "e_d": r.get("e_d"),
                "error": r.get("error"),
            })
    return rows, {"total_attempts": len(rows), "ok": sum(r["ok"] for r in rows)}


def _audit_d16_week_tasks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    k03_natural = {"risk_days": 0, "missed_water_days": 0, "rain_days": 0, "dry_days": 0, "roots": set()}
    for session in ("D16week_new01", "D16week_v2_new01"):
        sp = RUNS / session / "summary.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        for p in data.get("pairs", []):
            rid = f"{session}:{p['root_id']}"
            for arm_name in ("rolling", "fixed"):
                arm = p.get(arm_name)
                if not arm:
                    continue
                k03_natural["roots"].add(rid)
                # Prefer rich options.jsonl (exact observed_ticks & wall_s) when available (D16week_v2+).
                opt_path = RUNS / session / p["root_id"] / f"arm_{arm_name}" / "options.jsonl"
                opt_rows = [
                    json.loads(l) for l in opt_path.read_text(encoding="utf-8").splitlines() if l.strip()
                ] if opt_path.exists() else None
                for d in arm.get("days", []):
                    is_rain = bool(d.get("is_rain"))
                    if is_rain:
                        k03_natural["rain_days"] += 1
                    else:
                        k03_natural["dry_days"] += 1
                        k03_natural["risk_days"] += 1
                    water_ok = False
                    water_attempted = False
                    day_tasks = [o for o in opt_rows if o.get("day") == d.get("day")] if opt_rows is not None else d.get("tasks", [])
                    for t in day_tasks:
                        rows.append({
                            "source": "dev_calibration_only",
                            "session": session,
                            "root_id": rid,
                            "branch": arm_name,
                            "day": d.get("day"),
                            "task_kind": t.get("kind"),
                            "ok": bool(t.get("ok")),
                            "msg": t.get("msg"),
                            "wall_s": t.get("wall_s"),
                            "observed_ticks": t.get("observed_ticks"),
                            "missing_fields": [k for k in ("wall_s", "observed_ticks") if t.get(k) is None],
                        })
                        if t.get("kind") == "water":
                            water_attempted = True
                            if t.get("ok"):
                                water_ok = True
                    if not is_rain and water_attempted and not water_ok:
                        k03_natural["missed_water_days"] += 1
    k03_out = {
        "roots_observed": len(k03_natural["roots"]),
        "dry_risk_days": k03_natural["risk_days"],
        "rain_days": k03_natural["rain_days"],
        "missed_water_days": k03_natural["missed_water_days"],
        "missed_ci95_upper": wilson_ci(k03_natural["missed_water_days"], k03_natural["risk_days"])[1],
        "fit_persistence_allowed": k03_natural["missed_water_days"] >= 20,
    }
    return rows, k03_out


def main() -> None:
    fish_rows, fish_sum = _audit_d16_fish()
    shop_rows, shop_sum = _audit_d16_shop()
    week_rows, k03_sum = _audit_d16_week_tasks()
    all_rows = fish_rows + shop_rows + week_rows

    # Group task stats strictly respecting PROGRAM.md support threshold (n>=30, roots>=5).
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_kind.setdefault(r["task_kind"], []).append(r)

    stats = {k: compute_beta_stats(k, v).__dict__ for k, v in sorted(by_kind.items())}

    # Diagnostic Brier score: leave-one-out check for supported tasks vs naive 0.5 prior.
    brier_report: dict[str, Any] = {}
    for k, recs in by_kind.items():
        if len(recs) >= 30 and len({r["root_id"] for r in recs}) >= 5:
            ys = [1 if r["ok"] else 0 for r in recs]
            n = len(ys)
            s = sum(ys)
            p_beta = [(s - y + 1.0) / (n - 1 + 2.0) for y in ys]
            p_naive = [0.5] * n
            brier_report[k] = {
                "beta_loo_brier": round(brier_score(p_beta, ys), 4),
                "prior_0_5_brier": round(brier_score(p_naive, ys), 4),
                "n": n,
            }

    out = {
        "package": "W17_audit_v1",
        "source_policy": "dev_calibration_only (D14-D16 historical confirm logs excluded from future W17 confirm)",
        "total_transition_rows": len(all_rows),
        "actual_settlement_table_g": {f"{k[0]}@q{k[1]}": v for k, v in ACTUAL_SETTLEMENT_G.items()},
        "catalog_sale_price_diagnostic_only": CATALOG_SALE_PRICE_DIAGNOSTIC,
        "fish_audit": fish_sum,
        "shop_audit": shop_sum,
        "k03_natural_missed_watering": k03_sum,
        "task_stats": stats,
        "brier_loo": brier_report,
    }
    out_dir = RUNS / "W17_audit_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "transitions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
