"""Convert real SDV 1.6.15 raw dump into structured KnowledgeBase JSON."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    raw_path = ROOT / "data" / "knowledge" / "sdv_1_6_15_raw_dump.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Run run_phase05_live_tests.py first to create {raw_path}")

    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    objects = raw.get("objects", {})
    crops_out = []
    for seed_id, c in sorted(raw.get("crops", {}).items()):
        hid = str(c.get("harvest_item_id", "")).replace("(O)", "")
        h_obj = objects.get(hid, {})
        seed_obj = objects.get(str(seed_id), {})
        days = sum(int(x) for x in c.get("days_in_phase", []))
        sell = int(h_obj.get("price", 0))
        seed_cost = int(seed_obj.get("price", 0)) * 2  # Pierre buys at 2x base object price
        crops_out.append({
            "seed_id": seed_id,
            "harvest_item_id": hid,
            "name": h_obj.get("name", hid),
            "seasons": c.get("seasons", []),
            "growth_days": days,
            "regrow_days": int(c.get("regrow_days", -1)),
            "sell_price": sell,
            "estimated_seed_cost": seed_cost,
            "min_stack": int(c.get("harvest_min_stack", 1)),
            "max_stack": int(c.get("harvest_max_stack", 1)),
        })

    fish_out = []
    for fid, line in sorted(raw.get("fish_raw", {}).items()):
        parts = str(line).split("/")
        if len(parts) < 5 or parts[1] == "trap":
            continue
        try:
            difficulty = int(parts[1])
        except ValueError:
            continue
        f_obj = objects.get(str(fid), {})
        fish_out.append({
            "fish_id": str(fid),
            "name": parts[0],
            "difficulty": difficulty,
            "motion_type": parts[2],
            "min_size": int(parts[3]) if parts[3].isdigit() else 0,
            "max_size": int(parts[4]) if parts[4].isdigit() else 0,
            "sell_price": int(f_obj.get("price", 0)),
        })

    out = {
        "schema_version": "0.2.0",
        "source": f"Stardew Valley {raw.get('game_version')} (SMAPI {raw.get('smapi_version')}) live Game1/DataLoader dump",
        "counts": {
            "crops": len(crops_out),
            "fish": len(fish_out),
            "objects": len(objects),
        },
        "crops": crops_out,
        "fish": fish_out,
    }
    out_path = ROOT / "data" / "knowledge" / "sdv_1_6_15_catalog.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote structured catalog: {out_path} ({out['counts']})")


if __name__ == "__main__":
    main()
