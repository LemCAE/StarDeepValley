"""Structured and natural-language Knowledge Base loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class KnowledgeBase:
    """Loads game mechanics, crops, recipes, tutorials, and Year 1 strategy guides."""

    def __init__(self, knowledge_path: str | Path | None = None) -> None:
        if knowledge_path is None:
            knowledge_path = Path(__file__).resolve().parents[3] / "data" / "knowledge" / "game_knowledge_v0_1.json"
        self.path = Path(knowledge_path)
        self.data: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))

    def crops_for_season(self, season: str) -> list[dict[str, Any]]:
        s = season.lower()
        return [c for c in self.data.get("crops", []) if c.get("season") == s]

    def best_crop_by_gpd(self, season: str, max_days_left: int = 28) -> dict[str, Any] | None:
        candidates = [
            c for c in self.crops_for_season(season)
            if int(c.get("growth_days", 99)) <= max_days_left
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda c: float(c.get("gold_per_day", 0.0)))

    def tutorial(self, domain: str) -> str:
        return str(self.data.get("tutorials", {}).get(domain.lower(), ""))

    def year1_roadmap(self) -> list[dict[str, Any]]:
        return list(self.data.get("year1_roadmap", []))

    def to_natural_language(self) -> str:
        """Human- and optional-LLM-readable rendering of the structured knowledge."""
        lines = ["# StarDeep Valley 游戏知识摘要", ""]
        rules = self.data.get("core_rules", {})
        lines.append(
            f"- 每日时间：{rules.get('day_start')} 至 {rules.get('pass_out_time')}，"
            f"每季 {rules.get('days_per_season')} 天，基础体力 {rules.get('base_max_stamina')}。"
        )
        lines.append("\n## 主要作物（按日均收益）")
        for c in self.data.get("crops", []):
            lines.append(
                f"- {c['name']} ({c['season']}): 种子 {c['seed_cost']}g, 售价 {c['sell_price']}g, "
                f"生长 {c['growth_days']}d, 日均 ~{c['gold_per_day']}g"
            )
        lines.append("\n## 玩法要点")
        for dom, txt in self.data.get("tutorials", {}).items():
            lines.append(f"- **{dom}**: {txt}")
        lines.append("\n## 第一年参考路线")
        for item in self.data.get("year1_roadmap", []):
            lines.append(f"- {item['phase']}: " + "；".join(item["goals"]))
        return "\n".join(lines)
