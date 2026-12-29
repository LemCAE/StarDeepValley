"""Long-term and short-term Memory System interfaces with SQLite persistence.

Separates:
- WorkingMemory: short-lived active task context.
- EpisodicMemory: timestamped experiences/outcomes persisted to SQLite.
- SemanticMemory: backed by KnowledgeBase structured facts.
- GoalMemory: active & historical strategic goals and tasks.
- Procedural memory lives in policy weights (not stored as text blobs here).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from stardeep.knowledge import KnowledgeBase


@dataclass
class EpisodeRecord:
    summary: str
    tags: list[str] = field(default_factory=list)
    outcome: str = "ok"
    reward: float = 0.0
    tick: int = 0
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class WorkingMemory:
    def __init__(self, max_items: int = 32) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=max_items)
        self.slots: dict[str, Any] = {}

    def put(self, key: str, value: Any) -> None:
        self.slots[key] = value
        self._items.append({"key": key, "value": value, "ts": time.time()})

    def get(self, key: str, default: Any = None) -> Any:
        return self.slots.get(key, default)

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        return list(self._items)[-limit:]


class GoalMemory:
    def __init__(self) -> None:
        self.active_goals: list[dict[str, Any]] = []
        self.completed_goals: list[dict[str, Any]] = []

    def push_goal(self, goal_id: str, description: str, priority: int = 1) -> None:
        self.active_goals.append({"goal_id": goal_id, "description": description, "priority": priority, "ts": time.time()})
        self.active_goals.sort(key=lambda g: g["priority"], reverse=True)

    def complete_goal(self, goal_id: str, outcome: str = "done") -> None:
        for i, g in enumerate(self.active_goals):
            if g["goal_id"] == goal_id:
                done = self.active_goals.pop(i)
                done["outcome"] = outcome
                done["completed_at"] = time.time()
                self.completed_goals.append(done)
                break


class MemorySystem:
    """Unified facade combining working, episodic, semantic, and goal memories."""

    def __init__(self, db_path: str | Path = ":memory:", kb: KnowledgeBase | None = None) -> None:
        self.working = WorkingMemory()
        self.goals = GoalMemory()
        self.semantic = kb or KnowledgeBase()
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                tick INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                reward REAL NOT NULL,
                summary TEXT NOT NULL,
                tags TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def record_episode(self, ep: EpisodeRecord) -> int:
        cur = self._conn.execute(
            "INSERT INTO episodes (ts, tick, outcome, reward, summary, tags, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                ep.timestamp,
                ep.tick,
                ep.outcome,
                ep.reward,
                ep.summary,
                json.dumps(ep.tags, ensure_ascii=False),
                json.dumps(ep.payload, ensure_ascii=False),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def retrieve(self, query: str = "", *, tag: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        """Keyword/tag experience retrieval (extensible to embedding/vector search later)."""
        sql = "SELECT id, ts, tick, outcome, reward, summary, tags, payload FROM episodes"
        clauses: list[str] = []
        params: list[Any] = []
        if query:
            clauses.append("summary LIKE ?")
            params.append(f"%{query}%")
        if tag:
            clauses.append("tags LIKE ?")
            params.append(f'%"{tag}"%')
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "tick": r[2],
                "outcome": r[3],
                "reward": r[4],
                "summary": r[5],
                "tags": json.loads(r[6]),
                "payload": json.loads(r[7]),
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
