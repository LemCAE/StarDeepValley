"""Lightweight FastAPI monitoring & observability dashboard for StarDeep Valley."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from stardeep.agent import AgentRuntime
from stardeep.knowledge import KnowledgeBase
from stardeep.recording import analyze_trajectory


class ControlRequest(BaseModel):
    command: str  # pause | resume | manual_on | manual_off | interrupt
    payload: dict[str, Any] = {}


class MonitorState:
    """In-memory snapshot hub feeding the web dashboard."""

    def __init__(
        self,
        runtime: AgentRuntime | None = None,
        trajectories_dir: str | Path | None = None,
    ) -> None:
        self.runtime = runtime
        self.trajectories_dir = Path(
            trajectories_dir or Path(__file__).resolve().parents[3] / "data" / "trajectories"
        )
        self.logs: list[dict[str, Any]] = []
        self.latest_benchmark: dict[str, Any] = {}
        self.latest_state: dict[str, Any] = {}
        self.kb = KnowledgeBase()

    def push_log(self, category: str, message: str, data: dict[str, Any] | None = None) -> None:
        self.logs.append({"category": category, "message": message, "data": data or {}})
        if len(self.logs) > 300:
            del self.logs[:150]


def create_monitor_app(state: MonitorState | None = None) -> FastAPI:
    hub = state or MonitorState()
    app = FastAPI(title="StarDeep Valley Monitor", version="0.1.0")
    static_html = Path(__file__).parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return static_html.read_text(encoding="utf-8")

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        rt_status = hub.runtime.status_snapshot() if hub.runtime else {"status": "idle_no_runtime"}
        game_state = hub.latest_state
        if hub.runtime and hub.runtime.last_state is not None:
            game_state = hub.runtime.last_state.model_dump(mode="json")
        return {
            "runtime": rt_status,
            "game_state": game_state,
            "benchmark": hub.latest_benchmark,
            "modules": [
                {"id": "playground", "name": "Playground", "status": "phase0_ready"},
                {"id": "training_lab", "name": "Training Lab", "status": "reserved"},
                {"id": "experiment_center", "name": "Experiment Center", "status": "reserved"},
                {"id": "memory_explorer", "name": "Memory Explorer", "status": "reserved"},
                {"id": "imagination_lab", "name": "Imagination Lab", "status": "reserved"},
                {"id": "model_dataset_hub", "name": "Model & Dataset Hub", "status": "reserved"},
            ],
        }

    @app.get("/api/logs")
    def get_logs(limit: int = 80) -> dict[str, Any]:
        return {"logs": hub.logs[-max(1, min(300, limit)):]}

    @app.post("/api/control")
    def control(req: ControlRequest) -> dict[str, Any]:
        cmd = req.command.lower()
        if hub.runtime is not None:
            if cmd == "pause":
                hub.runtime.paused = True
            elif cmd == "resume":
                hub.runtime.paused = False
            elif cmd == "manual_on":
                hub.runtime.manual_override = True
            elif cmd == "manual_off":
                hub.runtime.manual_override = False
            elif cmd == "interrupt":
                hub.runtime.interrupt()
            else:
                raise HTTPException(status_code=400, detail=f"Unknown command: {cmd}")
        hub.push_log("control", f"Command executed: {cmd}", req.payload)
        return {"ok": True, "command": cmd, "runtime_attached": hub.runtime is not None}

    @app.get("/api/trajectories")
    def list_trajectories() -> dict[str, Any]:
        if not hub.trajectories_dir.exists():
            return {"trajectories": []}
        items = []
        for p in sorted(hub.trajectories_dir.glob("*.jsonl")):
            try:
                items.append(analyze_trajectory(p))
            except Exception as exc:
                items.append({"path": str(p), "error": str(exc)})
        return {"trajectories": items}

    @app.get("/api/knowledge")
    def get_knowledge() -> JSONResponse:
        return JSONResponse({"summary": hub.kb.to_natural_language(), "structured": hub.kb.data})

    return app
