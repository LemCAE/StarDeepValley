"""Launch the lightweight local FastAPI monitor dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn

from stardeep.monitor import MonitorState, create_monitor_app


def main() -> None:
    parser = argparse.ArgumentParser(description="StarDeep Valley Monitor Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()
    app = create_monitor_app(MonitorState())
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
