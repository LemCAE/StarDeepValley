"""Smoke test for FastAPI monitor endpoints without external HTTP server binding."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from stardeep.monitor import MonitorState, create_monitor_app


class TestMonitorApi(unittest.TestCase):
    def test_endpoints_and_control(self) -> None:
        app = create_monitor_app(MonitorState())
        client = TestClient(app)

        r_idx = client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("StarDeep Valley Monitor", r_idx.text)

        r_status = client.get("/api/status")
        self.assertEqual(r_status.status_code, 200)
        data = r_status.json()
        self.assertEqual(len(data["modules"]), 6)

        r_ctrl = client.post("/api/control", json={"command": "pause"})
        self.assertEqual(r_ctrl.status_code, 200)
        self.assertTrue(r_ctrl.json()["ok"])

        r_logs = client.get("/api/logs")
        self.assertEqual(r_logs.status_code, 200)
        self.assertEqual(len(r_logs.json()["logs"]), 1)

        r_kn = client.get("/api/knowledge")
        self.assertEqual(r_kn.status_code, 200)
        self.assertIn("crops", r_kn.json()["structured"])


if __name__ == "__main__":
    unittest.main()
