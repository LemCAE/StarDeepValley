"""Loopback TCP/NDJSON mock server implementing protocol v0.1.0 for testing & benchmarking.

Uses FishingMicroSimulator internally so agents can execute full fishing skills over the
real TCP protocol without launching Stardew Valley. Explicitly reports `is_mock: true`
so benchmark reports never confuse loopback results with real-game performance.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

from stardeep.protocol import (
    PROTOCOL_VERSION,
    ActionLevel,
    ActionResult,
    AgentAction,
    GameEvent,
    GameState,
    MessageType,
    ObservationScope,
    ProtocolRequest,
    ProtocolResponse,
    RunMode,
    decode_ndjson,
    encode_ndjson,
    is_compatible,
)
from stardeep.protocol.states import FarmState, CropState, ItemStack, NpcState
from stardeep.sim.fishing_micro import FishingConfig, FishingMicroSimulator


class MockBridgeServer:
    """In-process TCP/NDJSON server mirroring StarDeepBridge behavior."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        seed: int = 42,
        privileged_channel_enabled: bool = True,
    ) -> None:
        self.host = host
        self.requested_port = port
        self.port = port
        self.seed = seed
        self.privileged_channel_enabled = privileged_channel_enabled

        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._events: list[GameEvent] = []
        self._reset_state(seed=seed)

    def _reset_state(self, seed: int) -> None:
        self._fish_sim = FishingMicroSimulator(FishingConfig(difficulty=42.0, fishing_level=2), seed=seed)
        self._state = GameState(
            tick=0,
            run_mode=RunMode.STEP,
            paused=True,
            observation_scope=ObservationScope.FULL,
            fishing=self._fish_sim.state.model_copy(deep=True),
            farm=FarmState(
                crops=[
                    CropState(tile_x=10, tile_y=10, crop_id="24", name="Parsnip", phase=2, watered=True),
                ],
                shipping_bin_value=0,
            ),
            npcs=[NpcState(name="Robin", location="Town", tile_x=20, tile_y=20, hearts=1)],
            metadata={"is_mock": True, "world_ready": True, "rng_internal": "SHOULD_BE_STRIPPED"},
        )
        self._state.player.location = "Beach"
        self._state.player.active_tool = "Bamboo Pole"
        self._state.player.inventory = [
            ItemStack(slot=0, item_id="(T)BambooPole", name="Bamboo Pole", is_tool=True),
            ItemStack(slot=1, item_id="(O)472", name="Parsnip Seeds", quantity=15, sell_price=10),
        ]
        self._holding_reel = False
        self._speed_multiplier = 1
        self._skip_draw_every_n = 0
        self._events.clear()

    def start(self) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.requested_port))
        srv.listen(8)
        srv.settimeout(0.2)
        self._sock = srv
        self.port = srv.getsockname()[1]
        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "MockBridgeServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def _accept_loop(self) -> None:
        while not self._stop.is_set() and self._sock is not None:
            try:
                conn, _ = self._sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        buf = bytearray()
        try:
            with conn:
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while b"\n" in buf:
                        nl = buf.find(b"\n")
                        line = bytes(buf[:nl])
                        del buf[: nl + 1]
                        if not line.strip():
                            continue
                        req = ProtocolRequest.model_validate(decode_ndjson(line))
                        resp = self._dispatch(req)
                        conn.sendall(encode_ndjson(resp))
        except OSError:
            pass

    def _advance_ticks(self, ticks: int) -> None:
        for _ in range(max(0, ticks)):
            self._state.tick += 1
            if self._state.fishing and self._state.fishing.active and self._state.fishing.reeling:
                fstate, _, term, trunc, info = self._fish_sim.step(self._holding_reel)
                self._state.fishing = fstate
                if term or trunc:
                    if info.get("caught"):
                        self._state.player.money += 65
                        self._state.player.skills.fishing_xp += 18
                        self._events.append(
                            GameEvent(
                                event_type="fish_caught",
                                tick=self._state.tick,
                                payload={"fish": fstate.fish_id, "perfect": info.get("perfect", False)},
                            )
                        )
                    else:
                        self._events.append(
                            GameEvent(
                                event_type="fish_escaped",
                                tick=self._state.tick,
                                payload={"fish": fstate.fish_id},
                            )
                        )

    def _drain_events(self) -> list[GameEvent]:
        evs = list(self._events)
        self._events.clear()
        return evs

    def _dispatch(self, req: ProtocolRequest) -> ProtocolResponse:
        if not is_compatible(req.protocol_version, PROTOCOL_VERSION):
            return ProtocolResponse(
                request_id=req.request_id,
                ok=False,
                error_code="VERSION_MISMATCH",
                error_message=f"Incompatible version {req.protocol_version}",
            )

        with self._lock:
            t = req.type
            if t == MessageType.HEARTBEAT:
                return ProtocolResponse(request_id=req.request_id, payload={"status": "alive", "is_mock": True})
            if t == MessageType.HELLO:
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload={
                        "bridge_version": PROTOCOL_VERSION,
                        "smapi_version": "mock",
                        "game_version": "mock-1.6.15",
                        "is_mock": True,
                        "privileged_channel_enabled": self.privileged_channel_enabled,
                        "save_isolated": True,
                        "run_mode": self._state.run_mode.value,
                    },
                )
            if t == MessageType.GET_STATE:
                scope_str = str(req.payload.get("scope", "compact"))
                scope = ObservationScope(scope_str)
                proj = self._state.project(scope)
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload=proj.model_dump(mode="json"),
                    events=self._drain_events(),
                )
            if t == MessageType.SUBMIT_ACTION:
                try:
                    action = AgentAction.model_validate(req.payload)
                except Exception as exc:
                    return ProtocolResponse(
                        request_id=req.request_id,
                        ok=False,
                        error_code="FORBIDDEN_ACTION",
                        error_message=str(exc),
                    )
                if action.action_type == "hold_reel":
                    self._holding_reel = bool(action.params.get("hold", False))
                    self._advance_ticks(action.repeat_ticks)
                elif action.action_type == "cast_rod":
                    self._fish_sim.reset(seed=self.seed + self._state.tick)
                    self._state.fishing = self._fish_sim.state.model_copy(deep=True)
                    self._state.player.stamina = max(0.0, self._state.player.stamina - 8.0)
                    self._advance_ticks(1)
                elif action.action_type == "move":
                    d = int(action.params.get("direction", 2))
                    if d == 0:
                        self._state.player.tile_y -= 1
                    elif d == 1:
                        self._state.player.tile_x += 1
                    elif d == 2:
                        self._state.player.tile_y += 1
                    elif d == 3:
                        self._state.player.tile_x -= 1
                    self._state.player.facing = d
                    self._advance_ticks(action.repeat_ticks)
                elif action.action_type == "noop":
                    self._advance_ticks(action.repeat_ticks)
                elif action.action_type == "use_tool":
                    self._state.player.stamina = max(0.0, self._state.player.stamina - 2.0)
                    self._advance_ticks(action.repeat_ticks)
                else:
                    return ProtocolResponse(
                        request_id=req.request_id, ok=False, error_code="UNKNOWN_ACTION",
                        error_message=f"Mock does not implement {action.action_type}",
                    )
                res = ActionResult(
                    action_id=action.action_id,
                    ok=True,
                    level=action.level,
                    action_type=action.action_type,
                    ticks_elapsed=action.repeat_ticks,
                    message="ok",
                )
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload=res.model_dump(mode="json"),
                    events=self._drain_events(),
                )
            if t == MessageType.PAUSE:
                self._state.paused = True
                self._events.append(GameEvent(event_type="paused", tick=self._state.tick))
                return ProtocolResponse(request_id=req.request_id, payload={"paused": True}, events=self._drain_events())
            if t == MessageType.RESUME:
                self._state.paused = False
                self._events.append(GameEvent(event_type="resumed", tick=self._state.tick))
                return ProtocolResponse(request_id=req.request_id, payload={"paused": False}, events=self._drain_events())
            if t == MessageType.STEP:
                n = max(1, int(req.payload.get("ticks", 1)))
                self._advance_ticks(n)
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload={"queued_ticks": n, "tick": self._state.tick},
                    events=self._drain_events(),
                )
            if t == MessageType.SET_MODE:
                mode = RunMode(str(req.payload.get("mode", "step")))
                self._state.run_mode = mode
                self._speed_multiplier = int(req.payload.get("speed_multiplier", 1))
                self._skip_draw_every_n = int(req.payload.get("skip_draw_every_n", 0))
                self._state.paused = mode == RunMode.STEP
                self._events.append(GameEvent(event_type="mode_changed", tick=self._state.tick, payload={"mode": mode.value}))
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload={
                        "mode": mode.value,
                        "speed_multiplier": self._speed_multiplier,
                        "skip_draw_every_n": self._skip_draw_every_n,
                        "paused": self._state.paused,
                    },
                    events=self._drain_events(),
                )
            if t == MessageType.RESET:
                if not self.privileged_channel_enabled:
                    return ProtocolResponse(
                        request_id=req.request_id,
                        ok=False,
                        error_code="PRIVILEGED_DISABLED",
                        error_message="Privileged reset disabled.",
                    )
                seed = int(req.payload.get("seed", self.seed))
                self._reset_state(seed=seed)
                self._events.append(GameEvent(event_type="reset_completed", tick=0, payload={"seed": seed}))
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload={"reset": True, "seed": seed, "is_mock": True},
                    events=self._drain_events(),
                )
            if t == MessageType.METRICS:
                return ProtocolResponse(
                    request_id=req.request_id,
                    payload={
                        "mode": self._state.run_mode.value,
                        "paused": self._state.paused,
                        "logic_ticks_total": self._state.tick,
                        "speed_multiplier": self._speed_multiplier,
                        "skip_draw_every_n": self._skip_draw_every_n,
                        "is_mock": True,
                        "timestamp": time.time(),
                    },
                )
            if t == MessageType.BATCH:
                responses = []
                for sub_raw in req.payload.get("requests", []):
                    sub_req = ProtocolRequest.model_validate(sub_raw)
                    responses.append(self._dispatch(sub_req).model_dump(mode="json"))
                return ProtocolResponse(request_id=req.request_id, payload={"responses": responses})

            return ProtocolResponse(
                request_id=req.request_id,
                ok=False,
                error_code="UNKNOWN_MESSAGE",
                error_message=f"Unsupported message type {t}",
            )
