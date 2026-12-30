"""Versioned Python client for StarDeepBridge with heartbeat, retry, batch, and events."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from stardeep.client.transport import TcpNdjsonTransport, Transport
from stardeep.protocol import (
    PROTOCOL_VERSION,
    ActionResult,
    AdminCommand,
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

logger = logging.getLogger(__name__)


class BridgeError(RuntimeError):
    """Raised when the bridge returns an error response or protocol mismatch."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class StarDeepBridgeClient:
    """Thread-safe client communicating with the C# SMAPI bridge or loopback mock server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 17890,
        timeout: float = 5.0,
        max_reconnect_attempts: int = 5,
        reconnect_backoff: float = 0.25,
        transport: Transport | None = None,
        on_event: Callable[[GameEvent], None] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_backoff = reconnect_backoff
        self._transport: Transport = transport or TcpNdjsonTransport(host, port, timeout)
        self._lock = threading.RLock()
        self._on_event = on_event
        self.bridge_info: dict[str, Any] = {}
        self.recent_events: list[GameEvent] = []
        self._event_log: list[GameEvent] = []
        self._seen_event_keys: set[tuple[int, str]] = set()
        self._last_event_seq: int = 0
        self.rtt_samples_ms: list[float] = []

    @property
    def connected(self) -> bool:
        return self._transport.connected

    def connect(self) -> dict[str, Any]:
        with self._lock:
            self._transport.connect()
            resp = self._send_once(ProtocolRequest(type=MessageType.HELLO))
            if not resp.ok:
                raise BridgeError(resp.error_code or "HELLO_FAILED", resp.error_message or "Handshake failed")
            remote_ver = str(resp.payload.get("bridge_version", resp.protocol_version))
            if not is_compatible(remote_ver, PROTOCOL_VERSION):
                raise BridgeError("VERSION_MISMATCH", f"Remote {remote_ver} != local {PROTOCOL_VERSION}")
            self.bridge_info = dict(resp.payload)
            return self.bridge_info

    def close(self) -> None:
        with self._lock:
            self._transport.close()

    def __enter__(self) -> "StarDeepBridgeClient":
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _send_once(self, req: ProtocolRequest) -> ProtocolResponse:
        t0 = time.perf_counter()
        raw = self._transport.send_and_receive(encode_ndjson(req))
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        self.rtt_samples_ms.append(rtt_ms)
        if len(self.rtt_samples_ms) > 2000:
            del self.rtt_samples_ms[:1000]
        data = decode_ndjson(raw)
        resp = ProtocolResponse.model_validate(data)
        for ev in resp.events:
            self.recent_events.append(ev)
            if len(self.recent_events) > 512:
                del self.recent_events[:256]
            key = (ev.seq, ev.event_id)
            if key not in self._seen_event_keys:
                self._seen_event_keys.add(key)
                self._event_log.append(ev)
                if ev.seq > self._last_event_seq:
                    self._last_event_seq = ev.seq
                if len(self._event_log) > 4096:
                    drop = self._event_log[:1024]
                    for old in drop:
                        self._seen_event_keys.discard((old.seq, old.event_id))
                    del self._event_log[:1024]
            if self._on_event is not None:
                self._on_event(ev)
        return resp

    def event_cursor(self) -> int:
        with self._lock:
            return self._last_event_seq if self._last_event_seq > 0 else len(self._event_log)

    def get_events_since(self, cursor: int) -> list[GameEvent]:
        with self._lock:
            if any(ev.seq > 0 for ev in self._event_log):
                return [ev for ev in self._event_log if ev.seq > cursor]
            return list(self._event_log[cursor:])

    def get_state_strict(self, scope: ObservationScope = ObservationScope.COMPACT) -> GameState:
        from stardeep.protocol import parse_wire_state
        resp = self.request(ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": scope.value}))
        if not resp.ok:
            raise BridgeError(resp.error_code or "STATE_ERROR", resp.error_message or "")
        return parse_wire_state(resp.payload).project(scope)

    def request(self, req: ProtocolRequest, *, reconnect: bool = True) -> ProtocolResponse:
        with self._lock:
            attempts = self.max_reconnect_attempts if reconnect else 1
            last_exc: Exception | None = None
            for i in range(max(1, attempts)):
                try:
                    if not self._transport.connected:
                        self._transport.connect()
                    return self._send_once(req)
                except (ConnectionError, OSError, TimeoutError) as exc:
                    last_exc = exc
                    self._transport.close()
                    if i + 1 >= attempts:
                        break
                    sleep_s = self.reconnect_backoff * (2 ** min(i, 4))
                    logger.warning("Bridge request failed (%s); retry %d/%d in %.2fs", exc, i + 1, attempts, sleep_s)
                    time.sleep(sleep_s)
            raise ConnectionError(f"Bridge unreachable after {attempts} attempts: {last_exc}")

    def heartbeat(self) -> bool:
        try:
            resp = self.request(ProtocolRequest(type=MessageType.HEARTBEAT), reconnect=False)
            return resp.ok
        except (ConnectionError, OSError, TimeoutError):
            return False

    def get_state(self, scope: ObservationScope = ObservationScope.COMPACT) -> GameState:
        resp = self.request(ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": scope.value}))
        if not resp.ok:
            raise BridgeError(resp.error_code or "STATE_ERROR", resp.error_message or "")
        return GameState.model_validate(resp.payload).project(scope)

    def get_full_map(self) -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.GET_FULL_MAP))
        if not resp.ok:
            raise BridgeError(resp.error_code or "MAP_ERROR", resp.error_message or "")
        return resp.payload

    def submit_action(self, action: AgentAction) -> ActionResult:
        resp = self.request(
            ProtocolRequest(type=MessageType.SUBMIT_ACTION, payload=action.model_dump(mode="json"))
        )
        if not resp.ok:
            raise BridgeError(resp.error_code or "ACTION_ERROR", resp.error_message or "")
        return ActionResult.model_validate(resp.payload)

    def batch(self, requests: list[ProtocolRequest]) -> list[ProtocolResponse]:
        resp = self.request(
            ProtocolRequest(
                type=MessageType.BATCH,
                payload={"requests": [r.model_dump(mode="json") for r in requests]},
            )
        )
        if not resp.ok:
            raise BridgeError(resp.error_code or "BATCH_ERROR", resp.error_message or "")
        raw_list = resp.payload.get("responses", [])
        return [ProtocolResponse.model_validate(item) for item in raw_list]

    def pause(self) -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.PAUSE))
        if not resp.ok:
            raise BridgeError(resp.error_code or "PAUSE_ERROR", resp.error_message or "")
        return resp.payload

    def resume(self) -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.RESUME))
        if not resp.ok:
            raise BridgeError(resp.error_code or "RESUME_ERROR", resp.error_message or "")
        return resp.payload

    def step_ticks(self, ticks: int = 1) -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.STEP, payload={"ticks": int(ticks)}))
        if not resp.ok:
            raise BridgeError(resp.error_code or "STEP_ERROR", resp.error_message or "")
        return resp.payload

    def step_until_event(
        self,
        *,
        max_ticks: int = 600,
        stop_on: list[str] | None = None,
        target_time_of_day: int = -1,
        scope: ObservationScope = ObservationScope.FARMING,
        include_state: bool = True,
        suppress_draw: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_ticks": int(max_ticks),
            "stop_on": list(stop_on or []),
            "target_time_of_day": int(target_time_of_day),
            "scope": scope.value,
            "include_state": bool(include_state),
            "suppress_draw": bool(suppress_draw),
        }
        resp = self.request(ProtocolRequest(type=MessageType.STEP_UNTIL_EVENT, payload=payload))
        if not resp.ok:
            raise BridgeError(resp.error_code or "STEP_EVENT_ERROR", resp.error_message or "")
        out = dict(resp.payload)
        if include_state and out.get("state") is not None:
            out["state"] = GameState.model_validate(out["state"]).project(scope)
        return out

    def set_mode(self, mode: RunMode, speed_multiplier: int = 1, skip_draw_every_n: int = 0) -> dict[str, Any]:
        resp = self.request(
            ProtocolRequest(
                type=MessageType.SET_MODE,
                payload={
                    "mode": mode.value,
                    "speed_multiplier": speed_multiplier,
                    "skip_draw_every_n": skip_draw_every_n,
                },
            )
        )
        if not resp.ok:
            raise BridgeError(resp.error_code or "MODE_ERROR", resp.error_message or "")
        return resp.payload

    def reset(self, scenario: str = "spring_day1_standard") -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.RESET, payload={"scenario": scenario}))
        if not resp.ok:
            raise BridgeError(resp.error_code or "RESET_ERROR", resp.error_message or "")
        return resp.payload

    def send_admin(self, command: AdminCommand) -> dict[str, Any]:
        resp = self.request(
            ProtocolRequest(type=MessageType.ADMIN, payload=command.model_dump(mode="json"))
        )
        if not resp.ok:
            raise BridgeError(resp.error_code or "ADMIN_ERROR", resp.error_message or "")
        return resp.payload

    def metrics(self) -> dict[str, Any]:
        resp = self.request(ProtocolRequest(type=MessageType.METRICS))
        if not resp.ok:
            raise BridgeError(resp.error_code or "METRICS_ERROR", resp.error_message or "")
        return resp.payload
