"""Versioned TCP/NDJSON protocol envelopes and helpers."""

from __future__ import annotations

from enum import Enum
import time
from typing import Any
from uuid import uuid4

import orjson
from pydantic import BaseModel, ConfigDict, Field, field_validator

from stardeep.protocol.version import PROTOCOL_VERSION


class MessageType(str, Enum):
    HELLO = "hello"
    HEARTBEAT = "heartbeat"
    GET_STATE = "get_state"
    GET_FULL_MAP = "get_full_map"
    SUBMIT_ACTION = "submit_action"
    BATCH = "batch"
    PAUSE = "pause"
    RESUME = "resume"
    STEP = "step"
    STEP_UNTIL_EVENT = "step_until_event"
    RESET = "reset"
    SET_MODE = "set_mode"
    ADMIN = "admin"
    EVENT_PUSH = "event_push"
    METRICS = "metrics"


class GameEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = PROTOCOL_VERSION
    event_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    seq: int = 0
    event_type: str
    tick: int = 0
    timestamp: float = Field(default_factory=time.time)
    payload: dict[str, Any] = Field(default_factory=dict)


class ProtocolRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    protocol_version: str = PROTOCOL_VERSION
    request_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    type: MessageType
    timestamp: float = Field(default_factory=time.time)
    payload: dict[str, Any] = Field(default_factory=dict)


class ProtocolResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    protocol_version: str = PROTOCOL_VERSION
    request_id: str
    ok: bool = True
    error_code: str | None = None
    error_message: str | None = None
    timestamp: float = Field(default_factory=time.time)
    payload: dict[str, Any] = Field(default_factory=dict)
    events: list[GameEvent] = Field(default_factory=list)

    @field_validator("payload", mode="before")
    @classmethod
    def coerce_null_payload(cls, value: Any) -> Any:
        return {} if value is None else value


def encode_ndjson(obj: BaseModel | dict[str, Any]) -> bytes:
    """Serialize a message into one UTF-8 NDJSON line."""
    data = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
    return orjson.dumps(data) + b"\n"


def decode_ndjson(raw: bytes | str) -> dict[str, Any]:
    """Parse one NDJSON line into a dictionary."""
    return orjson.loads(raw)
