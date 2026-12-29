"""Unified Model Registry, Checkpoint save/load, and SkillRegistry hot-swap helper."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

from stardeep.protocol import PROTOCOL_VERSION


@dataclass
class ModelMetadata:
    model_id: str
    skill_name: str
    arch: str
    version: str = "0.1.0"
    schema_version: str = PROTOCOL_VERSION
    seed: int = 0
    obs_dim: int = 0
    action_dim: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    train_steps: int = 0
    created_at: float = field(default_factory=time.time)
    config: dict[str, Any] = field(default_factory=dict)
    checkpoint_file: str = "weights.pt"


class ModelHub:
    """Manages versioned model checkpoints, metadata, and reproducible loading."""

    def __init__(self, root_dir: str | Path = "data/experiments/models") -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def model_dir(self, model_id: str) -> Path:
        return self.root_dir / model_id

    def save_checkpoint(
        self,
        metadata: ModelMetadata,
        state_dict: Any,
        *,
        optimizer_state: Any | None = None,
    ) -> Path:
        import torch

        mdir = self.model_dir(metadata.model_id)
        mdir.mkdir(parents=True, exist_ok=True)
        ckpt_path = mdir / metadata.checkpoint_file
        payload: dict[str, Any] = {
            "model_state": state_dict,
            "metadata": asdict(metadata),
        }
        if optimizer_state is not None:
            payload["optimizer_state"] = optimizer_state
        torch.save(payload, ckpt_path)
        (mdir / "metadata.json").write_text(
            json.dumps(asdict(metadata), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return ckpt_path

    def load_checkpoint(self, model_id: str, *, map_location: str = "cpu") -> tuple[ModelMetadata, dict[str, Any]]:
        import torch

        mdir = self.model_dir(model_id)
        meta_raw = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
        meta = ModelMetadata(**meta_raw)
        ckpt = torch.load(mdir / meta.checkpoint_file, map_location=map_location, weights_only=False)
        return meta, ckpt

    def list_models(self) -> list[dict[str, Any]]:
        items = []
        for p in sorted(self.root_dir.glob("*/metadata.json")):
            try:
                items.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items


def fishing_state_to_obs(state: Any) -> list[float]:
    """Canonical 6-dim normalized observation vector shared by sim, BC, RL, and real game."""
    f = state.fishing if hasattr(state, "fishing") else state
    if f is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    bar_h = max(1.0, float(f.bobber_bar_height))
    max_bar = max(1.0, 568.0 - bar_h)
    bar_center = float(f.bobber_bar_pos) + 0.5 * bar_h
    fish_center = float(f.bobber_pos) + 18.0
    return [
        float(f.bobber_pos) / 532.0,
        float(f.bobber_bar_pos) / max_bar,
        float(f.bobber_bar_speed) / 10.0,
        (fish_center - bar_center) / 568.0,
        float(f.distance_from_catching),
        1.0 if f.bobber_in_bar else 0.0,
    ]
