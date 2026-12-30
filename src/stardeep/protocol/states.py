"""Layered, versioned game state schemas with privileged-info isolation."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from stardeep.protocol.version import PROTOCOL_VERSION

# Keys that must never reach formal learning agents.
FORBIDDEN_AGENT_KEYS = frozenset({
    "rng_internal",
    "rng_seed",
    "future_events",
    "future_rng",
    "next_day_drops",
    "debug_only",
    "env_admin",
    "admin_token",
})


class ObservationScope(str, Enum):
    MINIMAL = "minimal"
    COMPACT = "compact"
    FISHING = "fishing"
    FARMING = "farming"
    MINE = "mine"
    SOCIAL = "social"
    FULL = "full"


class RunMode(str, Enum):
    REALTIME = "realtime"
    STEP = "step"
    FAST_FORWARD = "fast_forward"
    TURBO = "turbo"


class ItemStack(BaseModel):
    model_config = ConfigDict(extra="ignore")

    slot: int
    item_id: str
    name: str
    category: str = "other"
    quantity: int = 1
    quality: int = 0
    sell_price: int = 0
    is_tool: bool = False
    upgrade_level: int = 0


class SkillLevels(BaseModel):
    model_config = ConfigDict(extra="ignore")

    farming: int = 0
    fishing: int = 0
    foraging: int = 0
    mining: int = 0
    combat: int = 0
    farming_xp: int = 0
    fishing_xp: int = 0
    foraging_xp: int = 0
    mining_xp: int = 0
    combat_xp: int = 0


class PlayerState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "Farmer"
    location: str = "Farm"
    x: float = 0.0
    y: float = 0.0
    tile_x: int = 0
    tile_y: int = 0
    facing: int = 2  # 0=up, 1=right, 2=down, 3=left
    stamina: float = 270.0
    max_stamina: float = 270.0
    health: int = 100
    max_health: int = 100
    money: int = 500
    total_earnings: int = 0
    current_tool_index: int = 0
    active_tool: str | None = None
    using_tool: bool = False
    water_left: int | None = None
    is_moving: bool = False
    can_move: bool = True
    is_in_bed: bool = False
    passed_out: bool = False
    skills: SkillLevels = Field(default_factory=SkillLevels)
    inventory: list[ItemStack] = Field(default_factory=list)
    equipment: dict[str, str | None] = Field(default_factory=dict)


class WorldTimeState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    year: int = 1
    season: str = "spring"
    day_of_month: int = 1
    days_played: int = 1
    time_of_day: int = 600  # 600 = 6:00 AM, 2600 = 2:00 AM
    weather: str = "Sun"
    tomorrow_weather: str = "Sun"
    is_raining: bool = False
    daily_luck: float = 0.0
    is_outdoor: bool = True


class InteractableObject(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tile_x: int
    tile_y: int
    object_id: str
    name: str
    kind: str  # crop | forage | tree | stone | ore | machine | chest | door | npc | water
    interactable: bool = True
    properties: dict[str, Any] = Field(default_factory=dict)


class MapState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "Farm"
    width: int = 0
    height: int = 0
    origin_x: int = 0
    origin_y: int = 0
    passable_grid: list[list[int]] = Field(default_factory=list)  # 1=walkable, 0=blocked
    diggable_grid: list[list[int]] = Field(default_factory=list)  # 1=diggable soil, 0=not diggable
    refill_tiles: list[tuple[int, int]] = Field(default_factory=list)
    fishable_tiles: list[tuple[int, int]] = Field(default_factory=list)
    interactables: list[InteractableObject] = Field(default_factory=list)
    doors: list[dict[str, Any]] = Field(default_factory=list)
    warps: list[dict[str, Any]] = Field(default_factory=list)
    is_farm_house: bool = False
    bed_spot: tuple[int, int] | None = None
    bed_tiles: list[tuple[int, int]] = Field(default_factory=list)
    bed_bounds: list[int] = Field(default_factory=list)


class NpcState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    location: str
    tile_x: int
    tile_y: int
    facing: int = 2
    friendship_points: int = 0
    hearts: int = 0
    talked_today: bool = False
    gifts_today: int = 0
    known_schedule: str | None = None


class CropState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tile_x: int
    tile_y: int
    crop_id: str
    harvest_item_id: str = ""
    seed_id: str = ""
    name: str
    phase: int = 0
    days_in_phase: int = 0
    phase_days: list[int] = Field(default_factory=list)
    full_grown: bool = False
    fertilizer: str = ""
    days_to_harvest: int = 0
    watered: bool = False
    ready_to_harvest: bool = False
    dead: bool = False


class MachineState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tile_x: int
    tile_y: int
    name: str
    held_item: str | None = None
    minutes_remaining: int = 0
    ready_for_harvest: bool = False


class BuildingState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    building_type: str
    tile_x: int
    tile_y: int
    width: int = 1
    height: int = 1


class FarmState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tilled_tiles: list[tuple[int, int]] = Field(default_factory=list)
    watered_tiles: list[tuple[int, int]] = Field(default_factory=list)
    crops: list[CropState] = Field(default_factory=list)
    sprinklers: list[tuple[int, int, str]] = Field(default_factory=list)
    machines: list[MachineState] = Field(default_factory=list)
    buildings: list[BuildingState] = Field(default_factory=list)
    shipping_bin_location: tuple[int, int] | None = None
    farmhouse_entry: tuple[int, int] | None = None
    shipping_bin_value: int = 0
    shipping_bin_items: list[dict[str, Any]] = Field(default_factory=list)


class FishingState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    active: bool = False
    casting: bool = False
    timing_cast: bool = False
    casted_in_air: bool = False
    is_fishing: bool = False
    nibbling: bool = False
    hit: bool = False
    fish_caught: bool = False
    showing_treasure: bool = False
    reeling: bool = False
    bobber_tile_x: int = -1
    bobber_tile_y: int = -1
    bobber_pos: float = 0.0          # fish vertical position [0..568]
    bobber_bar_pos: float = 0.0      # top of green bar [0..568 - bar_height]
    bobber_bar_height: int = 96
    bobber_bar_speed: float = 0.0
    distance_from_catching: float = 0.0  # [0.0..1.0], >=1.0 caught, <=0.0 escaped
    bobber_in_bar: bool = False
    fish_id: str | None = None
    fish_name: str | None = None
    difficulty: float = 0.0
    motion_type: str = "mixed"       # mixed | dart | smooth | sink | floater
    treasure_present: bool = False
    treasure_pos: float = 0.0
    treasure_catch_level: float = 0.0
    treasure_caught: bool = False
    perfect: bool = True
    which_bobber: str | None = None
    elapsed_ticks: int = 0


class MonsterState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    monster_id: str
    name: str
    tile_x: float
    tile_y: float
    health: int
    max_health: int
    damage: int = 0


class MineState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    in_mine: bool = False
    mine_level: int = 0
    ladder_found: bool = False
    ladder_tile: tuple[int, int] | None = None
    monsters: list[MonsterState] = Field(default_factory=list)
    ore_nodes: list[InteractableObject] = Field(default_factory=list)


class MenuState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    active_menu: str | None = None
    is_dialogue: bool = False
    is_question: bool = False
    is_shop: bool = False
    is_title_screen: bool = False
    is_shipping_screen: bool = False
    is_level_up: bool = False
    is_save_menu: bool = False
    dialogue_text: str = ""
    selected_response: int = -1
    transitioning: bool = False
    safety_timer: int = 0
    question_finish_pause_timer: int = 0
    choices: list[str] = Field(default_factory=list)
    choice_keys: list[str] = Field(default_factory=list)
    shop_id: str = ""
    shop_currency: int = 0
    shop_items: list[dict[str, Any]] = Field(default_factory=list)
    shipping_intro_done: bool = False
    shipping_intro_timer: int = 0
    shipping_outro: bool = False
    shipping_saved_yet: bool = False
    shipping_totals: list[int] = Field(default_factory=list)
    shipping_items: list[dict[str, Any]] = Field(default_factory=list)
    level_up_is_active: bool = False
    level_up_profession_chooser: bool = False
    level_up_timer: int = 0
    save_complete_pause: int = 0
    save_quit: bool = False


class QuestState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    quest_id: str
    title: str
    quest_type: str
    progress: str = ""
    completed: bool = False


class EventState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    in_event: bool = False
    event_id: str | None = None
    skippable: bool = False


class GameState(BaseModel):
    """Unified game state snapshot with optional scope-filtered sub-states."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = PROTOCOL_VERSION
    tick: int = 0
    run_mode: RunMode = RunMode.STEP
    paused: bool = True
    observation_scope: ObservationScope = ObservationScope.COMPACT
    player: PlayerState = Field(default_factory=PlayerState)
    time: WorldTimeState = Field(default_factory=WorldTimeState)
    map: MapState | None = None
    npcs: list[NpcState] = Field(default_factory=list)
    farm: FarmState | None = None
    fishing: FishingState | None = None
    mine: MineState | None = None
    menu: MenuState = Field(default_factory=MenuState)
    quests: list[QuestState] = Field(default_factory=list)
    event: EventState = Field(default_factory=EventState)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def project(self, scope: ObservationScope) -> "GameState":
        """Return a scoped copy so models only receive what they need."""
        if scope == ObservationScope.FULL:
            return self.model_copy(update={"observation_scope": scope, "metadata": sanitize_dict_for_agent(self.metadata)}, deep=True)

        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "tick": self.tick,
            "run_mode": self.run_mode,
            "paused": self.paused,
            "observation_scope": scope,
            "player": self.player.model_copy(deep=True),
            "time": self.time.model_copy(deep=True),
            "menu": self.menu.model_copy(deep=True),
            "event": self.event.model_copy(deep=True),
            "metadata": sanitize_dict_for_agent(self.metadata),
        }
        if scope == ObservationScope.MINIMAL:
            # Strip full inventory details in minimal view to keep observations compact
            data["player"].inventory = []
            return GameState(**data)
        if scope == ObservationScope.COMPACT:
            data["fishing"] = self.fishing.model_copy(deep=True) if self.fishing else None
            data["quests"] = [q.model_copy(deep=True) for q in self.quests]
            return GameState(**data)
        if scope == ObservationScope.FISHING:
            data["fishing"] = self.fishing.model_copy(deep=True) if self.fishing else FishingState()
            return GameState(**data)
        if scope == ObservationScope.FARMING:
            data["farm"] = self.farm.model_copy(deep=True) if self.farm else FarmState()
            data["map"] = self.map.model_copy(deep=True) if self.map else None
            return GameState(**data)
        if scope == ObservationScope.MINE:
            data["mine"] = self.mine.model_copy(deep=True) if self.mine else MineState()
            data["map"] = self.map.model_copy(deep=True) if self.map else None
            return GameState(**data)
        if scope == ObservationScope.SOCIAL:
            data["npcs"] = [n.model_copy(deep=True) for n in self.npcs]
            data["quests"] = [q.model_copy(deep=True) for q in self.quests]
            return GameState(**data)
        return GameState(**data)


def parse_wire_state(raw: dict[str, Any]) -> GameState:
    """Validate live bridge state without silently filling missing critical fields."""
    if not isinstance(raw, dict):
        raise ValueError("Wire state must be a dict")
    if "tick" not in raw:
        raise ValueError("Missing required field: tick")
    meta = raw.get("metadata")
    if not isinstance(meta, dict) or "world_ready" not in meta:
        raise ValueError("Missing required field: metadata.world_ready")
    if meta["world_ready"]:
        player = raw.get("player")
        if not isinstance(player, dict):
            raise ValueError("Missing required object: player")
        for key in ("name", "location", "money", "stamina", "max_stamina", "tile_x", "tile_y", "facing", "can_move"):
            if key not in player or player[key] is None:
                raise ValueError(f"Missing required field: player.{key}")
        time_obj = raw.get("time")
        if not isinstance(time_obj, dict):
            raise ValueError("Missing required object: time")
        for key in ("year", "season", "day_of_month", "days_played", "time_of_day", "weather"):
            if key not in time_obj or time_obj[key] is None:
                raise ValueError(f"Missing required field: time.{key}")
        if not isinstance(raw.get("menu"), dict):
            raise ValueError("Missing required object: menu")
    return GameState.model_validate(raw)


def sanitize_dict_for_agent(raw: dict[str, Any]) -> dict[str, Any]:
    """Recursively strip any privileged/future-RNG keys from agent-visible dicts."""
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if key in FORBIDDEN_AGENT_KEYS:
            continue
        if isinstance(value, dict):
            clean[key] = sanitize_dict_for_agent(value)
        elif isinstance(value, list):
            clean[key] = [sanitize_dict_for_agent(v) if isinstance(v, dict) else v for v in value]
        else:
            clean[key] = value
    return clean
