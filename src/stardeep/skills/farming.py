"""A closed-loop option for one parsnip plot on clear, level farmland."""
from stardeep.protocol import AgentAction
from stardeep.skills.base import Skill

SEED = "(O)472"
HOE = "(T)Hoe"
CAN = "(T)WateringCan"


def seed_count(state):
    return sum(i.quantity for i in state.player.inventory if i.item_id == SEED)


def plot_phase(state, tile):
    """Next missing operation. Never overwrite or claim another crop."""
    farm = state.farm
    crop = next((c for c in farm.crops if (c.tile_x,c.tile_y)==tile), None)
    if crop and (crop.dead or crop.crop_id != "24"):
        return "occupied"
    if crop is None:
        return "plant" if tile in farm.tilled_tiles else "till"
    return "done" if crop.watered and tile in farm.watered_tiles else "water"


class ParsnipPlot(Skill):
    logical_name = "parsnip_plot"
    impl_name = "SouthApproach"

    def __init__(self, target=None):
        self.reset({"target":target})

    def reset(self, params=None):
        super().reset(params)
        self.target = tuple(self._params.get("target") or ())
        self.start = None
        self.attempts = {"till":0, "plant":0, "water":0}
        self.moves = 0

    def can_initiate(self, state):
        p = state.player
        if (len(self.target)!=2 or p.location!="Farm" or not state.farm or state.event.in_event
                or state.menu.active_menu or not p.can_move or p.using_tool):
            return False
        phase = plot_phase(state,self.target)
        if phase in ("done","occupied"):
            return False
        ids = {i.item_id for i in p.inventory}
        needs_water = self.target not in state.farm.watered_tiles
        return ((phase!="till" or HOE in ids) and (phase=="water" or seed_count(state)>0)
                and (not needs_water or (CAN in ids and (p.water_left or 0)>0))
                and p.stamina >= 2*(int(phase=="till")+int(needs_water)))

    def is_terminated(self, state):
        if not self.target or not state.farm or state.player.location!="Farm":
            return True,False,"missing_plot"
        if state.event.in_event or state.menu.active_menu:
            return True,False,"interrupted"
        if self.start is not None and state.tick-self.start>=360:
            return True,False,"timeout"
        if state.player.using_tool or not state.player.can_move:
            return False,False,""
        phase = plot_phase(state,self.target)
        if phase=="done":
            return True,True,"watered_crop"
        if phase=="occupied" or not self.can_initiate(state):
            return True,False,phase if phase=="occupied" else "missing_resources"
        if self.attempts[phase]>=2:
            return True,False,"failed_"+phase
        if self.moves>=10:
            return True,False,"blocked"
        return False,False,""

    def select_action(self, state):
        if self.start is None:
            self.start = state.tick
        p = state.player
        if p.using_tool or not p.can_move:
            return AgentAction(action_type="noop")
        x,y = self.target
        # Aim at the center of the tile immediately south. Reobserve after each axis.
        for delta,pos,neg in ((64*x-p.x,1,3),(64*(y+1)+16-p.y,2,0)):
            if abs(delta)>3:
                self.moves += 1
                return AgentAction(action_type="move",params={"direction":pos if delta>0 else neg},
                                   repeat_ticks=min(72,max(1,round(abs(delta)/5.28))))
        if p.facing!=0:
            return AgentAction(action_type="face",params={"direction":0})
        phase = plot_phase(state,self.target)
        item = {"till":HOE,"plant":SEED,"water":CAN}[phase]
        slot = next(i.slot for i in p.inventory if i.item_id==item)
        if p.current_tool_index!=slot:
            return AgentAction(action_type="select_slot",params={"slot":slot})
        self.attempts[phase] += 1
        if phase=="plant":
            return AgentAction(action_type="plant_seed")
        # Poll after the measured animation length. Completion still requires a state change.
        return AgentAction(action_type="use_tool",repeat_ticks=31 if phase=="till" else 42)
