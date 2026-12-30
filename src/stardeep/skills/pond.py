"""Observation-driven crop and pond interactions for the east farm lab."""
from stardeep.protocol import AgentAction
from stardeep.sim.pond import AREA, HARVEST, POND, SEEDS, walk
from stardeep.skills.base import Skill
from stardeep.skills.farming import CAN, HOE


def obstacles(s):
    m = s.map
    blocked = set()
    for x,y in AREA:
        u,v = x-m.origin_x,y-m.origin_y
        if not (0<=u<m.width and 0<=v<m.height):
            raise ValueError("Need a map covering the lab")
        if not m.passable_grid[v][u]:
            blocked.add((x,y))
    return frozenset(blocked)


def seed_stocks(s):
    return tuple(sum(i.quantity for i in s.player.inventory if i.item_id=="(O)"+k) for k in SEEDS)


class PondJob(Skill):
    logical_name = "pond_job"
    impl_name = "ObservedApproach"

    def __init__(self):
        self.reset()

    def reset(self,params=None):
        super().reset(params)
        self.stance = tuple(self._params.get("stance",()))
        self.kind = self._params.get("crop")
        self.refill = self.stance==POND
        self.attempts = {}
        self.moves = 0
        self.initial = None

    def phase(self,s):
        if self.refill:
            return "done" if s.player.water_left==40 else "refill"
        x,y = self.stance
        tile = (x,y-1)
        crop = next((c for c in s.farm.crops if (c.tile_x,c.tile_y)==tile),None)
        if not crop:
            return "plant" if tile in s.farm.tilled_tiles else "till"
        if crop.dead or crop.crop_id!=HARVEST[self.kind]:
            return "occupied"
        return "done" if crop.watered and tile in s.farm.watered_tiles else "water"

    def can_initiate(self,s):
        p = s.player
        if (self.stance not in AREA or not s.map or not s.farm or p.location!="Farm"
                or p.using_tool or not p.can_move or s.event.in_event or s.menu.active_menu
                or self.stance in obstacles(s)):
            return False
        ids = {i.item_id for i in p.inventory}
        if CAN not in ids or p.water_left is None:
            return False
        if self.refill:
            return (70,30) in s.map.refill_tiles and p.water_left<40
        if self.kind not in range(len(SEEDS)):
            return False
        phase = self.phase(s)
        return (phase not in ("occupied","done") and p.water_left>0
                and (phase!="till" or HOE in ids)
                and (phase=="water" or seed_stocks(s)[self.kind]>0)
                and p.stamina>=(4 if phase=="till" else 2))

    def is_terminated(self,s):
        if not s.farm or not s.map or s.player.location!="Farm" or s.menu.active_menu or s.event.in_event:
            return True,False,"interrupted"
        if self.initial is not None and s.tick-self.initial>=360:
            return True,False,"timeout"
        if s.player.using_tool or not s.player.can_move:
            return False,False,""
        phase = self.phase(s)
        if phase=="done":
            return True,True,"refilled" if self.refill else "planted_and_watered"
        if not self.can_initiate(s):
            return True,False,"precondition_lost"
        if self.moves>=12 or self.attempts.get(phase,0)>=2:
            return True,False,"blocked_or_missed"
        return False,False,""

    def select_action(self,s):
        if self.initial is None:
            self.initial = s.tick
        p = s.player
        if p.using_tool or not p.can_move:
            return AgentAction(action_type="noop")
        pos = p.tile_x,p.tile_y
        if pos!=self.stance:
            direction,n = walk(pos,self.stance,obstacles(s))[0]
            self.moves += 1
            return AgentAction(action_type="move",params={"direction":direction},repeat_ticks=12*n)
        facing = int(self.refill)
        if p.facing!=facing:
            return AgentAction(action_type="face",params={"direction":facing})
        phase = self.phase(s)
        item = HOE if phase=="till" else "(O)"+SEEDS[self.kind] if phase=="plant" else CAN
        slot = next(i.slot for i in p.inventory if i.item_id==item)
        if p.current_tool_index!=slot:
            return AgentAction(action_type="select_slot",params={"slot":slot})
        self.attempts[phase] = self.attempts.get(phase,0)+1
        if phase=="plant":
            return AgentAction(action_type="plant_seed")
        return AgentAction(action_type="use_tool",repeat_ticks=31 if phase=="till" else 42)
