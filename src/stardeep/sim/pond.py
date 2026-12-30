"""K09–K11. A small, deterministic task model calibrated on a first-day pond lab."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby

import numpy as np

from stardeep.knowledge.crops import regular_offers

SEEDS = ("472","475","477","474")
HARVEST = ("24","192","250","190")
SPRING = regular_offers()["spring"]
MARGIN = tuple(SPRING[k].unit_profit(1) for k in SEEDS)
RESERVE = 20
# Positions always refer to the farmer's feet, one tile south of the crop.
POND = (69,30)
ROCKS = frozenset((65,y) for y in (29,30,31))
AREA = frozenset((x,y) for x in range(62,70) for y in range(28,33))
CELLS = sorted(t for t in AREA if t[0] not in (65,69))
STEPS = ((0,-1),(1,0),(0,1),(-1,0))


@lru_cache(maxsize=8192)
def walk(src,dst,blocked):
    """Shortest legal walk with a consistent tie break, compressed into runs."""
    if src not in AREA-blocked or dst not in AREA-blocked:
        raise ValueError("Unavailable stance")
    queue = deque([(src,())])
    seen = {src}
    while queue:
        (x,y),path = queue.popleft()
        if (x,y)==dst:
            return tuple((d,len(list(run))) for d,run in groupby(path))
        for d,(dx,dy) in enumerate(STEPS):
            nxt = x+dx,y+dy
            if nxt in AREA and nxt not in blocked and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt,path+(d,)))
    raise ValueError("Unreachable stance")


@lru_cache(maxsize=8192)
def duration(src,dst,blocked):
    path = walk(src,dst,blocked)
    facing = path[-1][0] if path else 0
    # At option boundaries the can is equipped. The first refill also needs slot selection.
    return 12*sum(n for _,n in path)+(42 if dst==POND else 77)+int(facing!=int(dst==POND))


@dataclass(frozen=True)
class Board:
    start: tuple
    sites: tuple
    crops: tuple
    ticks: int
    cap: int
    water: int
    rocks: bool

    def problem(self,alpha):
        blocked = ROCKS if self.rocks else frozenset()
        nodes = self.sites+(POND,)
        times = np.array([[duration(x,y,blocked) for y in nodes] for x in nodes+(self.start,)])
        times[-1,-1] += 1
        margins = np.array([MARGIN[i] for i in self.crops]+[0])
        return Problem(times,margins,alpha)


@dataclass
class Problem:
    times: np.ndarray
    margins: np.ndarray
    alpha: float

    @property
    def prizes(self):
        return (1-self.alpha)*40*(self.margins!=0)+self.alpha*self.margins


@dataclass(frozen=True)
class State:
    left: tuple
    pos: int
    ticks: int
    cap: int
    water: int

    @classmethod
    def start(cls,board):
        # Refill node 6 is optional, never visit it more than once.
        return cls(tuple(range(6+(board.water<40))),7,board.ticks,board.cap,board.water)

    def legal(self,problem):
        if self.cap<1:
            return []
        costs = problem.times[self.pos]
        return [j for j in self.left if costs[j]<=self.ticks and
                ((j!=6 and self.water>0) or (j==6 and any(
                    i!=6 and costs[j]+problem.times[j,i]<=self.ticks for i in self.left)))]

    def take(self,problem,j):
        return State(tuple(i for i in self.left if i!=j),j,self.ticks-int(problem.times[self.pos,j]),
                     self.cap-int(j!=6),40 if j==6 else self.water-1)
