"""Finite-horizon action values and goal-conditioned, permutation-equivariant imitation."""
from functools import lru_cache
from itertools import permutations

import numpy as np
import torch
from torch import nn


@lru_cache(maxsize=256)
def sequences(left,depth):
    return np.array(list(permutations(left,min(depth,len(left)))),dtype=np.int32)


def teacher(p,s,depth=7):
    """For every legal first action, maximize prefix utility then minimize completion time."""
    ids = sequences(s.left,depth)
    costs = p.times[s.pos,ids[:,0:1]]
    times = np.column_stack((costs,p.times[ids[:,:-1],ids[:,1:]])).cumsum(1)
    count = (ids!=6).cumsum(1)
    # A refill cannot retroactively authorize an earlier dry step.
    feasible = (times<=s.ticks) & (count<=s.cap) & ((count<=s.water)|(ids==6).cumsum(1).astype(bool))
    valid = np.logical_and.accumulate(feasible,axis=1)
    utility = p.prizes[ids].cumsum(1)
    # Half-points are the smallest relevant differences in this benchmark.
    ranked = np.where(valid,utility*10000-times,-np.inf).reshape(len(s.left),-1)
    scores = np.full(7,-np.inf)
    scores[list(s.left)] = ranked.max(1)
    mask = np.zeros(7,bool)
    mask[s.legal(p)] = True
    scores[~mask] = -np.inf
    return scores


def features(p,s):
    """Keep water, remaining time, stamina and candidate feasibility visible to both networks."""
    left = np.zeros(7,bool)
    left[list(s.left)] = True
    mask = np.zeros(7,bool)
    mask[s.legal(p)] = True
    costs = p.times[s.pos]
    x = np.empty((7,10),np.float32)
    x[:,0] = p.margins/100
    x[:,1] = costs/200
    x[:,2] = np.arange(7)==6
    x[:,3] = s.ticks/640
    x[:,4] = s.cap/6
    x[:,5] = min(s.water,6)/6
    x[:,6] = mask
    x[:,7] = left
    x[:,8] = p.alpha
    x[:,9] = p.prizes/100
    pair = np.empty((7,7,3),np.float32)
    pair[:,:,0] = p.times[:7]/200
    pair[:,:,1] = (s.ticks-costs[:,None]-p.times[:7])/640
    for j in np.flatnonzero(mask):
        pair[j,:,2] = 0
        pair[j,s.take(p,int(j)).legal(p),2] = 1
    pair[~mask,:,2] = 0
    return x,pair


class PondPolicy(nn.Module):
    """Score each first action by pooling the reachable context of all other jobs."""
    def __init__(self,blind=False):
        super().__init__()
        self.blind = blind
        self.edge = nn.Sequential(nn.Linear(23,48),nn.ReLU(),nn.Linear(48,32),nn.ReLU())
        self.score = nn.Sequential(nn.Linear(74,48),nn.ReLU(),nn.Linear(48,1))

    def forward(self,x,pair):
        if self.blind:
            x = x.clone()
            x[:,:,8:] = 0
        src = x[:,:,None].expand(-1,-1,7,-1)
        dst = x[:,None].expand(-1,7,-1,-1)
        msg = self.edge(torch.cat((src,dst,pair),dim=-1))*dst[:,:,:,7:8]
        h = torch.cat((x,msg.amax(2),msg.mean(2)),dim=-1)
        return self.score(h).squeeze(-1).masked_fill(x[:,:,6]==0,-1e6)


@torch.inference_mode()
def choose(p,s,method,net=None):
    legal = s.legal(p)
    if not legal:
        return None
    if method=="rate":
        prize = p.prizes
        return max(legal,key=lambda j:prize[j]/p.times[s.pos,j])
    if method in ("two","exact"):
        return int(teacher(p,s,2 if method=="two" else 7).argmax())
    if method!="learned":
        raise ValueError(method)
    x,pair = features(p,s)
    return int(net(torch.from_numpy(x[None]),torch.from_numpy(pair[None])).argmax())
