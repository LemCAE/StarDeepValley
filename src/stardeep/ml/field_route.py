"""Learn the relative cost of finishing a set of plots from each possible first stop."""
from itertools import combinations

import numpy as np
import torch
from torch import nn


def remaining_costs(points):
    """Exact open-path lengths from all first stops. Batch x stop x xy, no return trip."""
    batch,n,_ = points.shape
    dist = np.abs(points[:,:,None]-points[:,None,:]).sum(-1)
    dp = {(j,):np.zeros((batch,1),dtype=dist.dtype) for j in range(n)}
    for k in range(2,n+1):
        layer = {}
        for group in combinations(range(n),k):
            best = []
            for j,i in enumerate(group):
                tail = group[:j]+group[j+1:]
                best.append((dist[:,i,tail]+dp[tail]).min(1))
            layer[group] = np.stack(best,axis=1)
        dp = layer
    return dp[tuple(range(n))]


class RouteValue(nn.Module):
    """Two rounds of shared edge messages; the output is permutation equivariant."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3,24),nn.ReLU(),nn.Linear(24,16),nn.ReLU())
        self.message = nn.Sequential(nn.Linear(35,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    @staticmethod
    def pool(x):
        return torch.cat([x.mean(2),x.amax(2)],dim=-1)

    def forward(self, xy):
        delta = (xy[:,:,None,:]-xy[:,None,:,:])/6
        edges = torch.cat([delta,delta.abs().sum(-1,keepdim=True)],dim=-1)
        local = self.pool(self.edge(edges))
        context = local[:,None].expand(-1,xy.size(1),-1,-1)
        second = self.pool(self.message(torch.cat([edges,context],dim=-1)))
        v = self.head(torch.cat([local,second],dim=-1)).squeeze(-1)
        return v-v.mean(1,keepdim=True)


@torch.inference_mode()
def routes(points, start, method, model=None):
    """Return original indices and total grid distance. Input order breaks distance ties."""
    batch,n,_ = points.shape
    if method in ("row","snake"):
        x,y = points.transpose(2,0,1)
        flip = (y-y.min(1,keepdims=True))%2 if method=="snake" else np.zeros_like(y)
        order = np.lexsort((np.where(flip,-x,x),y),axis=1)
    elif method in ("nearest","exact","graph"):
        ids = np.tile(np.arange(n),(batch,1))
        b = np.arange(batch)
        chosen = []
        pos = np.broadcast_to(start,(batch,2))
        for k in range(n,0,-1):
            left = points[b[:,None],ids]
            cost = np.abs(left-pos[:,None]).sum(-1)
            if k>=3 and method=="exact":
                cost = cost+remaining_costs(left)
            elif k>=3 and method=="graph":
                cost = cost+model(torch.as_tensor(left,dtype=torch.float32)).numpy()
            j = cost.argmin(1)
            chosen.append(ids[b,j])
            pos = left[b,j]
            ids = ids[np.arange(k)!=j[:,None]].reshape(batch,k-1)
        order = np.stack(chosen,axis=1)
    else:
        raise ValueError(method)
    path = points[np.arange(batch)[:,None],order]
    distance = np.abs(np.diff(path,axis=1,prepend=np.broadcast_to(start,(batch,1,2)))).sum((1,2))
    return order,distance
