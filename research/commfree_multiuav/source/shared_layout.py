"""Warehouse geometry in world meters; shared by simulation and figures."""
SHELVES = [(f'R{r+1}C{c+1}',x,y,2.4,1.0,2.6)
           for r,y in enumerate([-3.9,-1.3,1.3,3.9])
           for c,x in enumerate([-4.,0.,4.])]
START = (-6.5,0.,1.2)
GOAL = (6.5,0.,1.2)
DRONE_RADIUS = .20
OBSTACLE_WIDTH = .44
MAX_STEPS = 1600
DT = .016
PEEK_WAYPOINTS = [(-3.,-.35),(-1.,0.),(1.,-.35),(3.,0.),(6.5,0.)]


def segment_box(start,end,low,high):
    import torch
    delta=end-start
    parallel=delta.abs()<1e-8
    safe=torch.where(parallel,torch.ones_like(delta),delta)
    a,b=(low-start)/safe,(high-start)/safe
    near,far=torch.minimum(a,b),torch.maximum(a,b)
    near=torch.where(parallel,torch.full_like(near,-torch.inf),near)
    far=torch.where(parallel,torch.full_like(far,torch.inf),far)
    valid=(~parallel | ((start>=low)&(start<=high))).all(-1)
    return valid & (near.amax(-1).clamp_min(0)<=far.amin(-1).clamp_max(1))
