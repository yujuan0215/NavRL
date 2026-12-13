"""Warehouse geometry in world meters; shared by simulation and figures."""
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


def shelves_for(scene):
    return tuple((f'R{r+1}C{c+1}', x, y, *scene.shelf_size)
                 for r, y in enumerate(scene.shelf_y) for c, x in enumerate(scene.shelf_x))


def configure(cfg):
    global SHELVES, START, GOAL, DRONE_RADIUS, OBSTACLE_WIDTH, PEEK_WAYPOINTS, CONFIG
    CONFIG = cfg
    scene = cfg.scenario
    SHELVES = list(shelves_for(scene))
    START, GOAL = list(scene.start), list(scene.goal)
    DRONE_RADIUS, OBSTACLE_WIDTH = scene.padding, scene.box_width
    PEEK_WAYPOINTS = [list(point) for point in cfg.rule.peek]


def motion_state(center, amplitude, phase, frequency, elapsed):
    angle = phase + frequency * elapsed
    return center + amplitude * angle.sin()[:, None], amplitude * (frequency * angle.cos())[:, None]


def episode_outcomes(collision, distance, tolerance, progress, step_cap):
    success = (distance < tolerance) & ~collision
    timeout = (progress >= step_cap)[:, None] & ~success & ~collision
    return success, timeout
