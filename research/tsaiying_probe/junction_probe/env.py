"""One-junction 2D screening task derived from shared Isaac warehouse geometry.

This is a kinematic benchmark. It loads shelf boxes, drone radius and obstacle
width from the requested shared bundle; start/goal are a short local segment.
"""
from pathlib import Path
import importlib.util
import math
import os
import torch

DEFAULT_LAYOUT = Path(os.environ.get('JUNCTION_LAYOUT_PATH',
    '/workspace/shared-scene-settings-20261129/warehouse/layout.py'
    if Path('/workspace/shared-scene-settings-20261129/warehouse/layout.py').is_file()
    else '/home/r14922114/Desktop/isaacsim-workspace/shared-scene-settings-20261129/warehouse/layout.py'))


def load_layout(path=DEFAULT_LAYOUT):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Shared scene layout required: {path}')
    spec = importlib.util.spec_from_file_location('shared_warehouse_layout', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ray_box(p, q, boxes):
    """Segment intersects any 2D shelf rectangle, vectorized [B,4,4]."""
    d = q - p
    safe = torch.where(d.abs() < 1e-8, torch.ones_like(d), d)
    t0 = (boxes[..., :2] - p[..., None, :]) / safe[..., None, :]
    t1 = (boxes[..., 2:] - p[..., None, :]) / safe[..., None, :]
    lo = torch.minimum(t0, t1)
    hi = torch.maximum(t0, t1)
    parallel = d[..., None, :].abs() < 1e-8
    inside = (p[..., None, :] >= boxes[..., :2]) & (p[..., None, :] <= boxes[..., 2:])
    lo = torch.where(parallel, torch.full_like(lo, -torch.inf), lo)
    hi = torch.where(parallel, torch.full_like(hi, torch.inf), hi)
    hit = ((~parallel | inside).all(-1) &
           (lo.amax(-1).clamp_min(0) <= hi.amin(-1).clamp_max(1)))
    return hit.any(-1)


class JunctionEnv:
    DT = .1
    MAX_STEPS = 80
    X_START = -4.4
    X_CROSS = -2.0
    X_GOAL = -.5
    SPEED = 1.2
    ACCEL = .5
    YAW_RATE = 2.0

    def __init__(self, n, layout_path=DEFAULT_LAYOUT, device='cpu', seed=0,
                 sensing='opaque', fixed_scenarios=False, jitter_span=.5):
        self.layout = load_layout(layout_path)
        self.layout_path = str(Path(layout_path).resolve())
        self.n, self.device, self.sensing = n, torch.device(device), sensing
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.fixed_scenarios = fixed_scenarios
        self.jitter_span = jitter_span
        # Two columns immediately bordering the x=-2 crossing; two rows per
        # column. Shelf dimensions come only from the shared layout.py.
        selected = [s for s in self.layout.SHELVES if s[1] in (-4., 0.) and abs(s[2]) == 1.3]
        assert len(selected) == 4
        self.shelf_names = [s[0] for s in selected]
        self.boxes = torch.tensor([[x-w/2, y-d/2, x+w/2, y+d/2]
                                   for _, x, y, w, d, _ in selected], device=self.device)
        self.radius = self.layout.DRONE_RADIUS
        self.obs_radius = self.layout.OBSTACLE_WIDTH / 2
        self.x = torch.empty(n, device=self.device)
        self.v = torch.empty(n, device=self.device)
        self.yaw = torch.empty(n, device=self.device)
        self.oy = torch.empty(n, device=self.device)
        self.ov = torch.empty(n, device=self.device)
        self.step_no = torch.empty(n, dtype=torch.long, device=self.device)
        self.done = torch.empty(n, dtype=torch.bool, device=self.device)
        self.scenario = torch.empty(n, dtype=torch.long, device=self.device)
        self.first_visible = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.reset()

    def reset(self, mask=None):
        if mask is None: mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        k = int(mask.sum())
        if not k: return self.observe()
        # 0=approaching conflict, 1=late crossing, 2=already clear, 3=no
        # crossing. Training/evaluation use identical categories and timings.
        c = torch.arange(self.n, device=self.device) % 4 if self.fixed_scenarios else torch.randint(0, 4, (self.n,), generator=self.rng, device=self.device)
        # Small jitter prevents memorizing an exact crossing time.
        jitter = (torch.rand(self.n, generator=self.rng, device=self.device)-.5)*self.jitter_span
        starts = torch.tensor([3.4, 4.4, -.9, 4.0], device=self.device)
        speeds = torch.tensor([-1.0, -1.0, -1.0, .0], device=self.device)
        self.scenario[mask] = c[mask]
        self.oy[mask] = (starts[c]+jitter)[mask]
        self.ov[mask] = speeds[c][mask]
        self.x[mask] = self.X_START
        self.v[mask] = 0
        self.yaw[mask] = 0
        self.step_no[mask] = 0
        self.done[mask] = False
        self.first_visible[mask] = -1
        return self.observe()

    def visibility(self):
        rel = torch.stack([torch.full_like(self.x, self.X_CROSS)-self.x, self.oy], -1)
        dist = rel.norm(dim=-1)
        angle = torch.atan2(rel[:, 1], rel[:, 0])
        delta = torch.atan2(torch.sin(angle-self.yaw), torch.cos(angle-self.yaw))
        blocked = ray_box(torch.stack([self.x, torch.zeros_like(self.x)],-1),
                          torch.stack([torch.full_like(self.x,self.X_CROSS),self.oy],-1),
                          self.boxes[None].expand(self.n,-1,-1))
        if self.sensing == 'transparent': blocked = torch.zeros_like(blocked)
        vis = (dist <= 4) & (delta.abs() <= math.pi/4) & ~blocked
        if self.sensing == 'no_early': vis &= self.x >= -2.55
        if self.sensing == 'no_side': vis &= self.yaw.abs() <= .25
        return vis

    def observe(self):
        vis = self.visibility()
        rel = torch.where(vis, self.oy, torch.zeros_like(self.oy))
        vel = torch.where(vis, self.ov, torch.zeros_like(self.ov))
        return torch.stack([(self.x-self.X_START)/4, self.v/self.SPEED,
                            self.yaw.cos(),self.yaw.sin(),
                            (self.X_GOAL-self.x)/4,vis.float(),rel/4,vel/2,
                            self.step_no.float()/self.MAX_STEPS],-1)

    def step(self, action):
        """Action[0] desired forward speed [-1,1] mapped to [0,1.2]; action[1] yaw rate."""
        a = action.clamp(-1,1)
        oldx, oldoy = self.x.clone(), self.oy.clone()
        desired = (a[:,0]+1)*(.5*self.SPEED)
        self.v += (desired-self.v).clamp(-self.ACCEL*self.DT,self.ACCEL*self.DT)
        self.x += self.v*self.DT
        self.yaw = torch.atan2(torch.sin(self.yaw+a[:,1]*self.YAW_RATE*self.DT),
                               torch.cos(self.yaw+a[:,1]*self.YAW_RATE*self.DT))
        self.oy += self.ov*self.DT
        self.step_no += 1
        # Continuous closest approach of ego and moving body over this step.
        rx0, ry0 = oldx-self.X_CROSS, -oldoy
        drx, dry = self.x-oldx, -(self.oy-oldoy)
        tau = (-(rx0*drx+ry0*dry)/(drx.square()+dry.square()).clamp_min(1e-8)).clamp(0,1)
        coll = ((rx0+tau*drx).square()+(ry0+tau*dry).square()) < (self.radius+self.obs_radius)**2
        success = (self.x>=self.X_GOAL) & ~coll
        timeout = (self.step_no>=self.MAX_STEPS) & ~success & ~coll
        self.done = coll|success|timeout
        reward = 2*(self.x-oldx)-.025-.005*a[:,1].square()+10*success.float()-10*coll.float()-2*timeout.float()
        vis = self.visibility()
        self.first_visible = torch.where(vis & (self.first_visible<0),self.step_no,self.first_visible)
        info = dict(success=success,collision=coll,timeout=timeout,visible=vis,scenario=self.scenario.clone(),
                    first_visible=self.first_visible.clone())
        return self.observe(),reward,self.done.clone(),info
