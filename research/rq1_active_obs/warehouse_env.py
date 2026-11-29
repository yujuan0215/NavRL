"""Lightweight GPU-vectorised warehouse occlusion environment (2D top-down).

Purpose: answer RQ1 quickly without Isaac Sim --
  "Does active observation (turning the camera toward hidden threats) emerge from
   the task reward alone, or does it need an explicit re-observation reward?"

Design choices mirror NavRL where it matters:
  * A global planner gives aisle waypoints (as in NavRL deployment); RL does local avoidance.
  * 360 deg lidar sees only static structure (shelves / walls), like NavRL's RayCaster.
  * Dynamic obstacles are only perceived by a forward camera with limited FOV,
    range, and line-of-sight occlusion by shelves (the visibility mask NavRL lacks).
  * obs_mode="oracle" reproduces NavRL's ground-truth leak (all obstacles always given).
  * The ego heading (camera yaw) is controlled independently of the translation
    velocity, so "looking" is a separate decision from "moving".

Everything is batched over num_envs on one device. All random draws use full-batch
shapes every step, so with a fixed seed the obstacle motion is identical across
policies (matched evaluation), as long as auto_reset=False.
"""
import math
import torch


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def seg_rect_hit(p0, d, rects):
    """Slab test. p0,d: (...,2); rects: (...,4)=[xmin,xmax,ymin,ymax] (broadcast).
    Returns entry parameter t_lo and hit mask for the segment p0 + t d, t in [0,1]."""
    eps = 1e-9
    dx = torch.where(d[..., 0].abs() < eps, torch.full_like(d[..., 0], eps), d[..., 0])
    dy = torch.where(d[..., 1].abs() < eps, torch.full_like(d[..., 1], eps), d[..., 1])
    tx1 = (rects[..., 0] - p0[..., 0]) / dx
    tx2 = (rects[..., 1] - p0[..., 0]) / dx
    ty1 = (rects[..., 2] - p0[..., 1]) / dy
    ty2 = (rects[..., 3] - p0[..., 1]) / dy
    t_lo = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
    t_hi = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
    hit = (t_hi >= t_lo) & (t_hi >= 0) & (t_lo <= 1)
    return t_lo, hit


class WarehouseEnv:
    ARENA_X = (0.0, 12.0)
    ARENA_Y = (-6.0, 6.0)
    COL_X = (2.75, 6.0, 9.25)          # shelf column centres
    ROW_Y = (-3.5, 0.0, 3.5)           # shelf row centres
    SHELF_HALF = (0.75, 1.0)           # half extents (x, y)
    V_AISLE_X = (4.375, 7.625)         # vertical aisles between columns (blind corners)
    H_AISLE_Y = (-1.75, 1.75)          # horizontal aisles between rows
    LANES_Y = (-5.25, -1.75, 1.75, 5.25)  # global-planner lanes (incl. outer aisles)

    def __init__(self, num_envs, device="cuda", K=3, fov_deg=90.0, cam_range=6.0,
                 n_rays=16, lidar_range=4.0, dt=0.1, max_steps=200, obs_mode="mask",
                 r_obs=0.0, wind_std=0.0, obs_noise=0.0, auto_reset=True, seed=0, sort_dyn=False, r_peek=0.0, track_grid=False,
                 peek_route=False, yaw_follow_vel=False):
        assert obs_mode in ("mask", "oracle", "oracle_fov")
        self.B, self.dev, self.K = num_envs, torch.device(device), K
        self.fov_half = math.radians(fov_deg) / 2
        self.cam_range, self.n_rays, self.lidar_range = cam_range, n_rays, lidar_range
        self.dt, self.max_steps, self.obs_mode = dt, max_steps, obs_mode
        self.r_obs, self.wind_std, self.obs_noise = r_obs, wind_std, obs_noise
        self.auto_reset = auto_reset
        self.sort_dyn = sort_dyn
        self.yaw_follow_vel = yaw_follow_vel   # control: camera locked to travel direction
        # "peek" reward: information gain over a coarse grid of floor cells. Each cell's
        # uncertainty grows while unseen (obstacles move) and is cleared when the camera sees it.
        self.r_peek = r_peek
        self.track_grid = track_grid or r_peek > 0
        # peek_route: only blind-spot cells beside the next 5 m of the planned route count,
        # and the reward is gated by forward progress (no reward for hovering and scanning)
        self.peek_route, self.route_ahead, self.side_lo, self.side_hi = peek_route, 5.0, 0.8, 2.5
        self.route_norm = 5.0
        self.cell, self.stale_cap, self.gain_norm = 0.6, 30.0, 10.0
        gxs = torch.arange(self.ARENA_X[0] + 0.3, self.ARENA_X[1], self.cell, device=self.dev)
        gys = torch.arange(self.ARENA_Y[0] + 0.3, self.ARENA_Y[1], self.cell, device=self.dev)
        cx_, cy_ = torch.meshgrid(gxs, gys, indexing="ij")
        self.cells = torch.stack([cx_.flatten(), cy_.flatten()], -1)          # (C,2)
        self.vmax, self.wmax, self.tau, self.tau_wind = 2.0, 2.0, 0.3, 1.0
        self.alpha = 1 - math.exp(-dt / self.tau)
        self.r_ego, self.r_dyn = 0.25, 0.25
        self.g = torch.Generator(device=self.dev)
        self.g.manual_seed(seed)
        ang = torch.arange(n_rays, device=self.dev) * (2 * math.pi / n_rays)
        self.ray_dir = torch.stack([ang.cos(), ang.sin()], -1)          # (R,2)
        self.n_shelves = len(self.COL_X) * len(self.ROW_Y)
        x0, x1 = self.ARENA_X
        y0, y1 = self.ARENA_Y
        self.walls = torch.tensor([[x0 - 1, x0, y0 - 1, y1 + 1], [x1, x1 + 1, y0 - 1, y1 + 1],
                                   [x0 - 1, x1 + 1, y0 - 1, y0], [x0 - 1, x1 + 1, y1, y1 + 1]],
                                  device=self.dev)
        B = self.B
        self.rects = torch.zeros(B, self.n_shelves + 4, 4, device=self.dev)
        self.pos = torch.zeros(B, 2, device=self.dev)
        self.vel = torch.zeros(B, 2, device=self.dev)
        self.yaw = torch.zeros(B, device=self.dev)
        self.goal = torch.zeros(B, 2, device=self.dev)
        self.wind = torch.zeros(B, 2, device=self.dev)
        self.o_pos = torch.zeros(B, K, 2, device=self.dev)
        self.o_vel = torch.zeros(B, K, 2, device=self.dev)
        self.o_vert = torch.zeros(B, K, dtype=torch.bool, device=self.dev)
        self.t = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.prev_dist = torch.zeros(B, device=self.dev)
        self.prev_act = torch.zeros(B, 3, device=self.dev)
        self.wps = torch.zeros(B, 3, 2, device=self.dev)    # global-planner waypoints
        self.wp_after = torch.zeros(B, 3, device=self.dev)  # path length after waypoint i
        self.wp_idx = torch.zeros(B, dtype=torch.long, device=self.dev)
        C = self.cells.shape[0]
        self.stale = torch.full((B, C), self.stale_cap, device=self.dev)
        self.cell_free = torch.ones(B, C, dtype=torch.bool, device=self.dev)
        self.obs_dim = 9 + n_rays + 5 * K
        self.reset(torch.ones(B, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ utils
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.dev)

    def _randn(self, *shape):
        return torch.randn(*shape, generator=self.g, device=self.dev)

    # ------------------------------------------------------------------ reset
    def reset(self, mask):
        """Re-sample episodes where mask is True. Draws full-batch randoms always."""
        B, K = self.B, self.K
        cx = torch.tensor(self.COL_X, device=self.dev)
        cy = torch.tensor(self.ROW_Y, device=self.dev)
        gx, gy = torch.meshgrid(cx, cy, indexing="ij")
        centres = torch.stack([gx.flatten(), gy.flatten()], -1).expand(B, -1, -1)
        centres = centres + (self._rand(B, self.n_shelves, 2) - 0.5) * 0.5
        drop = self._rand(B, self.n_shelves) < 0.15
        centres = torch.where(drop[..., None], torch.full_like(centres, 100.0), centres)
        hx, hy = self.SHELF_HALF
        shelves = torch.stack([centres[..., 0] - hx, centres[..., 0] + hx,
                               centres[..., 1] - hy, centres[..., 1] + hy], -1)
        rects = torch.cat([shelves, self.walls.expand(B, -1, -1)], 1)

        pos = torch.stack([torch.full((B,), 0.6, device=self.dev), (self._rand(B) - 0.5) * 10], -1)
        goal = torch.stack([torch.full((B,), 11.4, device=self.dev), (self._rand(B) - 0.5) * 10], -1)
        yaw = (self._rand(B) - 0.5) * 0.5            # roughly facing the goal (+x)

        vert = self._rand(B, K) < 0.7
        va = torch.tensor(self.V_AISLE_X, device=self.dev)[(self._rand(B, K) * 2).long().clamp(max=1)]
        ha = torch.tensor(self.H_AISLE_Y, device=self.dev)[(self._rand(B, K) * 2).long().clamp(max=1)]
        jit = (self._rand(B, K) - 0.5) * 0.4
        along_v = (self._rand(B, K) - 0.5) * 11.0          # y in [-5.5,5.5]
        along_h = 4.0 + self._rand(B, K) * 7.0             # x in [4,11]
        o_pos = torch.where(vert[..., None], torch.stack([va + jit, along_v], -1),
                            torch.stack([along_h, ha + jit], -1))
        speed = 0.6 + self._rand(B, K) * 0.9
        sign = torch.where(self._rand(B, K) < 0.5, -1.0, 1.0)
        o_vel = torch.where(vert[..., None], torch.stack([torch.zeros_like(speed), speed * sign], -1),
                            torch.stack([speed * sign, torch.zeros_like(speed)], -1))

        # global planner (like NavRL deployment): start -> lane entry -> lane exit -> goal
        lanes = torch.tensor(self.LANES_Y, device=self.dev)
        cost = (pos[:, 1:2] - lanes).abs() + (goal[:, 1:2] - lanes).abs()
        ly = lanes[cost.argmin(-1)]
        wps = torch.stack([torch.stack([torch.full_like(ly, 1.2), ly], -1),
                           torch.stack([torch.full_like(ly, 10.8), ly], -1), goal], 1)
        seg = (wps[:, 1:] - wps[:, :-1]).norm(dim=-1)              # (B,2)
        after = torch.stack([seg.sum(-1), seg[:, 1], torch.zeros_like(ly)], -1)

        m2, m3 = mask[:, None], mask[:, None, None]
        self.wps = torch.where(m3, wps, self.wps)
        self.wp_after = torch.where(m2, after, self.wp_after)
        self.wp_idx = torch.where(mask, torch.zeros_like(self.wp_idx), self.wp_idx)
        self.rects = torch.where(m3, rects, self.rects)
        if self.track_grid:
            c = self.cells[None, :, None, :]
            rr = self.rects[:, None, :, :]
            inside = (c[..., 0] >= rr[..., 0]) & (c[..., 0] <= rr[..., 1]) & \
                     (c[..., 1] >= rr[..., 2]) & (c[..., 1] <= rr[..., 3])
            self.cell_free = ~inside.any(-1)
            self.stale = torch.where(m2, torch.full_like(self.stale, self.stale_cap), self.stale)
        self.pos = torch.where(m2, pos, self.pos)
        self.goal = torch.where(m2, goal, self.goal)
        self.yaw = torch.where(mask, yaw, self.yaw)
        self.vel = torch.where(m2, torch.zeros_like(self.vel), self.vel)
        self.wind = torch.where(m2, torch.zeros_like(self.wind), self.wind)
        self.o_pos = torch.where(m3, o_pos, self.o_pos)
        self.o_vel = torch.where(m3, o_vel, self.o_vel)
        self.o_vert = torch.where(m2, vert, self.o_vert)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)
        self.prev_act = torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act)
        self.prev_dist = torch.where(mask, self._path_remaining(), self.prev_dist)

    def _path_remaining(self):
        wp = self.wps.gather(1, self.wp_idx[:, None, None].expand(-1, 1, 2)).squeeze(1)
        return (wp - self.pos).norm(dim=-1) + self.wp_after.gather(1, self.wp_idx[:, None]).squeeze(1)

    def _cur_next_wp(self):
        i = self.wp_idx[:, None, None].expand(-1, 1, 2)
        cur = self.wps.gather(1, i).squeeze(1)
        nxt = self.wps.gather(1, (i + 1).clamp(max=2)).squeeze(1)
        return cur, nxt

    # ------------------------------------------------------------- perception
    def _los_blocked(self):
        p0 = self.pos[:, None, None, :].expand(-1, self.K, self.rects.shape[1], -1)
        d = (self.o_pos - self.pos[:, None, :])[:, :, None, :].expand_as(p0)
        _, hit = seg_rect_hit(p0, d, self.rects[:, None, :, :])
        return hit.any(-1)                                            # (B,K)

    def _visibility(self, blocked=None):
        rel = self.o_pos - self.pos[:, None, :]
        dist = rel.norm(dim=-1)
        bearing = torch.atan2(rel[..., 1], rel[..., 0])
        in_fov = wrap(bearing - self.yaw[:, None]).abs() <= self.fov_half
        if blocked is None:
            blocked = self._los_blocked()
        return (dist <= self.cam_range) & in_fov & ~blocked

    def _lidar(self):
        R = self.lidar_range
        p0 = self.pos[:, None, None, :].expand(-1, self.n_rays, self.rects.shape[1], -1)
        d = (self.ray_dir * R)[None, :, None, :].expand_as(p0)
        t_lo, hit = seg_rect_hit(p0, d, self.rects[:, None, :, :])
        t = torch.where(hit, t_lo.clamp(min=0.0), torch.ones_like(t_lo))
        return t.min(-1).values * R                                   # (B,R)

    def _route_ahead_pts(self, n=11):
        """Points every 0.5 m along the planned route ahead of the ego (B,n,2)."""
        i = self.wp_idx
        w = lambda k: self.wps.gather(1, (i + k).clamp(max=2)[:, None, None].expand(-1, 1, 2)).squeeze(1)
        V = torch.stack([self.pos, w(0), w(1), w(2)], 1)                   # (B,4,2)
        seg = (V[:, 1:] - V[:, :-1]).norm(dim=-1)                           # (B,3)
        cum = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(-1)], -1)  # (B,4)
        sv = torch.linspace(0, self.route_ahead, n, device=self.dev)[None].expand(self.B, -1)
        sv = torch.minimum(sv, cum[:, -1:])
        k = (cum[:, None, 1:3] < sv[..., None]).sum(-1)                     # segment index 0..2
        c0 = cum.gather(1, k); L = seg.gather(1, k).clamp(min=1e-6)
        t = ((sv - c0) / L).clamp(0, 1)[..., None]
        a = V.gather(1, k[..., None].expand(-1, -1, 2)); b = V.gather(1, (k + 1)[..., None].expand(-1, -1, 2))
        return a + t * (b - a)

    def _peek_gain(self):
        """Uncertainty removed this step = sum over newly seen free cells of staleness/cap.
        Returns (all cells, route blind-spot cells)."""
        rel = self.cells[None] - self.pos[:, None, :]                       # (B,C,2)
        dist = rel.norm(dim=-1)
        in_fov = wrap(torch.atan2(rel[..., 1], rel[..., 0]) - self.yaw[:, None]).abs() <= self.fov_half
        cand = (dist <= self.cam_range) & in_fov & self.cell_free
        p0 = self.pos[:, None, None, :].expand(-1, rel.shape[1], self.rects.shape[1], -1)
        _, hit = seg_rect_hit(p0, rel[:, :, None, :].expand_as(p0), self.rects[:, None, :, :])
        seen = cand & ~hit.any(-1)
        val = seen.float() * self.stale / self.stale_cap
        gain = val.sum(-1)                                                   # in "fresh cells"
        d_route = (self.cells[None, :, None, :] - self._route_ahead_pts()[:, None]).norm(dim=-1).min(-1).values
        side = (d_route > self.side_lo) & (d_route <= self.side_hi)        # beside the route ahead
        gain_route = (val * side.float()).sum(-1)
        self.stale = torch.where(seen, torch.zeros_like(self.stale),
                                 (self.stale + 1).clamp(max=self.stale_cap))
        return gain, gain_route

    def observe(self):
        vis = self._visibility()
        cur, nxt = self._cur_next_wp()
        rc, rn = cur - self.pos, nxt - self.pos
        rc = rc / rc.norm(dim=-1, keepdim=True).clamp(min=1.0)      # unit dir (or closer)
        rn = rn / rn.norm(dim=-1, keepdim=True).clamp(min=1.0)
        ego = torch.cat([self.vel / self.vmax, self.yaw.cos()[:, None], self.yaw.sin()[:, None],
                         rc, rn, (self.t.float() / self.max_steps)[:, None]], -1)
        self._last_lidar = self._lidar()
        lidar = (self.lidar_range - self._last_lidar) / self.lidar_range
        rel = self.o_pos - self.pos[:, None, :]
        ovel = self.o_vel
        if self.obs_noise > 0:
            rel = rel + self._randn(*rel.shape) * self.obs_noise
            ovel = ovel + self._randn(*ovel.shape) * self.obs_noise
        # oracle = NavRL leak: GT within 4 m (NavRL lidar_range), ignoring FOV and occlusion
        # oracle_fov = leak only the occlusion: GT inside the camera FOV/range even if behind shelves
        if self.obs_mode == "oracle":
            flag = (rel.norm(dim=-1) <= self.lidar_range).float()
        elif self.obs_mode == "oracle_fov":
            flag = self._visibility(torch.zeros_like(vis)).float()
        else:
            flag = vis.float()
        per = torch.cat([flag[..., None], flag[..., None] * rel / 6.0, flag[..., None] * ovel / 1.5], -1)
        if self.sort_dyn:   # NavRL-style: slots ordered by distance, unobserved slots last
            key = torch.where(flag > 0, rel.norm(dim=-1), torch.full_like(flag, 1e3))
            per = per.gather(1, key.argsort(-1)[..., None].expand_as(per))
        return torch.cat([ego, lidar, per.flatten(1)], -1)

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = action.clamp(-1, 1)
        vcmd = a[:, :2] * self.vmax
        n = vcmd.norm(dim=-1, keepdim=True)
        vcmd = vcmd * (self.vmax / n.clamp(min=1e-6)).clamp(max=1.0)
        wcmd = a[:, 2] * self.wmax

        # OU wind disturbance (acceleration, m/s^2); always drawn for matched eval
        noise = self._randn(self.B, 2)
        self.wind = self.wind - self.wind * self.dt / self.tau_wind \
            + self.wind_std * math.sqrt(2 * self.dt / self.tau_wind) * noise
        self.vel = self.vel + self.alpha * (vcmd - self.vel) + self.wind * self.dt
        self.pos = self.pos + self.vel * self.dt
        if self.yaw_follow_vel:   # camera can't turn on its own; it looks where the drone flies
            moving = self.vel.norm(dim=-1) > 0.1
            self.yaw = torch.where(moving, torch.atan2(self.vel[:, 1], self.vel[:, 0]), self.yaw)
        else:
            self.yaw = wrap(self.yaw + wcmd * self.dt)

        # obstacles: bounce at aisle ends, occasional random reversal (2%/step)
        self.o_pos = self.o_pos + self.o_vel * self.dt
        lo = torch.where(self.o_vert, torch.full_like(self.o_pos[..., 0], -5.5), torch.full_like(self.o_pos[..., 0], 1.0))
        hi = torch.where(self.o_vert, torch.full_like(self.o_pos[..., 0], 5.5), torch.full_like(self.o_pos[..., 0], 11.0))
        coord = torch.where(self.o_vert, self.o_pos[..., 1], self.o_pos[..., 0])
        out = (coord < lo) | (coord > hi)
        rev = out | (self._rand(self.B, self.K) < 0.02)
        self.o_vel = torch.where(rev[..., None], -self.o_vel, self.o_vel)
        self.t = self.t + 1

        # ---- outcomes
        rel = self.o_pos - self.pos[:, None, :]
        d_dyn = rel.norm(dim=-1)
        coll_dyn = (d_dyn < self.r_ego + self.r_dyn).any(-1)
        r = self.rects
        cx = torch.maximum(torch.minimum(self.pos[:, None, 0], r[..., 1]), r[..., 0])
        cy = torch.maximum(torch.minimum(self.pos[:, None, 1], r[..., 3]), r[..., 2])
        d_stat = torch.sqrt((self.pos[:, None, 0] - cx) ** 2 + (self.pos[:, None, 1] - cy) ** 2)
        coll_stat = (d_stat < self.r_ego).any(-1)
        collision = coll_dyn | coll_stat
        dist = (self.goal - self.pos).norm(dim=-1)
        path_rem = self._path_remaining()
        success = (dist < 0.5) & ~collision
        timeout = (self.t >= self.max_steps) & ~collision & ~success
        done = collision | success | timeout

        blocked = self._los_blocked()
        vis = self._visibility(blocked)
        relevant = d_dyn < 4.0

        reward = (self.prev_dist - path_rem) * 1.0 - 0.03
        min_lidar = self._lidar().min(-1).values
        reward = reward - 0.5 * torch.relu(0.6 - min_lidar)        # static clearance shaping
        reward = reward + 10.0 * success.float() - 10.0 * collision.float()
        reward = reward - 0.2 * torch.relu(1.0 - (d_dyn - self.r_ego - self.r_dyn)).sum(-1)
        reward = reward - 0.01 * a[:, 2] ** 2 - 0.01 * ((a - self.prev_act) ** 2).sum(-1)
        if self.r_obs > 0:
            reward = reward + self.r_obs * (vis & relevant).float().sum(-1) / self.K
        if self.track_grid:
            gain, gain_route = self._peek_gain()
        else:
            gain = gain_route = torch.zeros_like(dist)
        if self.r_peek > 0 and not self.peek_route:   # v1: any area, per-step cap r_peek
            reward = reward + self.r_peek * (gain / self.gain_norm).clamp(max=1.0)
        if self.r_peek > 0 and self.peek_route:       # v2: route blind spots x forward progress
            gate = ((self.prev_dist - path_rem) / self.dt / 1.0).clamp(0, 1)
            reward = reward + self.r_peek * (gain_route / self.route_norm).clamp(max=1.0) * gate
        cur, _ = self._cur_next_wp()
        adv = ((cur - self.pos).norm(dim=-1) < 0.8) & (self.wp_idx < 2)
        self.wp_idx = self.wp_idx + adv.long()
        self.prev_dist = self._path_remaining()
        self.prev_act = a

        # ---- diagnostics (pre-reset)
        bearing = torch.atan2(rel[..., 1], rel[..., 0])
        speed = self.vel.norm(dim=-1)
        heading_dev = wrap(self.yaw - torch.atan2(self.vel[:, 1], self.vel[:, 0])).abs()
        va = torch.tensor(self.V_AISLE_X, device=self.dev)
        near_corner = ((self.pos[:, None, 0] - va).abs() < 1.2).any(-1)
        info = dict(success=success, collision=collision, coll_dyn=coll_dyn, coll_stat=coll_stat,
                    timeout=timeout, vis=vis, blocked=blocked, relevant=relevant,
                    gaze_err=wrap(bearing - self.yaw[:, None]).abs(), speed=speed,
                    heading_dev=heading_dev, yaw_rate=wcmd.abs(), near_corner=near_corner,
                    look_side=self.yaw.sin().abs(), peek_gain=gain, peek_route=gain_route, t=self.t.clone())

        if self.auto_reset:
            self.reset(done)
        return self.observe(), reward, done, info
