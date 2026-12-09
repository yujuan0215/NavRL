"""2D GPU-vectorised version of the team's *shared* warehouse scene (2026-12 unified settings).

Unified with shared-scene-settings-20261129/warehouse (layout.py) and the agreed sensor spec:
  - 12 shelves (4 rows x 3 cols), 2.4 x 1.0 m, rows y = -3.9,-1.3,1.3,3.9, cols x = -4,0,4
  - start (-6.5, 0) -> goal (6.5, 0) through the central aisle (two blind junctions at x = -2, +2)
  - camera: horizontal FOV 160 deg (+-80), range 4 m, occluded by opaque shelves
  - lidar: 360 deg, one ray every 10 deg (36 rays), 4 m, sees every shelf (also transparent ones)
  - drone: radius 0.20 m, |v_x|,|v_y| <= 1.2 m/s, velocity lag tau 0.4 s (Hummingbird stop ~0.45 m),
           yaw rate <= 0.8 rad/s (Hummingbird: 65 deg to 90% in ~1.7 s), 10 Hz, 25 s episodes
  - 5 moving obstacles (0.44 m cubes -> radius 0.22 m), 0.5-1.5 m/s, back and forth along aisles
Vertical FOV / lidar vertical beams do not apply in 2D (fixed 1.2 m altitude, obstacles at the same height).

Scenario factors (each one is a separate 2-level experiment, crossed with the observation reward):
  corner       False: obstacle phases random.  True: obstacles 0 and 2 reach the junction they patrol
               close to the time the drone gets there (they appear right at the blind corner).
  corner_mode  "timed" (default): the crossing time is fixed at reset from the drone's *nominal* arrival
               (cruise speed), so simply arriving ~2 s late avoids it without any information.
               "trigger": the car of an armed junction rests at the far end of its aisle (out of camera
               range) and starts when the drone comes within trig_dist of that junction, timed to cross the
               central aisle delta s after the drone's nominal arrival, delta ~ U(trig_delay). Slowing down
               no longer defuses it; only seeing into the side aisle tells whether / when it comes.
  p_corner     probability that a junction is armed (default 0.8; 0.5 maximises the value of looking).
  movers       "lanes" (default): obstacles 0-3 patrol the two side aisles, 4 the cross aisle, constant speed.
               "canonical": the shared benchmark's five sinusoidal cubes (incl. one oncoming in the central
               aisle), phase ~ U[0, 2pi), frequency x U(freq_mult); mover_active parks unused cubes off-map.
               With corner + trigger, the junction crossers (cubes 0, 1) wait at a turn point and swing in
               when the drone approaches (see step()).
  transparent  False: all shelves opaque.  True: each shelf is see-through for the camera with p = 0.5
               (the lidar still sees it and reports which returns are transparent).
  time_cost    per-step time penalty: 0.03 (normal) or 0.10 (heavy: waiting / slow detours are not free).
prox_mode    near-obstacle penalty 0.2*relu(1 - gap): "full" (default, also charged while hovering at a corner
             while traffic passes in front) or "speed" (scaled by own speed / vmax: waiting is free, moving close is not).
A crash also pays the time penalty for all remaining steps, so ending the episode early by crashing is
never cheaper than timing out (otherwise a heavy time cost would reward suicide).

Potential-based shaping (pbrs > 0, Ng et al. 1999): F = gamma * Phi(s') - Phi(s), Phi(terminal) = 0, with
  Phi = -pbrs * sum_J w_J(x) * U_J,
  U_J = mean staleness (0 = seen this step, 1 = not seen for >= 3 s) of the free cells in junction J's side
        aisle (|x - J| <= 0.65, 0.8 < |y| <= 4.0)  -> computable by the drone from its own camera history + map
  w_J = ramps 0 -> 1 between 3 m and 1 m before the junction, back to 0 between 0.5 m and 1 m after it.
The return changes only by -Phi(s0) = 0 (start is 4.5 m from the first junction), so the optimal policy of the
task reward is unchanged; the shaping only gives immediate credit for clearing a blind corner before reaching it.
"""
import math
import torch
from warehouse_env import wrap, seg_rect_hit

ROWS_Y = (-3.9, -1.3, 1.3, 3.9)
COLS_X = (-4.0, 0.0, 4.0)
SHELF_W, SHELF_D = 2.4, 1.0
START, GOAL = (-6.5, 0.0), (6.5, 0.0)
JUNCTIONS_X = (-2.0, 2.0)
ARENA_X, ARENA_Y = (-7.5, 7.5), (-5.6, 5.6)


class SharedWarehouseEnv:
    def __init__(self, num_envs, device="cuda", K=5, fov_deg=160.0, cam_range=4.0, n_rays=36,
                 lidar_range=4.0, dt=0.1, max_steps=250, obs_mode="mask", corner=False,
                 transparent=False, time_cost=0.03, r_peek=0.0, yaw_fixed=False, auto_reset=True,
                 seed=0, track_grid=False, vmax=1.2, o_speed=(0.5, 1.5), wmax=0.8, no_look=False,
                 pbrs=0.0, pbrs_gamma=0.99, prox_mode="full", corner_mode="timed", p_corner=0.8,
                 trig_dist=(3.5, 4.5), trig_delay=(-0.5, 4.0), r_coll=10.0, no_side=False,
                 movers="lanes", mover_active=(1, 1, 1, 1, 1), freq_mult=(0.8, 1.2), **_):
        self.B, self.dev, self.K = num_envs, torch.device(device), K
        self.fov_half = math.radians(fov_deg) / 2
        self.cam_range, self.n_rays, self.lidar_range = cam_range, n_rays, lidar_range
        self.dt, self.max_steps, self.obs_mode = dt, max_steps, obs_mode
        self.corner, self.transparent, self.time_cost = corner, transparent, time_cost
        self.r_peek, self.yaw_fixed, self.auto_reset = r_peek, yaw_fixed, auto_reset
        self.pbrs, self.pbrs_gamma = pbrs, pbrs_gamma
        assert corner_mode in ("timed", "trigger")
        self.corner_mode, self.p_corner = corner_mode, p_corner
        self.trig_dist, self.trig_delay = tuple(trig_dist), tuple(trig_delay)
        self.r_coll = r_coll        # crash penalty (success bonus stays 10)
        self.prox_mode = prox_mode  # near-obstacle penalty: "full" (always) | "speed" (x own speed / vmax) | "none"
        self.track_grid = track_grid or r_peek > 0 or pbrs > 0
        self.vmax, self.wmax, self.tau = vmax, wmax, 0.4
        self.o_speed = o_speed
        self.no_look = no_look      # counterfactual: drop sightings that need the head turned away from the goal
        self.no_side = no_side      # counterfactual: drop sightings that need the drone off the aisle centreline
        self.alpha = 1 - math.exp(-dt / self.tau)
        self.r_ego, self.r_dyn = 0.20, 0.22
        self.g = torch.Generator(device=self.dev); self.g.manual_seed(seed)
        ang = torch.arange(n_rays, device=self.dev) * (2 * math.pi / n_rays)
        self.ray_dir = torch.stack([ang.cos(), ang.sin()], -1)
        # static geometry: 12 shelves + 4 walls, identical in every episode (shared map)
        sh = [[x - SHELF_W / 2, x + SHELF_W / 2, y - SHELF_D / 2, y + SHELF_D / 2] for y in ROWS_Y for x in COLS_X]
        x0, x1 = ARENA_X; y0, y1 = ARENA_Y
        walls = [[x0 - 1, x0, y0 - 1, y1 + 1], [x1, x1 + 1, y0 - 1, y1 + 1],
                 [x0 - 1, x1 + 1, y0 - 1, y0], [x0 - 1, x1 + 1, y1, y1 + 1]]
        self.n_shelves = len(sh)
        self.rects = torch.tensor(sh + walls, device=self.dev)[None].expand(num_envs, -1, -1).contiguous()
        # occluders of each junction seen from the west: the shelves just before it (rows +-1.3)
        self.occl_idx = torch.tensor([[r * 3 + c for r in (1, 2)] for c in (0, 1)], device=self.dev)  # (2 junc, 2)
        # peek grid (route blind spots)
        self.cell, self.stale_cap = 0.6, 30.0
        gx = torch.arange(x0 + 0.3, x1, self.cell, device=self.dev)
        gy = torch.arange(y0 + 0.3, y1, self.cell, device=self.dev)
        cx, cy = torch.meshgrid(gx, gy, indexing="ij")
        self.cells = torch.stack([cx.flatten(), cy.flatten()], -1)
        r = self.rects[0]
        c = self.cells[:, None, :]
        self.cell_free = ~((c[..., 0] >= r[:, 0]) & (c[..., 0] <= r[:, 1]) & (c[..., 1] >= r[:, 2]) & (c[..., 1] <= r[:, 3])).any(-1)
        jx = torch.tensor(JUNCTIONS_X, device=self.dev)
        self.jcell = ((self.cells[None, :, 0] - jx[:, None]).abs() <= 0.65) & (self.cells[None, :, 1].abs() > 0.8) \
            & (self.cells[None, :, 1].abs() <= 4.0) & self.cell_free[None]            # (2 junctions, cells)
        self.jcell_f = self.jcell.float() / self.jcell.float().sum(-1, keepdim=True)
        self.prev_phi = torch.zeros(num_envs, device=self.dev)
        B, K = num_envs, K
        self.pos = torch.zeros(B, 2, device=self.dev); self.vel = torch.zeros(B, 2, device=self.dev)
        self.yaw = torch.zeros(B, device=self.dev); self.goal = torch.zeros(B, 2, device=self.dev)
        self.opaque = torch.ones(B, self.rects.shape[1], dtype=torch.bool, device=self.dev)
        self.o_s = torch.zeros(B, K, device=self.dev)        # unfolded coordinate along the lane
        self.o_v = torch.zeros(B, K, device=self.dev)        # speed (>0)
        self.o_pos = torch.zeros(B, K, 2, device=self.dev); self.o_vel = torch.zeros(B, K, 2, device=self.dev)
        self.t = torch.zeros(B, dtype=torch.long, device=self.dev)
        self.prev_dist = torch.zeros(B, device=self.dev); self.prev_act = torch.zeros(B, 3, device=self.dev)
        self.stale = torch.full((B, self.cells.shape[0]), self.stale_cap, device=self.dev)
        # lanes: obstacles 0,1 patrol x=-2; 2,3 patrol x=+2 (vertical aisles); 4 patrols y=+-2.6 (horizontal)
        self.lane_vert = torch.tensor([True, True, True, True, False], device=self.dev)[:K]
        self.lane_c = torch.tensor([-2.0, -2.0, 2.0, 2.0, 2.6], device=self.dev)[:K]
        self.lane_L = torch.tensor([5.1, 5.1, 5.1, 5.1, 7.0], device=self.dev)[:K]   # half length
        # canonical movers (shared benchmark, BENCHMARK_SPEC.md): center + amplitude * sin(phase + w0 * mult * t)
        assert movers in ("lanes", "canonical")
        self.movers, self.freq_mult = movers, tuple(freq_mult)
        self.c_center = torch.tensor([[-2, 0], [2, 0], [0, 0.1], [-2, 3], [2, 3]], device=self.dev, dtype=torch.float)[:K]
        self.c_amp = torch.tensor([[0, 3.1], [0, 3.1], [4.5, 0], [0, 0.7], [0, 0.7]], device=self.dev, dtype=torch.float)[:K]
        self.c_w0 = torch.tensor([0.70, 0.85, 0.45, 0.60, 0.75], device=self.dev)[:K]
        self.c_park = torch.stack([torch.full((K,), 100.0, device=self.dev),
                                   100.0 + 2.0 * torch.arange(K, device=self.dev)], -1)   # far outside the map
        self.active = torch.tensor(mover_active, dtype=torch.bool, device=self.dev)[:K]
        # which movers the corner / trigger factor drives: junction crossers (lanes: 0, 2; canonical: 0, 1)
        self.corner_pick = torch.tensor([True, True, False, False, False] if movers == "canonical" else
                                        [True, False, True, False, False], device=self.dev)[:K]
        self.obs_dim = 8 + 2 * n_rays + 5 * K
        self.reset(torch.ones(B, dtype=torch.bool, device=self.dev))

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.dev)

    # ------------------------------------------------------------------ obstacles
    def _obs_kinematics(self, time=None):
        if self.movers == "canonical":
            time = self.t.float() * self.dt if time is None else time
            ang = self.c_phase + self.c_omega * time[:, None]
            pos = self.c_center[None] + self.c_amp[None] * ang.sin()[..., None]
            vel = self.c_amp[None] * (self.c_omega * ang.cos())[..., None]
            rest = self.c_center[None] + self.c_amp[None] * self.c_side[..., None]   # waiting at its turn point
            pos = torch.where(self.dormant[..., None], rest, pos)
            vel = torch.where(self.dormant[..., None], torch.zeros_like(vel), vel)
            off = ~self.active[None, :, None]
            self.o_pos = torch.where(off, self.c_park[None].expand_as(pos), pos)
            self.o_vel = torch.where(off, torch.zeros_like(vel), vel)
            return
        L = self.lane_L[None]
        u = torch.remainder(self.o_s + L, 4 * L)
        along = L - (u - 2 * L).abs()                                   # triangle wave in [-L, L]
        sgn = torch.where(u < 2 * L, 1.0, -1.0)
        lane = self.lane_c[None].expand_as(along)
        lane = torch.where(self.lane_vert[None], lane, lane * self.lane_side)  # horizontal: y = +-2.6
        vert = self.lane_vert[None]
        self.o_pos = torch.where(vert[..., None], torch.stack([lane, along], -1), torch.stack([along, lane], -1))
        v = sgn * self.o_v
        self.o_vel = torch.where(vert[..., None], torch.stack([torch.zeros_like(v), v], -1),
                                 torch.stack([v, torch.zeros_like(v)], -1))

    def reset(self, mask):
        B, K = self.B, self.K
        m2, m3 = mask[:, None], mask[:, None, None]
        pos = torch.stack([torch.full((B,), START[0], device=self.dev), (self._rand(B) - 0.5) * 0.4], -1)
        goal = torch.stack([torch.full((B,), GOAL[0], device=self.dev), (self._rand(B) - 0.5) * 0.4], -1)
        yaw = (self._rand(B) - 0.5) * 0.5
        L = self.lane_L[None].expand(B, -1)
        speed = self.o_speed[0] + self._rand(B, K) * (self.o_speed[1] - self.o_speed[0])
        s_rand = self._rand(B, K) * 4 * L
        # corner: obstacle 0 (x=-2) and 2 (x=+2) cross the central aisle when the drone arrives there
        t_arr = torch.tensor([4.5, 4.5, 8.5, 8.5, 0.0], device=self.dev)[:K] / (0.92 * self.vmax) + 0.4
        t_c = t_arr[None] + (self._rand(B, K) - 0.5) * 2.4                         # +-1.2 s
        dirn = self._rand(B, K) < 0.5
        s_c = torch.where(dirn, torch.zeros_like(L), 2 * L)                         # centre crossing, +y / -y
        s_align = s_c - speed * t_c
        aligned = torch.zeros(B, K, dtype=torch.bool, device=self.dev)
        if self.corner:
            aligned = self.corner_pick[None] & (self._rand(B, K) < self.p_corner)
        s0 = torch.where(aligned, s_align, s_rand)
        dormant = torch.zeros(B, K, dtype=torch.bool, device=self.dev)
        if self.movers == "canonical":
            phase = self._rand(B, K) * 2 * math.pi
            lo, hi = self.freq_mult
            omega = self.c_w0[None] * (lo + self._rand(B, K) * (hi - lo))
            c_side = torch.where(self._rand(B, K) < 0.5, -1.0, 1.0)
            self.c_phase = torch.where(m2, phase, getattr(self, "c_phase", phase))
            self.c_omega = torch.where(m2, omega, getattr(self, "c_omega", omega))
            self.c_side = torch.where(m2, c_side, getattr(self, "c_side", c_side))
            inf = torch.full((B, K), float("inf"), device=self.dev)
            self.c_release = torch.where(m2, inf, getattr(self, "c_release", inf))
            if self.corner and self.corner_mode == "trigger":
                dormant = aligned & self.active[None]
                lo, hi = self.trig_dist
                trig_d = lo + self._rand(B, K) * (hi - lo)
                lo, hi = self.trig_delay
                delta = lo + self._rand(B, K) * (hi - lo)
                self.trig_d = torch.where(m2, trig_d, getattr(self, "trig_d", trig_d))
                self.trig_delta = torch.where(m2, delta, getattr(self, "trig_delta", delta))
        elif self.corner and self.corner_mode == "trigger":
            dormant = aligned
            s0 = torch.where(dormant, torch.where(dirn, -L, L), s0)          # parked at the aisle end it comes from
            lo, hi = self.trig_dist
            trig_d = lo + self._rand(B, K) * (hi - lo)
            lo, hi = self.trig_delay
            delta = lo + self._rand(B, K) * (hi - lo)
            self.trig_d = torch.where(m2, trig_d, getattr(self, "trig_d", trig_d))
            self.trig_delta = torch.where(m2, delta, getattr(self, "trig_delta", delta))
            self.trig_v = torch.where(m2, speed, getattr(self, "trig_v", speed))
            self.trig_sc = torch.where(m2, s_c, getattr(self, "trig_sc", s_c))
            speed = torch.where(dormant, torch.zeros_like(speed), speed)
        self.dormant = torch.where(m2, dormant, getattr(self, "dormant", dormant))
        side = torch.where(self._rand(B, K) < 0.5, -1.0, 1.0)
        transp = (self._rand(B, self.rects.shape[1]) < 0.5) & self.transparent
        transp[:, self.n_shelves:] = False                                           # walls stay opaque
        self.pos = torch.where(m2, pos, self.pos); self.goal = torch.where(m2, goal, self.goal)
        self.yaw = torch.where(mask, yaw, self.yaw); self.vel = torch.where(m2, torch.zeros_like(self.vel), self.vel)
        self.o_s = torch.where(m2, s0, self.o_s); self.o_v = torch.where(m2, speed, self.o_v)
        self.lane_side = torch.where(m2, side, getattr(self, "lane_side", side))
        self.aligned = torch.where(m2, aligned, getattr(self, "aligned", aligned))
        self.opaque = torch.where(m2, ~transp, self.opaque)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)
        self.prev_act = torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act)
        self.stale = torch.where(m2, torch.full_like(self.stale, self.stale_cap), self.stale)
        self.prev_phi = torch.where(mask, torch.zeros_like(self.prev_phi), self.prev_phi)   # w = 0 at the start
        self._obs_kinematics()
        self.prev_dist = torch.where(mask, (self.goal - self.pos).norm(dim=-1), self.prev_dist)

    # ------------------------------------------------------------------ perception
    def _los_blocked(self, pts=None, origin=None):
        """Line of sight from the drone (or origin (B,2)) to pts (B,N,2) blocked by an opaque shelf/wall."""
        pts = self.o_pos if pts is None else pts
        origin = self.pos if origin is None else origin
        N, R = pts.shape[1], self.rects.shape[1]
        p0 = origin[:, None, None, :].expand(-1, N, R, -1)
        d = (pts - origin[:, None, :])[:, :, None, :].expand_as(p0)
        _, hit = seg_rect_hit(p0, d, self.rects[:, None])
        return (hit & self.opaque[:, None, :]).any(-1)

    def _visibility(self, blocked=None):
        rel = self.o_pos - self.pos[:, None, :]
        in_fov = wrap(torch.atan2(rel[..., 1], rel[..., 0]) - self.yaw[:, None]).abs() <= self.fov_half
        blocked = self._los_blocked() if blocked is None else blocked
        return (rel.norm(dim=-1) <= self.cam_range) & in_fov & ~blocked

    def _lidar(self):
        Rn = self.lidar_range
        p0 = self.pos[:, None, None, :].expand(-1, self.n_rays, self.rects.shape[1], -1)
        d = (self.ray_dir * Rn)[None, :, None, :].expand_as(p0)
        t_lo, hit = seg_rect_hit(p0, d, self.rects[:, None])
        t = torch.where(hit, t_lo.clamp(min=0.0), torch.full_like(t_lo, 2.0))
        tmin, idx = t.min(-1)
        transp_hit = (~self.opaque).gather(1, idx) & (tmin <= 1.0)
        return tmin.clamp(max=1.0) * Rn, transp_hit.float()

    def _peek_gain(self):
        """Route blind-spot uncertainty cleared this step (cells 0.8-2.5 m beside the next 5 m toward the goal)."""
        rel = self.cells[None] - self.pos[:, None, :]
        dist = rel.norm(dim=-1)
        in_fov = wrap(torch.atan2(rel[..., 1], rel[..., 0]) - self.yaw[:, None]).abs() <= self.fov_half
        cand = (dist <= self.cam_range) & in_fov & self.cell_free[None]
        seen = cand & ~self._los_blocked(self.cells[None].expand(self.B, -1, -1))
        val = seen.float() * self.stale / self.stale_cap
        gdir = self.goal - self.pos
        gdir = gdir / gdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ahead = self.pos[:, None, :] + gdir[:, None, :] * torch.linspace(0, 5.0, 11, device=self.dev)[None, :, None]
        d_route = (self.cells[None, :, None, :] - ahead[:, None]).norm(dim=-1).min(-1).values
        side = (d_route > 0.8) & (d_route <= 2.5)
        self.stale = torch.where(seen, torch.zeros_like(self.stale), (self.stale + 1).clamp(max=self.stale_cap))
        return val.sum(-1), (val * side.float()).sum(-1)

    def _phi(self):
        """Potential: -(weighted staleness of the side aisles of the junctions being approached)."""
        U = (self.stale / self.stale_cap) @ self.jcell_f.T                          # (B, 2)
        before = torch.tensor(JUNCTIONS_X, device=self.dev)[None] - self.pos[:, 0:1]
        w = ((3.0 - before) / 2.0).clamp(0, 1) * ((before + 1.0) / 0.5).clamp(0, 1)
        return -self.pbrs * (w * U).sum(-1), U

    def observe(self):
        vis = self._visibility()
        gd = self.goal - self.pos
        gn = gd.norm(dim=-1, keepdim=True)
        ego = torch.cat([self.vel / self.vmax, self.yaw.cos()[:, None], self.yaw.sin()[:, None],
                         gd / gn.clamp(min=1e-6), gn / 13.0, (self.t.float() / self.max_steps)[:, None]], -1)
        rng, tr = self._lidar()
        self._last_lidar = rng
        rel = self.o_pos - self.pos[:, None, :]
        if self.obs_mode == "oracle":
            flag = (rel.norm(dim=-1) <= self.lidar_range).float()
        else:
            if self.no_look:
                gd_ = self.goal - self.pos
                yaw_fwd = torch.atan2(gd_[:, 1], gd_[:, 0])
                in_fwd = wrap(torch.atan2(rel[..., 1], rel[..., 0]) - yaw_fwd[:, None]).abs() <= self.fov_half
                vis = vis & in_fwd          # keep only what a goal-facing camera at the same spot would see
            if self.no_side:                # teammate's no_side: drop sightings a ray from the aisle centreline
                centre = torch.stack([self.pos[:, 0], torch.zeros_like(self.pos[:, 0])], -1)   # (same x, y=0)
                vis = vis & ~self._los_blocked(origin=centre)                                  # would not get
            flag = vis.float()
        per = torch.cat([flag[..., None], flag[..., None] * rel / 4.0, flag[..., None] * self.o_vel / 1.5], -1)
        return torch.cat([ego, (self.lidar_range - rng) / self.lidar_range, tr, per.flatten(1)], -1)

    def privileged(self):
        """Ground truth of every obstacle within 4 m (training-only input for critic / auxiliary loss)."""
        rel = self.o_pos - self.pos[:, None, :]
        flag = (rel.norm(dim=-1) <= self.lidar_range).float()
        return torch.cat([flag[..., None], flag[..., None] * rel / 4.0, flag[..., None] * self.o_vel / 1.5], -1).flatten(1)

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = action.clamp(-1, 1)
        vcmd = a[:, :2] * self.vmax
        wcmd = a[:, 2] * self.wmax
        self.vel = self.vel + self.alpha * (vcmd - self.vel)
        self.pos = self.pos + self.vel * self.dt
        if self.yaw_fixed:                       # NavRL deployment: heading always toward the goal
            gd = self.goal - self.pos
            self.yaw = torch.atan2(gd[:, 1], gd[:, 0])
            wcmd = torch.zeros_like(wcmd)
        else:
            self.yaw = wrap(self.yaw + wcmd * self.dt)
        if self.movers == "canonical":
            now = (self.t + 1).float() * self.dt
            if self.corner and self.corner_mode == "trigger":
                # armed crosser waits at its turn point; once the drone is within trig_d of that junction it
                # waits a bit more, then swings so it crosses the central aisle delta s after the drone's
                # nominal arrival (a quarter period after leaving the turn point)
                fire = self.dormant & torch.isinf(self.c_release) & \
                    (self.pos[:, 0:1] >= self.c_center[None, :, 0] - self.trig_d)
                quarter = (math.pi / 2) / self.c_omega
                wait = (self.trig_d / (0.92 * self.vmax) + self.trig_delta - quarter).clamp(min=0.0)
                self.c_release = torch.where(fire, now[:, None] + wait, self.c_release)
                go = self.dormant & (now[:, None] >= self.c_release)
                self.c_phase = torch.where(go, self.c_side * (math.pi / 2) - self.c_omega * now[:, None], self.c_phase)
                self.dormant = self.dormant & ~go
            self._obs_kinematics(now)
            self.t = self.t + 1
        else:
            self._step_lanes()

        rel = self.o_pos - self.pos[:, None, :]
        return self._finish_step(a, wcmd, rel)

    def _step_lanes(self):
        if self.corner and self.corner_mode == "trigger":
            fire = self.dormant & (self.pos[:, 0:1] >= self.lane_c[None] - self.trig_d)
            if fire.any():
                tau = (self.trig_d / (0.92 * self.vmax) + self.trig_delta).clamp(min=0.5)
                L = self.lane_L[None].expand_as(tau)
                d0 = (self.trig_v * tau).clamp(max=L - 0.1)
                self.o_s = torch.where(fire, self.trig_sc - d0, self.o_s)
                self.o_v = torch.where(fire, d0 / tau, self.o_v)
                self.dormant = self.dormant & ~fire
        self.o_s = self.o_s + self.o_v * self.dt
        self._obs_kinematics()
        self.t = self.t + 1

    def _finish_step(self, a, wcmd, rel):
        d_dyn = rel.norm(dim=-1)
        coll_dyn = (d_dyn < self.r_ego + self.r_dyn).any(-1)
        r = self.rects
        cx = torch.maximum(torch.minimum(self.pos[:, None, 0], r[..., 1]), r[..., 0])
        cy = torch.maximum(torch.minimum(self.pos[:, None, 1], r[..., 3]), r[..., 2])
        d_stat = torch.sqrt((self.pos[:, None, 0] - cx) ** 2 + (self.pos[:, None, 1] - cy) ** 2)
        coll_stat = (d_stat < self.r_ego).any(-1)
        collision = coll_dyn | coll_stat
        dist = (self.goal - self.pos).norm(dim=-1)
        success = (dist < 0.5) & ~collision
        timeout = (self.t >= self.max_steps) & ~collision & ~success
        done = collision | success | timeout
        blocked = self._los_blocked()
        vis = self._visibility(blocked)

        remaining = (self.max_steps - self.t).float().clamp(min=0)
        reward = (self.prev_dist - dist) - self.time_cost
        min_lidar, _ = self._lidar()
        reward = reward - 0.5 * torch.relu(0.45 - min_lidar.min(-1).values)
        reward = reward + 10.0 * success.float() - (self.r_coll + self.time_cost * remaining) * collision.float()
        prox = 0.2 * torch.relu(1.0 - (d_dyn - self.r_ego - self.r_dyn)).sum(-1)
        if self.prox_mode == "speed":           # waiting next to passing traffic is not penalised, moving close is
            prox = prox * (self.vel.norm(dim=-1) / self.vmax).clamp(max=1.0)
        if self.prox_mode != "none":
            reward = reward - prox
        reward = reward - 0.01 * a[:, 2] ** 2 - 0.01 * ((a - self.prev_act) ** 2).sum(-1)
        if self.track_grid:
            gain, gain_route = self._peek_gain()
        else:
            gain = gain_route = torch.zeros_like(dist)
        if self.r_peek > 0:                       # route blind spots x forward progress (v2)
            gate = ((self.prev_dist - dist) / self.dt / 1.0).clamp(0, 1)
            reward = reward + self.r_peek * (gain_route / 5.0).clamp(max=1.0) * gate
        shaping = torch.zeros_like(dist)
        if self.pbrs > 0:                         # potential-based shaping (policy invariant)
            phi, _ = self._phi()
            phi = torch.where(done, torch.zeros_like(phi), phi)
            shaping = self.pbrs_gamma * phi - self.prev_phi
            reward = reward + shaping
            self.prev_phi = phi
        self.prev_dist = dist
        self.prev_act = a

        # ---- diagnostics
        jx = torch.tensor(JUNCTIONS_X, device=self.dev)
        before = jx[None] - self.pos[:, 0:1]                                # distance to each junction ahead
        appr = (before > 0.6) & (before < 2.6) & (self.pos[:, 1:2].abs() < 0.8)   # approach zone (B,2)
        near_corner = appr.any(-1)
        jsel = appr.float().argmax(-1)                                     # which junction is being approached
        occ = self.occl_idx[jsel]                                          # (B,2) shelf indices
        corner_transp = (~self.opaque).gather(1, occ).float().mean(-1)     # 0 / 0.5 / 1
        bearing = torch.atan2(rel[..., 1], rel[..., 0])
        speed = self.vel.norm(dim=-1)
        info = dict(success=success, collision=collision, coll_dyn=coll_dyn, coll_stat=coll_stat,
                    timeout=timeout, vis=vis, blocked=blocked, relevant=d_dyn < 4.0,
                    gaze_err=wrap(bearing - self.yaw[:, None]).abs(), speed=speed,
                    heading_dev=wrap(self.yaw - torch.atan2(self.vel[:, 1], self.vel[:, 0])).abs(),
                    yaw_rate=wcmd.abs(), near_corner=near_corner, corner_transp=corner_transp,
                    look_side=self.yaw.sin().abs(), lateral=self.pos[:, 1].abs(),
                    peek_gain=gain, peek_route=gain_route, shaping=shaping, aligned=self.aligned.clone(), t=self.t.clone())
        if self.auto_reset:
            self.reset(done)
        return self.observe(), reward, done, info
