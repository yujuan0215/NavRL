"""3D GPU-vectorised version of the shared warehouse, aligned with the shared benchmark where practical.

See PLAN_3D.md for the comparison with feat/shared-benchmark docs/BENCHMARK_SPEC.md. In short:
  - map: 12 shelves 2.4 x 1.0 x 2.6 m at x in {-4,0,4}, y in {-3.9,-1.3,1.3,3.9}; start (-6.5,0,1.2) -> goal (6.5,0,1.2)
  - bounds |x|<=7.8, |y|<=5.5, 0.35<=z<=2.2 (leaving them is a collision); collision = drone centre inside a box
    padded by 0.20 m on each axis (shelves and 0.44 m mover cubes), checked at 2 sub-steps per 0.1 s step
  - success: 3D distance < 0.4 m without collision; 250 steps (25 s)
  - drone: horizontal speed vector <= 1.3038 m/s, vertical +-0.45 m/s, first-order lag (tau 0.4 s horizontal,
    0.3 s vertical), yaw rate <= 0.8 rad/s (yaw_fixed: heading locked to +x, the benchmark's identity heading)
  - camera for moving obstacles: horizontal FOV fov_deg in 10 deg steps x elevations (-10, 0, 10, 20) deg, 4 m;
    a mover is seen if at least one ray hits its cube before any static surface and before other movers
  - sensor="lidar" (batches 3D-A/3D-B v1): extra static LiDAR, 360 deg every 10 deg x the same 4 elevations
    (144 rays), 4 m, static surfaces only; observation: ego (10) + LiDAR (144) + 5 mover slots x 8
  - sensor="shared" (the benchmark's packet, feat/shared-benchmark sensor.py): only the camera fan above is a depth
    sensor; each ray returns the nearest surface among floor, shelves and mover cubes (no walls; static wins ties),
    rotating with heading, horizontal-major with elevation fastest, encoded (4 - depth) / 4. Slots: movers that
    win at least one ray, ranked by that closest hit distance; per slot valid, world-aligned rel / 4, world
    velocity / 1.5, hit distance / 4. observation: ego (10) + depth (n_az x 4) + 5 slots x 8. This maps 1:1 from
    the benchmark's depth (n_az, 4) and dynamic (5, 10) fields, so checkpoints run in Isaac through the adapter.
    The 360 deg static LiDAR is still computed for the reward's shelf-proximity term (truth is allowed in rewards).
  - action (4): x, y, z velocity and yaw rate, each in [-1, 1]
Movers: "lanes" (the 2D scene's side-aisle patrols at z=1.2) or "canonical" (the benchmark's sinusoidal cubes,
including the +-0.1 m vertical motion). corner/trigger, p_corner, mover_active, freq_mult, prox_mode, r_coll,
time_cost, no_look, no_side behave as in shared_env.py. Not implemented here: transparent shelves, r_peek, pbrs.
z_bounds (default 0.35-2.2, the benchmark envelope): (0.9, 1.5) is a flight corridor (altitude clamp by the flight
controller, not a crash; a crash version made RL collapse into hovering) that the mover cubes
(centre 1.2 +- 0.1 m, padded half-size 0.42 m) block completely, so they cannot be overflown or underflown
(batch 3D-A showed RL otherwise climbs to z ~ 1.8 and passes over every mover). The corridor is applied as a
command filter, alt_filter() below (also used by the Isaac adapter so both simulators enforce the same rule), with
the position clamp as a backstop.
"""
import math
import torch
from warehouse_env import wrap

ROWS_Y = (-3.9, -1.3, 1.3, 3.9)
COLS_X = (-4.0, 0.0, 4.0)
SHELF_W, SHELF_D, SHELF_H = 2.4, 1.0, 2.6
START, GOAL = (-6.5, 0.0, 1.2), (6.5, 0.0, 1.2)
JUNCTIONS_X = (-2.0, 2.0)
BOUNDS = (7.8, 5.5, 0.35, 2.2)
ELEV = (-10.0, 0.0, 10.0, 20.0)
CRUISE_Z = 1.2


def alt_filter(z, vz, z_lo, z_hi, vzmax=0.45, horizon=0.5):
    """Altitude-hold corridor as a command filter: limit the vertical velocity command (m/s) so that the drone
    would reach at most the band edge within `horizon` seconds. Works on tensors of matching shape."""
    lo = ((z_lo - z) / horizon).clamp(-vzmax, vzmax)
    hi = ((z_hi - z) / horizon).clamp(-vzmax, vzmax)
    return torch.maximum(torch.minimum(vz, hi), lo)


def ray_boxes(o, d, lo, hi, rmax):
    """Distance along unit rays to axis-aligned boxes. o (B,3), d (B,R,3), lo/hi (B,M,3) -> (B,R,M), inf if no hit."""
    o = o[:, None, None, :]
    d = d[:, :, None, :]
    lo, hi = lo[:, None], hi[:, None]
    par = d.abs() < 1e-9
    inv = 1.0 / torch.where(par, torch.ones_like(d), d)
    t1, t2 = (lo - o) * inv, (hi - o) * inv
    tmin = torch.where(par, torch.full_like(t1, -1e9), torch.minimum(t1, t2))
    tmax = torch.where(par, torch.full_like(t1, 1e9), torch.maximum(t1, t2))
    inside_par = ((o >= lo) & (o <= hi)) | ~par
    near, far = tmin.amax(-1), tmax.amin(-1)
    ok = inside_par.all(-1) & (far >= near.clamp(min=0.0)) & (near <= rmax)
    return torch.where(ok, near.clamp(min=0.0), torch.full_like(near, float("inf")))


class SharedWarehouseEnv3D:
    is3d = True

    def __init__(self, num_envs, device="cuda", K=5, fov_deg=90.0, cam_range=4.0, lidar_range=4.0, dt=0.1,
                 max_steps=250, obs_mode="mask", corner=False, time_cost=0.03, yaw_fixed=False, auto_reset=True,
                 seed=0, vmax=1.3038404810405297, vzmax=0.45, wmax=0.8, o_speed=(0.5, 1.5), no_look=False,
                 no_side=False, prox_mode="full", corner_mode="timed", p_corner=0.8, trig_dist=(3.5, 4.5),
                 trig_delay=(-0.5, 4.0), r_coll=10.0, movers="lanes", mover_active=(1, 1, 1, 1, 1),
                 freq_mult=(0.8, 1.2), r_alt=0.02, pbrs=0.0, r_peek=0.0, transparent=False, z_bounds=(0.35, 2.2),
                 sensor="lidar", **_):
        assert pbrs == 0 and r_peek == 0 and not transparent, "not implemented in the 3D env"
        assert corner_mode in ("timed", "trigger") and movers in ("lanes", "canonical") and sensor in ("lidar", "shared")
        self.sensor = sensor
        self.B, self.dev, self.K = num_envs, torch.device(device), K
        self.fov_half = math.radians(fov_deg) / 2
        self.cam_range, self.lidar_range, self.dt, self.max_steps = cam_range, lidar_range, dt, max_steps
        self.obs_mode, self.corner, self.time_cost, self.yaw_fixed = obs_mode, corner, time_cost, yaw_fixed
        self.auto_reset, self.vmax, self.vzmax, self.wmax = auto_reset, vmax, vzmax, wmax
        self.o_speed, self.no_look, self.no_side, self.prox_mode = o_speed, no_look, no_side, prox_mode
        self.corner_mode, self.p_corner = corner_mode, p_corner
        self.trig_dist, self.trig_delay, self.r_coll, self.r_alt = tuple(trig_dist), tuple(trig_delay), r_coll, r_alt
        self.movers, self.freq_mult = movers, tuple(freq_mult)
        # flight band enforced by the flight controller (altitude clamp, not a crash); (0.9, 1.5) is a corridor
        # the 0.44 m mover cubes block completely. Leaving the benchmark envelope (0.35-2.2) is still a failure.
        self.z_lo, self.z_hi = z_bounds
        self.alpha_h, self.alpha_z = 1 - math.exp(-dt / 0.4), 1 - math.exp(-dt / 0.3)
        self.r_ego, self.r_dyn, self.half = 0.20, 0.22, 0.22
        self.pad = self.r_ego + self.half                       # 0.42: padded cube half-size
        self.g = torch.Generator(device=self.dev); self.g.manual_seed(seed)
        dev = self.dev
        # static boxes: 12 shelves + 4 boundary walls (walls only matter for sensing; bounds are checked directly)
        sh = [[x - SHELF_W / 2, y - SHELF_D / 2, 0.0, x + SHELF_W / 2, y + SHELF_D / 2, SHELF_H]
              for y in ROWS_Y for x in COLS_X]
        bx, by = BOUNDS[0], BOUNDS[1]
        walls = [[-bx - 1, -by - 1, 0, -bx, by + 1, 3], [bx, -by - 1, 0, bx + 1, by + 1, 3],
                 [-bx - 1, -by - 1, 0, bx + 1, -by, 3], [-bx - 1, by, 0, bx + 1, by + 1, 3]]
        sb = torch.tensor(sh + walls, device=dev, dtype=torch.float)
        self.n_shelves = len(sh)
        self.s_lo = sb[None, :, :3].expand(num_envs, -1, -1).contiguous()
        self.s_hi = sb[None, :, 3:].expand(num_envs, -1, -1).contiguous()
        self.rects = torch.stack([sb[:, 0], sb[:, 3], sb[:, 1], sb[:, 4]], -1)[None].expand(num_envs, -1, -1)  # 2D footprints (rules)
        # surfaces the camera / depth fan sees: legacy mode keeps the walls; the benchmark packet sees floor + shelves
        if sensor == "shared":
            vb = torch.tensor(sh + [[-50.0, -50.0, -1.0, 50.0, 50.0, 0.0]], device=dev)
            self.v_lo = vb[None, :, :3].expand(num_envs, -1, -1).contiguous()
            self.v_hi = vb[None, :, 3:].expand(num_envs, -1, -1).contiguous()
        else:
            self.v_lo, self.v_hi = self.s_lo, self.s_hi
        self.opaque = torch.ones(num_envs, sb.shape[0], dtype=torch.bool, device=dev)
        self.occl_idx = torch.tensor([[r * 3 + c for r in (1, 2)] for c in (0, 1)], device=dev)
        # ray fans
        el = torch.tensor(ELEV, device=dev).deg2rad()
        az_c = torch.arange(-fov_deg / 2, fov_deg / 2 + 1e-6, 10.0, device=dev).deg2rad()
        A, E = torch.meshgrid(az_c, el, indexing="ij")
        self.cam_az, self.cam_el = A.flatten(), E.flatten()
        az_l = torch.arange(0, 360, 10.0, device=dev).deg2rad()
        A, E = torch.meshgrid(az_l, el, indexing="ij")
        self.lidar_dir = torch.stack([E.cos() * A.cos(), E.cos() * A.sin(), E.sin()], -1).reshape(-1, 3)
        self.n_lidar = self.lidar_dir.shape[0]
        self.n_cam = self.cam_az.shape[0]
        # movers
        self.lane_vert = torch.tensor([True, True, True, True, False], device=dev)[:K]
        self.lane_c = torch.tensor([-2.0, -2.0, 2.0, 2.0, 2.6], device=dev)[:K]
        self.lane_L = torch.tensor([5.1, 5.1, 5.1, 5.1, 7.0], device=dev)[:K]
        self.c_center = torch.tensor([[-2, 0, 1.2], [2, 0, 1.2], [0, 0.1, 1.2], [-2, 3, 1.2], [2, 3, 1.2]], device=dev)[:K]
        self.c_amp = torch.tensor([[0, 3.1, 0.1], [0, 3.1, 0.1], [4.5, 0, 0.1], [0, 0.7, 0.1], [0, 0.7, 0.1]], device=dev)[:K]
        self.c_w0 = torch.tensor([0.70, 0.85, 0.45, 0.60, 0.75], device=dev)[:K]
        self.c_park = torch.stack([torch.full((K,), 100.0, device=dev), 100.0 + 2.0 * torch.arange(K, device=dev),
                                   torch.full((K,), CRUISE_Z, device=dev)], -1)
        self.active = torch.tensor(mover_active, dtype=torch.bool, device=dev)[:K]
        self.corner_pick = torch.tensor([True, True, False, False, False] if movers == "canonical" else
                                        [True, False, True, False, False], device=dev)[:K]
        B = num_envs
        self.pos = torch.zeros(B, 3, device=dev); self.vel = torch.zeros(B, 3, device=dev)
        self.yaw = torch.zeros(B, device=dev); self.goal = torch.tensor(GOAL, device=dev).repeat(B, 1)
        self.o_s = torch.zeros(B, K, device=dev); self.o_v = torch.zeros(B, K, device=dev)
        self.o_pos = torch.zeros(B, K, 3, device=dev); self.o_vel = torch.zeros(B, K, 3, device=dev)
        self.t = torch.zeros(B, dtype=torch.long, device=dev)
        self.prev_dist = torch.zeros(B, device=dev); self.prev_act = torch.zeros(B, 4, device=dev)
        self.act_dim = 4
        self.w_scale = 1.0                                       # yaw-rate scale (train.py head_unlock curriculum)
        self.obs_dim = 10 + (self.n_cam if sensor == "shared" else self.n_lidar) + 8 * K
        self.reset(torch.ones(B, dtype=torch.bool, device=dev))

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.dev)

    # ------------------------------------------------------------------ movers
    def _kinematics(self, time):
        K = self.K
        if self.movers == "canonical":
            ang = self.c_phase + self.c_omega * time[:, None]
            pos = self.c_center[None] + self.c_amp[None] * ang.sin()[..., None]
            vel = self.c_amp[None] * (self.c_omega * ang.cos())[..., None]
            rest = self.c_center[None] + self.c_amp[None] * torch.stack(
                [self.c_side, self.c_side, torch.zeros_like(self.c_side)], -1)
            pos = torch.where(self.dormant[..., None], rest, pos)
            vel = torch.where(self.dormant[..., None], torch.zeros_like(vel), vel)
        else:
            L = self.lane_L[None]
            u = torch.remainder(self.o_s + L, 4 * L)
            along = L - (u - 2 * L).abs()
            sgn = torch.where(u < 2 * L, 1.0, -1.0)
            lane = self.lane_c[None].expand_as(along)
            lane = torch.where(self.lane_vert[None], lane, lane * self.lane_side)
            vert = self.lane_vert[None, :, None]
            z = torch.full_like(along, CRUISE_Z)
            pos = torch.where(vert, torch.stack([lane, along, z], -1), torch.stack([along, lane, z], -1))
            v = sgn * self.o_v
            zero = torch.zeros_like(v)
            vel = torch.where(vert, torch.stack([zero, v, zero], -1), torch.stack([v, zero, zero], -1))
        off = ~self.active[None, :, None]
        self.o_pos = torch.where(off, self.c_park[None].expand_as(pos), pos)
        self.o_vel = torch.where(off, torch.zeros_like(vel), vel)

    def reset(self, mask):
        B, K, dev = self.B, self.K, self.dev
        m2 = mask[:, None]
        L = self.lane_L[None].expand(B, -1)
        speed = self.o_speed[0] + self._rand(B, K) * (self.o_speed[1] - self.o_speed[0])
        s_rand = self._rand(B, K) * 4 * L
        t_arr = torch.tensor([4.5, 4.5, 8.5, 8.5, 0.0], device=dev)[:K] / (0.92 * 1.2) + 0.4
        t_c = t_arr[None] + (self._rand(B, K) - 0.5) * 2.4
        dirn = self._rand(B, K) < 0.5
        s_c = torch.where(dirn, torch.zeros_like(L), 2 * L)
        aligned = torch.zeros(B, K, dtype=torch.bool, device=dev)
        if self.corner:
            aligned = self.corner_pick[None] & (self._rand(B, K) < self.p_corner) & self.active[None]
        s0 = torch.where(aligned, s_c - speed * t_c, s_rand)
        dormant = torch.zeros(B, K, dtype=torch.bool, device=dev)
        trig = self.corner and self.corner_mode == "trigger"
        if trig:
            lo, hi = self.trig_dist; trig_d = lo + self._rand(B, K) * (hi - lo)
            lo, hi = self.trig_delay; delta = lo + self._rand(B, K) * (hi - lo)
            self.trig_d = torch.where(m2, trig_d, getattr(self, "trig_d", trig_d))
            self.trig_delta = torch.where(m2, delta, getattr(self, "trig_delta", delta))
            dormant = aligned
        if self.movers == "canonical":
            phase = self._rand(B, K) * 2 * math.pi
            lo, hi = self.freq_mult
            omega = self.c_w0[None] * (lo + self._rand(B, K) * (hi - lo))
            c_side = torch.where(self._rand(B, K) < 0.5, -1.0, 1.0)
            inf = torch.full((B, K), float("inf"), device=dev)
            self.c_phase = torch.where(m2, phase, getattr(self, "c_phase", phase))
            self.c_omega = torch.where(m2, omega, getattr(self, "c_omega", omega))
            self.c_side = torch.where(m2, c_side, getattr(self, "c_side", c_side))
            self.c_release = torch.where(m2, inf, getattr(self, "c_release", inf))
        elif trig:
            s0 = torch.where(dormant, torch.where(dirn, -L, L), s0)
            self.trig_v = torch.where(m2, speed, getattr(self, "trig_v", speed))
            self.trig_sc = torch.where(m2, s_c, getattr(self, "trig_sc", s_c))
            speed = torch.where(dormant, torch.zeros_like(speed), speed)
        side = torch.where(self._rand(B, K) < 0.5, -1.0, 1.0)
        self.dormant = torch.where(m2, dormant, getattr(self, "dormant", dormant))
        self.aligned = torch.where(m2, aligned, getattr(self, "aligned", aligned))
        self.lane_side = torch.where(m2, side, getattr(self, "lane_side", side))
        self.o_s = torch.where(m2, s0, self.o_s); self.o_v = torch.where(m2, speed, self.o_v)
        start = torch.tensor(START, device=dev).repeat(B, 1)
        self.pos = torch.where(m2, start, self.pos)
        self.vel = torch.where(m2, torch.zeros_like(self.vel), self.vel)
        self.yaw = torch.where(mask, torch.zeros_like(self.yaw), self.yaw)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)
        self.prev_act = torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act)
        self._kinematics(self.t.float() * self.dt)
        self.prev_dist = torch.where(mask, (self.goal - self.pos).norm(dim=-1), self.prev_dist)

    # ------------------------------------------------------------------ perception
    def _cam_dirs(self, yaw):
        az = yaw[:, None] + self.cam_az[None]
        el = self.cam_el[None].expand_as(az)
        return torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1)

    def _scan(self, yaw=None, origin=None):
        """Camera / depth fan. Returns depth (B,R) clamped to range, mover visibility (B,K) (hit first by at least
        one ray; static wins ties: benchmark nearest-surface rule) and each mover's closest qualifying hit (B,K)."""
        yaw = self.yaw if yaw is None else yaw
        o = self.pos if origin is None else origin
        d = self._cam_dirs(yaw)
        ds = ray_boxes(o, d, self.v_lo, self.v_hi, self.cam_range).amin(-1)                    # (B,R)
        dd = ray_boxes(o, d, self.o_pos - self.half, self.o_pos + self.half, self.cam_range)   # (B,R,K)
        dmin, idx = dd.min(-1)
        ok = (dmin <= self.cam_range) & (dmin < ds)
        hit = torch.nn.functional.one_hot(idx, self.K).bool() & ok[..., None]
        hd = torch.where(hit, dmin[..., None], torch.full_like(dd, float("inf"))).amin(1)       # (B,K)
        depth = torch.minimum(ds, dmin).clamp(max=self.cam_range)
        return depth, hit.any(1), hd

    def _visibility(self, yaw=None, origin=None):
        """(B,K): mover hit first by at least one camera ray (benchmark nearest-surface rule)."""
        return self._scan(yaw, origin)[1]

    def _los_blocked(self, origin=None):
        """(B,K): segment from origin (default: drone) to each mover centre crosses a static box."""
        o = self.pos if origin is None else origin
        rel = self.o_pos - o[:, None, :]
        dist = rel.norm(dim=-1).clamp(min=1e-6)
        ds = ray_boxes(o, rel / dist[..., None], self.s_lo, self.s_hi, 50.0).amin(-1)
        return ds < dist

    def _lidar(self):
        d = self.lidar_dir[None].expand(self.B, -1, -1)
        return ray_boxes(self.pos, d, self.s_lo, self.s_hi, self.lidar_range).amin(-1).clamp(max=self.lidar_range)

    def observe(self):
        rel = self.o_pos - self.pos[:, None, :]
        dist = rel.norm(dim=-1)
        depth, vis_cam, hd = self._scan()
        if self.obs_mode == "oracle":
            vis = dist <= self.lidar_range
        else:
            vis = vis_cam
            if self.no_look:                 # keep only sightings inside a goal-facing camera's horizontal FOV
                gd = self.goal - self.pos
                fwd = torch.atan2(gd[:, 1], gd[:, 0])
                vis = vis & (wrap(torch.atan2(rel[..., 1], rel[..., 0]) - fwd[:, None]).abs() <= self.fov_half)
            if self.no_side:                 # drop sightings blocked from the aisle centreline (same x, z)
                centre = torch.stack([self.pos[:, 0], torch.zeros_like(self.pos[:, 0]), self.pos[:, 2]], -1)
                vis = vis & ~self._los_blocked(centre)
        self._last_vis = vis
        if self.sensor == "shared" and self.obs_mode != "oracle":
            dist = torch.where(vis, hd, torch.zeros_like(hd))   # slots carry / rank by closest qualifying hit
        key = torch.where(vis, dist, torch.full_like(dist, 1e3))
        order = key.argsort(-1)
        g = lambda x: x.gather(1, order[..., None].expand(-1, -1, x.shape[-1])) if x.dim() == 3 else x.gather(1, order)
        v = g(vis).float()
        slots = torch.cat([v[..., None], v[..., None] * g(rel) / 4.0, v[..., None] * g(self.o_vel) / 1.5,
                           v[..., None] * g(dist)[..., None] / 4.0], -1)
        gd = self.goal - self.pos
        gn = gd.norm(dim=-1, keepdim=True)
        ego = torch.cat([self.vel[:, :2] / self.vmax, self.vel[:, 2:3] / self.vzmax, self.yaw.cos()[:, None],
                         self.yaw.sin()[:, None], gd / gn.clamp(min=1e-6), gn / 13.0,
                         (self.pos[:, 2:3] - CRUISE_Z)], -1)
        if self.sensor == "shared":
            return torch.cat([ego, (self.cam_range - depth) / self.cam_range, slots.flatten(1)], -1)
        lid = self._lidar()
        self._last_lidar = lid
        return torch.cat([ego, (self.lidar_range - lid) / self.lidar_range, slots.flatten(1)], -1)

    def privileged(self):
        rel = self.o_pos - self.pos[:, None, :]
        flag = (rel.norm(dim=-1) <= self.lidar_range).float()
        return torch.cat([flag[..., None], flag[..., None] * rel / 4.0, flag[..., None] * self.o_vel / 1.5], -1).flatten(1)

    # ------------------------------------------------------------------ step
    def _collide(self, p, o):
        rel = (o - p[:, None, :]).abs()
        coll_dyn = (rel < self.pad).all(-1).any(-1)
        inside = ((p[:, None, :] > self.s_lo[:, :self.n_shelves] - self.r_ego) &
                  (p[:, None, :] < self.s_hi[:, :self.n_shelves] + self.r_ego)).all(-1).any(-1)
        bx, by = BOUNDS[0], BOUNDS[1]
        z0, z1 = BOUNDS[2], BOUNDS[3]
        out = (p[:, 0].abs() > bx) | (p[:, 1].abs() > by) | (p[:, 2] < z0) | (p[:, 2] > z1)
        return coll_dyn, inside | out

    def step(self, action):
        a = action.clamp(-1, 1)
        vh = a[:, :2] * self.vmax
        vh = vh * (self.vmax / vh.norm(dim=-1, keepdim=True).clamp(min=self.vmax))   # horizontal magnitude limit
        vz = a[:, 2:3] * self.vzmax
        corridor = (self.z_lo, self.z_hi) != (BOUNDS[2], BOUNDS[3])
        if corridor:                                                     # altitude-hold command filter
            vz = alt_filter(self.pos[:, 2:3], vz, self.z_lo, self.z_hi, self.vzmax)
        wcmd = a[:, 3] * self.wmax * self.w_scale
        p0, o0 = self.pos.clone(), self.o_pos.clone()
        self.vel = torch.cat([self.vel[:, :2] + self.alpha_h * (vh - self.vel[:, :2]),
                              self.vel[:, 2:] + self.alpha_z * (vz - self.vel[:, 2:])], -1)
        self.pos = self.pos + self.vel * self.dt
        if corridor:                                                     # backstop: hard altitude clamp
            zc = self.pos[:, 2].clamp(self.z_lo, self.z_hi)
            hit = zc != self.pos[:, 2]
            self.pos = torch.cat([self.pos[:, :2], zc[:, None]], -1)
            self.vel = torch.cat([self.vel[:, :2], torch.where(hit[:, None], torch.zeros_like(self.vel[:, 2:]), self.vel[:, 2:])], -1)
        if self.yaw_fixed:
            self.yaw = torch.zeros_like(self.yaw); wcmd = torch.zeros_like(wcmd)
        else:
            self.yaw = wrap(self.yaw + wcmd * self.dt)
        now = (self.t + 1).float() * self.dt
        trig = self.corner and self.corner_mode == "trigger"
        if self.movers == "canonical":
            if trig:
                fire = self.dormant & torch.isinf(self.c_release) & \
                    (self.pos[:, 0:1] >= self.c_center[None, :, 0] - self.trig_d)
                quarter = (math.pi / 2) / self.c_omega
                wait = (self.trig_d / (0.92 * 1.2) + self.trig_delta - quarter).clamp(min=0.0)
                self.c_release = torch.where(fire, now[:, None] + wait, self.c_release)
                go = self.dormant & (now[:, None] >= self.c_release)
                self.c_phase = torch.where(go, self.c_side * (math.pi / 2) - self.c_omega * now[:, None], self.c_phase)
                self.dormant = self.dormant & ~go
        else:
            if trig:
                fire = self.dormant & (self.pos[:, 0:1] >= self.lane_c[None] - self.trig_d)
                tau = (self.trig_d / (0.92 * 1.2) + self.trig_delta).clamp(min=0.5)
                d0 = (self.trig_v * tau).clamp(max=self.lane_L[None] - 0.1)
                self.o_s = torch.where(fire, self.trig_sc - d0, self.o_s)
                self.o_v = torch.where(fire, d0 / tau, self.o_v)
                self.dormant = self.dormant & ~fire
            self.o_s = self.o_s + self.o_v * self.dt
        self._kinematics(now)
        self.t = self.t + 1

        coll_dyn = torch.zeros(self.B, dtype=torch.bool, device=self.dev)
        coll_stat = torch.zeros_like(coll_dyn)
        for s in (0.5, 1.0):                                   # two collision sub-steps per control step
            cd, cs = self._collide(p0 + s * (self.pos - p0), o0 + s * (self.o_pos - o0))
            coll_dyn |= cd; coll_stat |= cs
        collision = coll_dyn | coll_stat
        dist = (self.goal - self.pos).norm(dim=-1)
        success = (dist < 0.4) & ~collision
        timeout = (self.t >= self.max_steps) & ~collision & ~success
        done = collision | success | timeout
        vis = self._visibility()

        remaining = (self.max_steps - self.t).float().clamp(min=0)
        lid = self._lidar()
        rel = self.o_pos - self.pos[:, None, :]
        d_dyn = rel.norm(dim=-1)
        reward = (self.prev_dist - dist) - self.time_cost
        reward = reward - 0.5 * torch.relu(0.45 - lid.min(-1).values)
        reward = reward + 10.0 * success.float() - (self.r_coll + self.time_cost * remaining) * collision.float()
        prox = 0.2 * torch.relu(1.0 - (d_dyn - self.pad)).sum(-1)
        if self.prox_mode == "speed":
            prox = prox * (self.vel.norm(dim=-1) / self.vmax).clamp(max=1.0)
        if self.prox_mode != "none":
            reward = reward - prox
        reward = reward - self.r_alt * (self.pos[:, 2] - CRUISE_Z) ** 2
        reward = reward - 0.01 * a[:, 3] ** 2 - 0.01 * ((a - self.prev_act) ** 2).sum(-1)
        self.prev_dist, self.prev_act = dist, a

        jx = torch.tensor(JUNCTIONS_X, device=self.dev)
        before = jx[None] - self.pos[:, 0:1]
        appr = (before > 0.6) & (before < 2.6) & (self.pos[:, 1:2].abs() < 0.8)
        speed = self.vel[:, :2].norm(dim=-1)
        bearing = torch.atan2(rel[..., 1], rel[..., 0])
        zero = torch.zeros_like(dist)
        info = dict(success=success, collision=collision, coll_dyn=coll_dyn, coll_stat=coll_stat, timeout=timeout,
                    vis=vis, blocked=self._los_blocked(), relevant=d_dyn < 4.0,
                    gaze_err=wrap(bearing - self.yaw[:, None]).abs(), speed=speed,
                    heading_dev=wrap(self.yaw - torch.atan2(self.vel[:, 1], self.vel[:, 0])).abs(),
                    yaw_rate=wcmd.abs(), near_corner=appr.any(-1), corner_transp=zero,
                    look_side=self.yaw.sin().abs(), lateral=self.pos[:, 1].abs(), altitude=self.pos[:, 2],
                    peek_gain=zero, peek_route=zero, shaping=zero, aligned=self.aligned.clone(), t=self.t.clone())
        if self.auto_reset:
            self.reset(done)
        return self.observe(), reward, done, info
