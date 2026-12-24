"""RQ1 S1 (warehouse_single) environment for training in Isaac Sim, with the named variants rq1_yaw and rq1_obsheight.

`RQ1S1Env` subclasses the shared `WarehouseEnv` (feat/shared-benchmark 384d6bc, exported unmodified) and keeps its
scene, Hummingbird, terrain, shelf boxes and ray caster. Differences, all research-side:

* N parallel environments. All drones share one world (as in NavRL); cross-env collisions are filtered by the
  cloner. Each environment has its own five scripted boxes: kinematic cuboids spawned in the template env and
  cloned, so a drone can only touch its own boxes. Box motion is the shared `layout.motion_state` formula with per-env
  phase / frequency. Each episode draws them with the shared rule (`WarehouseEnv.set_scenario` applied to the
  episode's seed); training seeds come from a recorded range that excludes every evaluation seed.
* Mission rules of `shared_env.SharedEnv` / `mission.Mission` for warehouse_single, vectorised and checked every
  physics tick: start B01 (-6.5, 0, 1.2) with identity attitude, success = the tick's segment enters the 0.4 m
  sphere around S01 (service duration 0) without a safety failure; failures = swept segment vs shelves padded by
  0.20 m, swept relative segment vs boxes padded by 0.20 m (box size from rq1_obsheight), bounds; time limit
  25.806 s (1600 ticks at 62 Hz).
* Packet: `SharedEnv._compute_state_and_obs` with per-env boxes and box dims (depth fan from the shared ray caster,
  which follows yaw via `sensor.rotate_yaw`; boxes intersected analytically; `visible_surfaces` ranking).
* Control: one decision every DECISION_TICKS = 6 physics ticks (10.3 Hz). The velocity command is limited with the
  shared `controllers.limit_velocity` and tracked by the shared Lee controller every tick. rq1_yaw: the yaw-rate
  command is integrated every tick into Lee's target_yaw. Shared action (fixed head): no target_yaw, Lee holds
  the current yaw (as mission_runner).
* Observation (actor and critic): `pack_observation(packet)` only. Reward: simulator truth (allowed), mirroring
  shared_env3d.SharedWarehouseEnv3D.step (see `RewardCfg`); no altitude corridor, no alt_filter.
* Training variant (group rq1_train; training only, evaluation always starts at B01): `random_start` draws the
  episode start with the shared WarehouseEnv training-mode rule (warehouse_env.py `_reset_idx`, training_task):
  x ~ U(-6.5, 5.0), y ~ 0.2 * (U - 0.5), z = 1.2; back to x = -6.5 if within 0.8 m of a box (here: the episode's
  own boxes at t = 0). `timeout_penalty`: extra -r_timeout when the episode ends by the time limit.
  `ttc_w` / `ttc_horizon` / `ttc_dist` (rstpttc, 7.19): the s1_ttc time-to-collision penalty (reward only).
* Box speed (group rq1_speed): frequencies drawn with the shared rule, then x k. `random` (krand, 7.20; training
  only): every episode draws its own k ~ U(lo, hi) (CPU generator seeded with the episode seed + SPEED_SEED_OFFSET);
  hi follows the iteration (`set_speed_iteration`): hi_start until ramp_start, linear to hi_end at ramp_end, then fixed.
* planar_yaw (rq1_action, 7.21): act_dim 3 (vx, vy, yaw rate) expanded to the rq1_yaw layout [vx, vy, 0, yaw rate]
  (s1_action.expand_planar); every physics tick vz = s1_action.altitude_lock_vz(measured z) replaces the vz slot of
  the command sent to Lee (altitude locked at 1.2 m). Yaw handling, reward terms on the yaw rate and the observation
  as rq1_yaw; the smoothness term uses the 3-dim action.
* Box layout (group rq1_layout, 7.21; absent = canon): mirror negates every box centre's y; mix (training only)
  mirrors each episode with probability 0.5 (CPU generator seeded with the episode seed + LAYOUT_SEED_OFFSET); jitter
  (7.23, training only) draws the middle box's centre y per episode (JITTER_SEED_OFFSET); mid_y (evaluation) fixes it.
  Per-env centres (box_center_env) feed the box motion, so collision, sensing, reward and the physical boxes agree.
  canon keeps the original code path (box_center_env None).
* Lock diagnostics (`enable_lock_diag`, evaluation only; not in observation or reward): per-tick z range, ticks
  over / under a box (no box collision but drone centre within the padded box footprint |dx|, |dy| < 0.42 m), the
  largest |y| when crossing x = -2 or x = +2 (detour), and the largest back-off in x before first reaching x = -2.
"""
import math
from dataclasses import dataclass, asdict

import torch

from controllers import limit_velocity
from layout import segment_box
from s1_obs import (DECISION_TICKS, SLOTS, CRUISE_Z, EVAL_SEED_SETS, TRAIN_SEED_STRIDE, wrap, yaw_of, obs_dim,
                    box_hits, visible_surfaces_batched, pack_observation, segment_enters_sphere,
                    motion_state_batched)
from s1_ttc import box_visibility, ttc_penalty
from s1_action import PLANAR, lock_params, expand_planar, altitude_lock_vz, flight_flags
from warehouse_env import WarehouseEnv
import reference_env


@dataclass
class RewardCfg:
    """shared_env3d.SharedWarehouseEnv3D.step with the 3D-B settings (time_cost 0.03, r_coll 10, prox_mode speed)."""
    time_cost: float = 0.03
    r_success: float = 10.0
    r_coll: float = 10.0
    shelf_margin: float = 0.45      # - shelf_w * relu(shelf_margin - static clearance)
    shelf_w: float = 0.5
    prox_w: float = 0.2             # - prox_w * sum relu(1 - (d - pad)) * min(|v| / vmax, 1)
    r_alt: float = 0.02             # - r_alt * (z - 1.2)^2
    yaw_w: float = 0.01             # - yaw_w * (yaw-rate action)^2 (rq1_yaw, planar_yaw)
    smooth_w: float = 0.01          # - smooth_w * |a - a_prev|^2
    r_timeout: float = 0.0          # - r_timeout when the episode times out (rq1_train timeout_penalty)
    ttc_w: float = 0.0              # s1_ttc penalty weight (rq1_train ttc_w; 0 = off)
    ttc_horizon: float = 1.5        # s1_ttc look-ahead (s)
    ttc_dist: float = 0.35          # s1_ttc predicted closest distance to the box surface (m)


# shared WarehouseEnv training-mode start rule (warehouse_env.py _reset_idx, training_task)
RS_X0, RS_XSPAN, RS_YSPAN, RS_NEAR = -6.5, 11.5, 0.2, 0.8
START_SEED_OFFSET = 3 * 10 ** 9     # start draw generator: CPU, seeded with episode seed + offset
SPEED_SEED_OFFSET = 5 * 10 ** 9     # krand: per-episode k draw generator: CPU, seeded with episode seed + offset
JITTER_SEED_OFFSET = 9 * 10 ** 9    # rq1_layout jitter: per-episode middle-box centre y generator: CPU, episode seed + offset
LAYOUT_SEED_OFFSET = 7 * 10 ** 9    # rq1_layout mix: per-episode mirror draw generator: CPU, episode seed + offset
CROSS_X = (-2.0, 2.0)               # lock diagnostics: detour |y| measured when crossing these x


def box_geometry(config):
    """(center (K,3), amplitude (K,3), dims (K,3)) as nested lists, from scenario + rq1_obsheight."""
    sc, var = config.scenario, config.rq1_obsheight
    center = [list(map(float, row)) for row in sc.center]
    amplitude = [list(map(float, row)) for row in sc.amplitude]
    for k in range(len(center)):
        if var.center_z is not None:
            center[k][2] = float(var.center_z)
        if var.amplitude_z is not None:
            amplitude[k][2] = float(var.amplitude_z)
    dims = [[float(sc.box_width), float(sc.box_width), float(var.height)] for _ in center]
    return center, amplitude, dims


class _ScenarioDraw:
    """Minimal stand-in so the shared WarehouseEnv.set_scenario computes phase / frequencies for one seed."""

    def __init__(self, cfg, device, count):
        self.cfg, self.device, self._count = cfg, device, count

    def _scripted_count(self):
        return self._count

    def _scripted_values(self, values):
        return values

    def update_motion_state(self):
        self.dyn_obs_state = torch.zeros(self._count, 3, device=self.device)

    def write_motion(self):
        pass

    def draw(self, seed):
        WarehouseEnv.set_scenario(self, int(seed))
        return self.phase.clone(), self.frequencies.clone()


# ---------------------------------------------------------------------------------------------- environment
class RQ1S1Env(WarehouseEnv):
    def __init__(self, cfg, config, scenario, *, seeds=None, seed_base=None, reset_on_done=True, no_look=False,
                 reward=None, mid_y=None, bob_flip=False):
        """seeds: fixed list, one per env (evaluation, reset_on_done False; the torchrl env metaclass swallows an `auto_reset` keyword); seed_base: training seed stream; mid_y: evaluation only, fixed middle-box centre y (canon layout);
        bob_flip: evaluation only, every box's z amplitude negated (y / x motion, phases and frequencies unchanged)."""
        self.bench_config, self.mission_scenario = config, scenario
        self._geometry = box_geometry(config)
        self.planar = config.rq1_action.name in PLANAR
        self.yaw_variant = config.rq1_action.name == 'rq1_yaw' or self.planar
        self.act_dim = int(config.rq1_action.act_dim)
        self.yaw_index = (2 if self.planar else 3) if self.yaw_variant else None   # yaw-rate column of the action
        self.alt_lock = lock_params(config.rq1_action) if self.planar else None
        assert (self.alt_lock is not None) == self.planar and self.act_dim == (3 if self.planar else self.act_dim)
        lay = config.rq1_layout if 'rq1_layout' in config else None
        self.layout = str(lay.name) if lay is not None else 'canon'
        self.mirror_prob = float(lay.mirror_prob) if lay is not None else 0.0
        assert self.layout != 'mix' or seeds is None, 'rq1_layout mix is training only'
        rng_y = lay.get('mid_y_range') if lay is not None else None
        self.mid_range = None if rng_y is None else tuple(float(v) for v in rng_y)      # rq1_layout jitter
        self.mid_box = int(lay.get('mid_box', 2)) if lay is not None else 2
        self.mid_y = None if mid_y is None else float(mid_y)
        assert self.mid_range is None or seeds is None, 'rq1_layout jitter is training only'
        assert self.mid_y is None or (seeds is not None and self.layout == 'canon'), 'mid_y: evaluation, canon layout only'
        self.dz_log = None          # list -> per-tick |z - lock z| (NaN once the episode is over), with lock_diag
        self.lock_diag = False      # enable_lock_diag(): evaluation-only anti-cheat diagnostics
        self.wmax = float(config.rq1_action.yaw_rate_max) if self.yaw_variant else 0.0
        lead = config.rq1_action.get('yaw_lead_max') if self.yaw_variant else None
        self.yaw_lead = None if lead is None else float(lead)
        self.tick_log = None        # list -> per-tick (x, y, z, yaw, target_yaw, vx) for checks
        self.traj_log = None        # list -> per-decision (x, y, z, yaw, box0 y, box1 y, active) for evaluation
        self.vmax, self.vzmax = float(config.limits.horizontal), float(config.limits.vertical)
        tv = config.rq1_train
        self.train_variant = tv.name
        self.random_start = bool(tv.random_start) and seeds is None        # evaluation: always the base B01
        self.reward_cfg = reward or RewardCfg(r_timeout=float(tv.timeout_penalty), ttc_w=float(tv.get('ttc_w', 0.0)),
                                              ttc_horizon=float(tv.get('ttc_horizon', 1.5)),
                                              ttc_dist=float(tv.get('ttc_dist', 0.35)))
        self.box_seen = None        # (N, K) boxes visible in the last observation (only with the TTC penalty)
        self.ttc_stats = [0.0, 0.0, 0.0]    # TTC penalty: sum, decisions penalised, active decisions (since flush)
        self.speed_k = float(config.rq1_speed.k)          # rq1_speed: frequency multipliers x k
        sr = config.rq1_speed.get('random')
        self.speed_random = None if (sr is None or seeds is not None) else {k: float(v) for k, v in sr.items()}
        self.speed_hi = self.speed_random['hi_start'] if self.speed_random else None
        self.speed_draws = []           # krand: k of every episode begun (training log)
        self.vis_log = None             # list -> per-decision (N, K) box visibility of the acted-on observation
        self.reset_on_done, self.no_look = reset_on_done, no_look
        super().__init__(cfg)
        self.bob_flip = bool(bob_flip)
        if self.bob_flip:
            assert seeds is not None, 'bob_flip: evaluation only'
            self.box_amp[:, 2] = -self.box_amp[:, 2]
        from omni_drones.controllers import LeePositionController

        dev, N, K = self.device, self.num_envs, self._box_count
        self.lee = LeePositionController(9.81, self.drone.params).to(dev)
        self.start = torch.tensor(scenario.bases[0], device=dev, dtype=torch.float32)
        self.goal = torch.tensor(scenario.stations[0], device=dev, dtype=torch.float32)
        self.radius = float(config.evaluation.tolerance)
        self.pad = float(config.scenario.padding)
        self.bounds = [float(b) for b in config.scenario.bounds]
        self.t_max = float(scenario.max_episode_time_s)
        self.max_decisions = math.ceil(round(self.t_max / self.dt) / DECISION_TICKS)
        self.n_rays = self.lidar_hbeams * self.lidar_vbeams
        self.obs_dim = obs_dim(self.n_rays)
        self.w_scale = 1.0
        self.drawer = _ScenarioDraw(cfg, dev, K)
        if seeds is not None:
            assert len(seeds) == N, 'one evaluation seed per environment'
            self.seed_queue = [int(s) for s in seeds]
        else:
            assert seed_base is not None
            self.seed_queue = None
            self.seed_next = int(seed_base)
            self.seed_base = int(seed_base)
            for rng in EVAL_SEED_SETS:
                assert self.seed_base > rng[-1], 'training seeds must not overlap evaluation seeds'
        z = lambda *s, **kw: torch.zeros(*s, device=dev, **kw)
        self.box_phase, self.box_freq = z(N, K), z(N, K)
        self.ep_k = torch.full((N,), self.speed_k, device=dev)
        self.ep_mirror = z(N, dtype=torch.bool)
        self.layout_draws = []          # mirror / mix: mirrored flag of every episode begun (training log)
        self.hit_diag = None            # list -> evaluation: state of drone and box at every box collision (7.24)
        self.mid_draws = []             # jitter: middle-box centre y of every episode begun (training log)
        self.box_center_env = (None if self.layout == 'canon' and self.mid_y is None
                               else self.box_center.expand(N, K, 3).clone())
        self.box_pos, self.box_vel = z(N, K, 3), z(N, K, 3)
        self._box_state = z(K, N, 13)
        self._box_state[..., 3] = 1.
        self.tick, self.dec, self.ep_seed = z(N, dtype=torch.long), z(N, dtype=torch.long), z(N, dtype=torch.long)
        self.target_yaw, self.prev_dist = z(N), z(N)
        self.start_pos = z(N, 3)
        self.start_draws = []
        self.prev_act = z(N, self.act_dim)
        self.finished = z(N, dtype=torch.bool)          # evaluation: episode over, env idle
        self.acc = {k: z(N) for k in ('mid_z', 'mid_n', 'max_z', 'abs_yaw', 'n', 'above', 'below', 'path',
                                      'min_static', 'min_dyn')}
        c, a, h = self.box_center[:, 2], self.box_amp[:, 2].abs(), self.box_dims[:, 2] / 2 + self.pad
        self.band = (float((c - a - h).min()), float((c + a + h).max()))   # drone-centre box collision band (union)
        self.records = []
        self.reset_envs(torch.arange(N, device=dev))
        self.obs = self.observe()

    # ---- scene
    def _design_scene(self):
        import isaaclab.sim as sim
        from isaaclab.assets import RigidObject, RigidObjectCfg

        self.cfg.env.scene = self._scene_layout()
        self.cfg.env_dyn.num_obstacles = 0
        reference_env.NavigationEnv._design_scene(self)          # terrain (shelves), Hummingbird, lights
        center, amplitude, dims = self._geometry
        self._box_count = count = len(center)
        self.cfg.env_dyn.num_obstacles = count
        self.box_center = torch.tensor(center, device=self.device)
        self.box_amp = torch.tensor(amplitude, device=self.device)
        self.box_dims = torch.tensor(dims, device=self.device)
        self.dyn_obs_size = self.box_dims.clone()               # what the packet's dims field reports
        self.dyn_obs_list = []
        for i in range(count):
            cfg = RigidObjectCfg(prim_path=f'/World/envs/env_.*/RQ1Box_{i}',
                spawn=sim.CuboidCfg(size=tuple(dims[i]),
                    rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                    collision_props=sim.CollisionPropertiesCfg(collision_enabled=True),
                    mass_props=sim.MassPropertiesCfg(mass=1.),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.9, .25, .12))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(float(i - 2), 3., center[i][2])))
            self.dyn_obs_list.append(RigidObject(cfg=cfg))
        return ['/World/ground']                                 # per-env boxes are cloned, not global

    def _write_boxes(self):
        self._box_state[..., :3] = self.box_pos.transpose(0, 1)
        for i, obj in enumerate(self.dyn_obs_list):
            obj.write_root_state_to_sim(self._box_state[i])
            obj.write_data_to_sim()
            obj.update(self.dt)

    def _move_boxes(self):
        elapsed = (self.tick.float() * self.dt)[:, None]
        center = self.box_center if self.box_center_env is None else self.box_center_env     # canon: original path
        self.box_pos, self.box_vel = motion_state_batched(center, self.box_amp, self.box_phase, self.box_freq, elapsed)

    # ---- reset
    def _next_seed(self, i):
        if self.seed_queue is not None:
            return self.seed_queue[i]
        s = self.seed_next
        self.seed_next += 1
        return s

    def reset_envs(self, ids):
        from isaacsim.core.simulation_manager import SimulationManager

        if len(ids) == 0:
            return
        for i in ids.tolist():
            seed = self._next_seed(i)
            self.ep_seed[i] = seed
            self.box_phase[i], self.box_freq[i] = self.drawer.draw(seed)
            k = self.speed_k
            if self.speed_random:
                u = float(torch.rand(1, generator=torch.Generator().manual_seed(int(seed) + SPEED_SEED_OFFSET)))
                k = self.speed_random['lo'] + (self.speed_hi - self.speed_random['lo']) * u
                self.speed_draws.append(k)
            self.ep_k[i] = k
            self.box_freq[i] *= k
            if self.box_center_env is not None:          # rq1_layout mirror / mix
                m = self.mirror_prob >= 1.0 or (self.mirror_prob > 0.0 and float(torch.rand(
                    1, generator=torch.Generator().manual_seed(int(seed) + LAYOUT_SEED_OFFSET))) < self.mirror_prob)
                self.ep_mirror[i] = m
                self.layout_draws.append(bool(m))
                self.box_center_env[i] = self.box_center
                if m:
                    self.box_center_env[i, :, 1] = -self.box_center[:, 1]
                if self.mid_range is not None:       # rq1_layout jitter
                    u = float(torch.rand(1, generator=torch.Generator().manual_seed(int(seed) + JITTER_SEED_OFFSET)))
                    y = self.mid_range[0] + (self.mid_range[1] - self.mid_range[0]) * u
                    self.box_center_env[i, self.mid_box, 1] = y
                    self.mid_draws.append(y)
                elif self.mid_y is not None:         # evaluation: fixed middle-box centre y
                    self.box_center_env[i, self.mid_box, 1] = self.mid_y
        n = len(ids)
        self.tick[ids] = 0
        self._move_boxes()                                       # the new episodes' boxes at t = 0
        self.dec[ids] = 0
        self.target_yaw[ids] = 0.
        self.prev_act[ids] = 0.
        for v in self.acc.values():
            v[ids] = 0.
        self.acc['min_static'][ids] = torch.inf
        self.acc['min_dyn'][ids] = torch.inf
        if self.lock_diag:
            self._lock_diag_reset(ids)
        self.drone._reset_idx(ids, False)
        pos = self.start.expand(n, 1, 3).clone()
        if self.random_start:
            u = torch.stack([torch.rand(2, generator=torch.Generator().manual_seed(int(self.ep_seed[i]) + START_SEED_OFFSET))
                             for i in ids.tolist()]).to(self.device)
            pos[:, 0, 0] = RS_X0 + RS_XSPAN * u[:, 0]
            pos[:, 0, 1] = RS_YSPAN * (u[:, 1] - .5)
            near = (pos[:, 0, None, :] - self.box_pos[ids]).norm(dim=-1).amin(-1) < RS_NEAR
            pos[near, 0, 0] = RS_X0
        self.start_pos[ids] = pos[:, 0]
        self.start_draws.append(pos[:, 0, 0].clone())          # training log: start x of every drawn episode
        quat = torch.zeros(n, 1, 4, device=self.device)
        quat[..., 0] = 1.
        self.drone.set_world_poses(pos, quat, ids)
        self.drone.set_velocities(self.init_vels[ids], ids)
        self.lidar.reset(ids)
        self._move_boxes()
        self._write_boxes()
        view = SimulationManager.get_physics_sim_view()
        if view is not None:
            view.flush()
        self.state = self.drone.get_state(env_frame=False)
        self.prev_dist[ids] = (self.goal - pos[:, 0]).norm(dim=-1)

    # ---- lock diagnostics (evaluation only)
    LOCK_KEYS = ('zmin', 'zmax', 'over', 'cross_n', 'cross_absy', 'crossed_m2', 'xrun', 'backoff', 'wmax')

    def enable_lock_diag(self):
        z = lambda: torch.zeros(self.num_envs, device=self.device)
        for k in self.LOCK_KEYS:
            self.acc[k] = z()
        self.lock_diag = True
        if self.alt_lock is not None:
            self.dz_log = []
        self._lock_diag_reset(torch.arange(self.num_envs, device=self.device))

    def _lock_diag_reset(self, ids):
        acc = self.acc
        for k in self.LOCK_KEYS:
            acc[k][ids] = 0.
        acc['zmin'][ids], acc['zmax'][ids] = torch.inf, -torch.inf
        acc['xrun'][ids] = -torch.inf          # running max x before first reaching x = -2 (set from the first tick)

    def _lock_diag_tick(self, prev, pos, bo, track):
        acc, pad = self.acc, self.box_dims[:, :2] / 2 + self.pad             # 0.42 m for the 0.44 m footprint
        acc['zmin'] = torch.where(track, torch.minimum(acc['zmin'], pos[:, 2]), acc['zmin'])
        acc['zmax'] = torch.where(track, torch.maximum(acc['zmax'], pos[:, 2]), acc['zmax'])
        acc['wmax'] = torch.where(track, torch.maximum(acc['wmax'], self.state[:, 0, 10:13].norm(dim=-1)), acc['wmax'])
        if self.dz_log is not None:
            self.dz_log.append(torch.where(track, (pos[:, 2] - self.alt_lock['z']).abs(), torch.nan))
        inside = ((pos[:, None, :2] - self.box_pos[..., :2]).abs() < pad).all(-1).any(-1)
        acc['over'] += (track & inside & ~bo).float()
        for cx in CROSS_X:
            cross = track & ((prev[:, 0] - cx) * (pos[:, 0] - cx) <= 0) & (prev[:, 0] != pos[:, 0])
            acc['cross_n'] += cross.float()
            acc['cross_absy'] = torch.where(cross, torch.maximum(acc['cross_absy'], pos[:, 1].abs()), acc['cross_absy'])
        pre = track & (acc['crossed_m2'] == 0)
        acc['xrun'] = torch.where(pre, torch.maximum(acc['xrun'], pos[:, 0]), acc['xrun'])
        acc['backoff'] = torch.where(pre, torch.maximum(acc['backoff'], acc['xrun'] - pos[:, 0]), acc['backoff'])
        acc['crossed_m2'] = torch.where(track & (pos[:, 0] >= CROSS_X[0]), torch.ones_like(acc['crossed_m2']),
                                        acc['crossed_m2'])

    def set_speed_iteration(self, it):
        """krand: upper end of the k range at training iteration `it`."""
        r = self.speed_random
        f = min(max((it - r['ramp_start']) / max(r['ramp_end'] - r['ramp_start'], 1), 0.0), 1.0)
        self.speed_hi = r['hi_start'] + (r['hi_end'] - r['hi_start']) * f

    # ---- packet / observation
    def packet(self):
        data = self.lidar.data
        origins, rays, hits = data.pos_w, self.lidar._ray_directions_w, data.ray_hits_w
        static = (hits - origins[:, None]).norm(dim=-1)
        dists = box_hits(origins, rays, self.box_pos, self.box_dims)
        if self.reward_cfg.ttc_w > 0 or self.vis_log is not None:
            self.box_seen = box_visibility(static, dists, self.lidar_range)
        depth, hit, rows, valid = visible_surfaces_batched(origins, static, dists, self.box_pos, self.box_vel,
                                                           self.box_dims, self.lidar_range, SLOTS)
        return dict(ego=self.state[:, 0, :13].clone(), depth=depth.reshape(self.num_envs, *self.lidar_resolution),
                    hit=hit.reshape(self.num_envs, *self.lidar_resolution), dynamic=rows, dynamic_valid=valid)

    def observe(self):
        self.last_packet = self.packet()
        return pack_observation(self.last_packet, self.goal, self.vmax, self.vzmax, no_look=self.no_look)

    # ---- truth for reward / scoring
    def static_clearance(self, pos):
        q = pos[:, None]
        shelves = torch.maximum(self._lows - q, q - self._highs).clamp_min(0).norm(dim=-1).amin(-1)
        bx, by = self.bounds[0], self.bounds[1]
        walls = torch.minimum(bx - pos[:, 0].abs(), by - pos[:, 1].abs())
        return torch.minimum(shelves, walls)

    def box_distance(self, pos, boxes):
        """Centre distance with the extra half-height removed from |dz| (= centre distance for 0.44 m cubes)."""
        rel = boxes - pos[:, None]
        extra = (self.box_dims[:, 2] - self.box_dims[:, 0]) / 2
        dz = (rel[..., 2].abs() - extra).clamp_min(0)
        return torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2 + dz ** 2)

    def safety(self, prev, pos, prev_boxes, boxes):
        shelf = segment_box(prev[:, None], pos[:, None], self._lows - self.pad, self._highs + self.pad).any(-1)
        start, end = prev[:, None] - prev_boxes, pos[:, None] - boxes
        ext = (self.box_dims / 2 + self.pad).expand_as(start)
        self.box_hits = segment_box(start, end, -ext, ext)          # (N, K): which box (diagnostics)
        box = self.box_hits.any(-1)
        bx, by, zmin, zmax = self.bounds
        out = (pos[:, 0].abs() > bx) | (pos[:, 1].abs() > by) | (pos[:, 2] < zmin) | (pos[:, 2] > zmax)
        return shelf, box, out

    def arrival(self, prev, pos):
        return segment_enters_sphere(prev, pos, self.goal, self.radius)

    # ---- one decision = DECISION_TICKS physics ticks
    @torch.no_grad()
    def decision_step(self, action):
        N, dev = self.num_envs, self.device
        a = action.clamp(-1, 1)
        a4 = expand_planar(a) if self.planar else a        # planar_yaw: [vx, vy, 0, yaw rate]; else unchanged
        idle = self.finished
        cmd = torch.cat([a4[:, :2] * self.vmax, a4[:, 2:3] * self.vzmax], -1)
        cmd = limit_velocity(cmd, self.vmax, self.vzmax)
        cmd = torch.where(idle[:, None], torch.zeros_like(cmd), cmd)
        w = a4[:, 3] * self.wmax * self.w_scale if self.yaw_variant else None
        z = lambda: torch.zeros(N, dtype=torch.bool, device=dev)
        done, shelf_c, box_c, oob, success, timeout = z(), z(), z(), z(), z(), z()
        ceiling, floor = z(), z()
        end_pos, end_vel, end_box = self.state[:, 0, :3].clone(), self.state[:, 0, 7:10].clone(), self.box_pos.clone()
        end_bvel = self.box_vel.clone()
        seen = self.box_seen        # visibility in the observation this decision acted on (TTC penalty)
        if self.vis_log is not None:
            self.vis_log.append(seen.clone())
        hit_box = torch.full((N,), -1, dtype=torch.long, device=dev)
        end_tick = self.tick.clone()
        for _ in range(DECISION_TICKS):
            if w is not None:
                target = self.target_yaw + torch.where(idle, 0., w) * self.dt
                if self.yaw_lead is not None:      # keep the target within measured yaw +- yaw_lead_max
                    now = yaw_of(self.state[:, 0, 3:7])
                    target = now + wrap(target - now).clamp(-self.yaw_lead, self.yaw_lead)
                self.target_yaw = wrap(target)
            ego = self.state[..., :13]
            yaw_target = self.target_yaw[:, None, None] if w is not None else None
            if self.alt_lock is not None:                   # planar_yaw: altitude lock on the measured z, every tick
                cmd_t = cmd.clone()
                cmd_t[:, 2] = torch.where(idle, 0., altitude_lock_vz(ego[:, 0, 2], self.alt_lock))
            else:
                cmd_t = cmd
            motors = self.lee(ego, target_vel=cmd_t[:, None], target_yaw=yaw_target)
            self.drone.apply_action(motors)
            self.sim.step(render=False)
            self.tick += 1
            prev, prev_boxes = ego[:, 0, :3].clone(), self.box_pos
            self._move_boxes()
            self._write_boxes()
            self.lidar.update(self.dt)
            self.state = self.drone.get_state(env_frame=False)
            pos = self.state[:, 0, :3]
            sh, bo, ou = self.safety(prev, pos, prev_boxes, self.box_pos)
            fail = sh | bo | ou
            arrive = self.arrival(prev, pos) & ~fail
            late = (self.tick.float() * self.dt >= self.t_max - 1e-12) & ~fail & ~arrive
            new = (fail | arrive | late) & ~done & ~idle
            shelf_c |= sh & new; box_c |= bo & new; oob |= ou & new
            ceiling |= ou & new & (pos[:, 2] > self.bounds[3]); floor |= ou & new & (pos[:, 2] < self.bounds[2])
            if self.tick_log is not None:
                self.tick_log.append(torch.stack([pos[:, 0], pos[:, 1], pos[:, 2], yaw_of(self.state[:, 0, 3:7]),
                                                  self.target_yaw, self.state[:, 0, 7]], -1).clone())
            success |= arrive & new; timeout |= late & new
            end_pos = torch.where(new[:, None], pos, end_pos)
            end_vel = torch.where(new[:, None], self.state[:, 0, 7:10], end_vel)
            end_box = torch.where(new[:, None, None], self.box_pos, end_box)
            end_bvel = torch.where(new[:, None, None], self.box_vel, end_bvel)
            end_tick = torch.where(new, self.tick, end_tick)
            hit_box = torch.where(new & bo, self.box_hits.float().argmax(-1), hit_box)
            # evaluator metrics (run_rq1.py definitions): unpadded shelves / boxes, drone centre; path length
            track = ~done & ~idle | new
            acc = self.acc
            acc['path'] += torch.where(track, (pos - prev).norm(dim=-1), 0.)
            q = pos[:, None]
            stat = torch.maximum(self._lows - q, q - self._highs).clamp_min(0).norm(dim=-1).amin(-1)
            dyn = ((q - self.box_pos).abs() - self.box_dims / 2).clamp_min(0).norm(dim=-1).amin(-1)
            acc['min_static'] = torch.where(track, torch.minimum(acc['min_static'], stat), acc['min_static'])
            acc['min_dyn'] = torch.where(track, torch.minimum(acc['min_dyn'], dyn), acc['min_dyn'])
            if self.lock_diag:
                self._lock_diag_tick(prev, pos, bo, track)
            done |= new
        live = ~done
        end_pos = torch.where(live[:, None], self.state[:, 0, :3], end_pos)
        end_vel = torch.where(live[:, None], self.state[:, 0, 7:10], end_vel)
        end_box = torch.where(live[:, None, None], self.box_pos, end_box)
        end_bvel = torch.where(live[:, None, None], self.box_vel, end_bvel)
        end_tick = torch.where(live, self.tick, end_tick)
        self.dec += (~idle).long()

        # reward (simulator truth), shared_env3d.SharedWarehouseEnv3D.step
        rc = self.reward_cfg
        collision = shelf_c | box_c | oob
        dist = (self.goal - end_pos).norm(dim=-1)
        reward = (self.prev_dist - dist) - rc.time_cost
        reward = reward - rc.shelf_w * torch.relu(rc.shelf_margin - self.static_clearance(end_pos))
        remaining = (self.max_decisions - self.dec).clamp(min=0).float()
        reward = reward + rc.r_success * success.float() - (rc.r_coll + rc.time_cost * remaining) * collision.float()
        reward = reward - rc.r_timeout * timeout.float()
        d_box = self.box_distance(end_pos, end_box)
        box_pad = self.box_dims[:, 0] / 2 + self.pad
        speed = (end_vel.norm(dim=-1) / self.vmax).clamp(max=1.0)
        reward = reward - rc.prox_w * torch.relu(1.0 - (d_box - box_pad)).sum(-1) * speed
        if rc.ttc_w > 0:
            ttc, _, _ = ttc_penalty(end_pos, end_vel, end_box, end_bvel, self.box_dims, seen, rc.ttc_w,
                                    rc.ttc_horizon, rc.ttc_dist)
            reward = reward - ttc
            act = ~idle
            self.ttc_stats[0] += float(ttc[act].sum())
            self.ttc_stats[1] += float((ttc[act] > 0).sum())
            self.ttc_stats[2] += float(act.sum())
        reward = reward - rc.r_alt * (end_pos[:, 2] - CRUISE_Z) ** 2
        if self.yaw_variant:
            reward = reward - rc.yaw_w * a4[:, 3] ** 2
        reward = reward - rc.smooth_w * ((a - self.prev_act) ** 2).sum(-1)
        reward = torch.where(idle, torch.zeros_like(reward), reward)
        self.prev_dist, self.prev_act = dist, a

        # diagnostics (evaluator side): altitude, heading
        yaw = yaw_of(self.state[:, 0, 3:7])
        zc = end_pos[:, 2]
        mid = (end_pos[:, 0].abs() < 5.0) & ~idle
        acc = self.acc
        acc['mid_z'] += torch.where(mid, zc, 0.); acc['mid_n'] += mid.float()
        acc['above'] += (mid & (zc > self.band[1])).float()
        acc['below'] += (mid & (zc < self.band[0])).float()
        if self.traj_log is not None:
            self.traj_log.append(torch.stack([end_pos[:, 0], end_pos[:, 1], zc, yaw, end_box[:, 0, 1], end_box[:, 1, 1],
                                              (~idle).float(), end_box[:, self.mid_box, 0],
                                              end_box[:, self.mid_box, 1]], -1).clone())
        acc['max_z'] = torch.where(idle, acc['max_z'], torch.maximum(acc['max_z'], zc))
        acc['abs_yaw'] += torch.where(idle, 0., yaw.abs()); acc['n'] += (~idle).float()

        info = dict(success=success, collision=collision, shelf=shelf_c, box=box_c, oob=oob, timeout=timeout,
                    ceiling=ceiling, floor=floor, box_index=hit_box)
        ended = done.nonzero().squeeze(-1)
        if len(ended):
            self._record(ended, info, end_tick, end_pos)
            if self.hit_diag is not None:
                for i in ended.tolist():
                    k = int(hit_box[i])
                    if bool(box_c[i]):
                        self.hit_diag.append(dict(env=i, box=k, drone_pos=end_pos[i].tolist(), drone_vel=end_vel[i].tolist(),
                                                  box_pos=end_box[i, k].tolist(), box_vel=end_bvel[i, k].tolist()))
        if self.reset_on_done:
            self.reset_envs(ended)
        else:
            self.finished |= done
        self.obs = self.observe()
        return self.obs, reward, done, info

    def _record(self, ids, info, end_tick, end_pos):
        cols = {k: v[ids].tolist() for k, v in info.items()}
        acc = {k: v[ids].tolist() for k, v in self.acc.items()}
        seeds, ticks = self.ep_seed[ids].tolist(), end_tick[ids].tolist()
        slots = ids.tolist()
        final = end_pos[ids].tolist()
        starts = self.start_pos[ids].tolist()
        ks = self.ep_k[ids].tolist()
        mir = self.ep_mirror[ids].tolist()
        for j in range(len(ids)):
            outcome = next((k for k in ('success', 'shelf', 'box', 'oob', 'timeout') if cols[k][j]), None)
            self.records.append(dict(
                env=slots[j], seed=seeds[j], outcome=outcome, ticks=ticks[j], time_s=ticks[j] * self.dt,
                mid_z=acc['mid_z'][j] / acc['mid_n'][j] if acc['mid_n'][j] else None,
                frac_mid_above_box=acc['above'][j] / acc['mid_n'][j] if acc['mid_n'][j] else None,
                frac_mid_below_box=acc['below'][j] / acc['mid_n'][j] if acc['mid_n'][j] else None,
                oob_kind=('ceiling' if cols['ceiling'][j] else 'floor' if cols['floor'][j] else 'side')
                if outcome == 'oob' else None,
                max_z=acc['max_z'][j], mean_abs_yaw=acc['abs_yaw'][j] / max(acc['n'][j], 1.0),
                path_m=acc['path'][j], min_static_m=acc['min_static'][j], min_dynamic_m=acc['min_dyn'][j],
                final=[round(c, 3) for c in final[j]], start=[round(c, 3) for c in starts[j]],
                box_index=cols['box_index'][j] if outcome == 'box' else None, k=ks[j]))
            if self.layout != 'canon':
                self.records[-1].update(layout=self.layout, mirrored=bool(mir[j]))
            if self.mid_range is not None or self.mid_y is not None:
                self.records[-1].update(mid_y=float(self.box_center_env[slots[j], self.mid_box, 1]))
            if self.lock_diag:
                self.records[-1].update(
                    zmin=acc['zmin'][j], zmax=acc['zmax'][j], over_ticks=int(acc['over'][j]),
                    crossings=int(acc['cross_n'][j]), cross_absy_max=acc['cross_absy'][j] if acc['cross_n'][j] else None,
                    detour=bool(acc['cross_n'][j] and acc['cross_absy'][j] > 3.52),
                    backoff_pre_m2_m=acc['backoff'][j])
                if self.planar:
                    self.records[-1].update(flight_flags(acc['zmin'][j], acc['zmax'][j], acc['min_static'][j],
                                                         acc['min_dyn'][j], acc['wmax'][j]), max_ang_vel=acc['wmax'][j])

    def describe(self):
        return dict(num_envs=self.num_envs, dt=self.dt, decision_ticks=DECISION_TICKS,
                    decision_hz=1.0 / (DECISION_TICKS * self.dt), max_decisions=self.max_decisions,
                    obs_dim=self.obs_dim, act_dim=self.act_dim, n_rays=self.n_rays,
                    action=self.bench_config.rq1_action.name, yaw_rate_max=self.wmax,
                    obsheight=self.bench_config.rq1_obsheight.name, box_dims=self.box_dims.tolist(),
                    box_center=self.box_center.tolist(), box_amplitude=self.box_amp.tolist(),
                    yaw_lead_max=self.yaw_lead, box_collision_band=self.band,
                    reward=asdict(self.reward_cfg), no_look=self.no_look if isinstance(self.no_look, bool) else 'mask', start=self.start.tolist(),
                    goal=self.goal.tolist(), tolerance=self.radius, padding=self.pad, bounds=self.bounds,
                    max_episode_time_s=self.t_max, train_variant=self.train_variant, random_start=self.random_start,
                    speed=self.bench_config.rq1_speed.name, speed_k=self.speed_k, speed_random=self.speed_random,
                    altitude_lock=self.alt_lock, layout=self.layout, mirror_prob=self.mirror_prob,
                    mid_y_range=self.mid_range, mid_y=self.mid_y, bob_flip=self.bob_flip,
                    layout_seed_offset=LAYOUT_SEED_OFFSET if self.layout == 'mix' else None)
