"""RQ1 3D recurrent policy as a shared-benchmark local navigation method.

Use with the shared mission runner as ``--method rq1_adapter:create`` (this directory on
PYTHONPATH). One instance per UAV and episode; ``reset`` clears the GRU state.

Checkpoint contract (research/rq1_active_obs/train.py, shared_env3d.py):
  train.Policy (MLP obs_dim->256->256, GRUCell 256, mu head), keys state/cond/cfg/obs_dim/act_dim=4.
  Decisions at 10 Hz (0.1 s); the mean action is used (no sampling) and clamped to [-1, 1]
  as SharedWarehouseEnv3D.step does. The observation layout follows the checkpoint's cfg["sensor"].

cfg["sensor"] == "shared" (batch 3D-B v2, s3p_* / s3p90_*): the policy was trained on the shared
packet itself, so the observation is a direct copy (obs_dim = 10 + 4 * n_az + 40):
  ego (10) as below
  depth (n_az * 4): (4 - depth) / 4, the packet's (n_az, 4) depth flattened in its own order
      (horizontal-major, elevation fastest); nothing is added or filled
  slots (5 x 8): [valid, dynamic[0:3] / 4, dynamic[3:6] / 1.5, dynamic[9] / 4] in the packet's
      row order (ranked by closest hit distance); invalid rows are all zero
cfg["z_bounds"] other than the 0.35-2.2 envelope (s3p*: (0.9, 1.5)): every vertical velocity command
  sent to the runner first goes through shared_env3d.alt_filter(z, vz, lo, hi, 0.45) with the current z
  (method-side altitude hold, the same function as in training; nothing in the shared code changes).

cfg["sensor"] missing or "lidar" (batches 3D-A / 3D-B v1, obs_dim 194): legacy conversion,
built only from the shared policy packet (ego, depth, hit, dynamic, dynamic_valid) and the
configured final goal:
  ego (10): v_xy / 1.3038, v_z / 0.45, cos yaw, sin yaw, unit 3D goal vector, |goal| / 13, z - 1.2
  LiDAR (144): 36 world-frame azimuths 0..350 deg (outer) x elevations -10, 0, 10, 20 (inner),
      (4 - d) / 4. The shared packet only has the front fan (160 deg reference, or 90 deg for
      rq1_fov90) and its depth also returns moving cubes. Bins inside the fan take the shared
      depth as is; bins outside it are filled as "no hit" (d = 4 -> 0). No static ray is
      computed from the map (map priors are reserved for the global planner).
  movers (5 x 8): visible rows only, sorted by centre distance:
      [1, rel / 4 (3), vel / 1.5 (3), centre distance / 4]; hidden slots are all zero.

Action: v_xy = a[0:2] * 1.3038 (vector magnitude <= 1.3038), v_z = a[2] * 0.45, world frame.
a[3] (yaw rate) is dropped: the shared runner has no yaw command (Lee holds the current yaw).
"""
import ast
import math
import os
from pathlib import Path

import torch
import torch.nn as nn

VMAX, VZMAX = 1.3038404810405297, 0.45
LIDAR_RANGE, CAM_RANGE = 4.0, 4.0
CRUISE_Z, GOAL_NORM = 1.2, 13.0
ELEVATIONS = (-10.0, 0.0, 10.0, 20.0)
N_AZ = 36
OBS_DIM, ACT_DIM, K = 194, 4, 5
DECISION_DT = 0.1
DEFAULT_GOAL = (6.5, 0.0, 1.2)      # S01, the single-station destination (= RQ1 training goal)
HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN_PY = HERE / 'train.py' if (HERE / 'train.py').exists() else HERE.parent / 'train.py'
DEFAULT_ENV3D_PY = HERE / 'shared_env3d.py' if (HERE / 'shared_env3d.py').exists() else HERE.parent / 'shared_env3d.py'
ENVELOPE_Z = (0.35, 2.2)

# Per-process diagnostics; the research launcher (run_rq1.py) reads and clears these per episode.
EPISODE_LOGS = []


def load_policy_class(train_py=DEFAULT_TRAIN_PY):
    """Return train.Policy compiled from train.py's own source, without importing train.py.

    train.py imports the research modules warehouse_env / shared_env, which share their names
    with the shared benchmark's modules; importing it inside the benchmark process would pick
    up the wrong ones. Only the Policy class definition is executed here.
    """
    source = Path(train_py).read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Policy')
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {'torch': torch, 'nn': nn}
    exec(compile(module, str(train_py), 'exec'), namespace)
    return namespace['Policy']


def load_function(path, name):
    """Return a top-level function compiled from a research module's source (same reason as above:
    shared_env3d imports the research warehouse_env)."""
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {'torch': torch, 'math': math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def n_beams(horizontal):
    lo, hi, step = horizontal
    return len(torch.arange(lo, hi + 1e-6, step))


def expected_obs_dim(cfg, horizontal):
    if cfg.get('sensor', 'lidar') == 'shared':
        return 10 + 4 * n_beams(horizontal) + 8 * K
    return OBS_DIM


_MODEL_CACHE = {}


def load_policy(checkpoint, device, train_py=DEFAULT_TRAIN_PY):
    key = (str(checkpoint), str(device), str(train_py))
    if key not in _MODEL_CACHE:
        try:
            ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        except Exception:   # older torch: tuples in cfg; the checkpoint is our own trusted file
            ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        if ckpt.get('act_dim') != ACT_DIM:
            raise ValueError(f'expected act_dim={ACT_DIM}; got {ckpt.get("act_dim")}')
        cfg = ckpt.get('cfg', {})
        policy = load_policy_class(train_py)(int(ckpt['obs_dim']), act_dim=ACT_DIM, recurrent=cfg.get('recurrent', True)).to(device)
        policy.load_state_dict(ckpt['state'], strict=True)
        policy.eval()
        _MODEL_CACHE[key] = (policy, ckpt)
    return _MODEL_CACHE[key]


def yaw_of(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def lidar_from_depth(depth, horizontal, yaw):
    """Map the shared front depth fan (H, 4) to the 36 x 4 world-frame LiDAR channel.

    A world bin takes the nearest shared beam if one lies within 2.5 deg of it, otherwise (bins
    exactly between two beams, as with the 90 deg fan -45, -35, ..., 45) the nearer reading of the
    two adjacent beams. Bins outside the fan get d = 4 (no hit). Returns (144,) in (4 - d) / 4 and
    a (36,) bool mask of filled bins.
    """
    lo, hi, step = horizontal
    beams = torch.arange(lo, hi + 1, step, device=depth.device, dtype=torch.float32)
    d = torch.full((N_AZ, len(ELEVATIONS)), LIDAR_RANGE, device=depth.device)
    filled = torch.zeros(N_AZ, dtype=torch.bool, device=depth.device)
    yaw_deg = math.degrees(float(yaw))
    for b in range(N_AZ):
        rel = (10.0 * b - yaw_deg + 180.0) % 360.0 - 180.0          # bin direction in the sensor frame
        off = (beams - rel).abs()
        j = int(off.argmin())
        if off[j] <= 2.5:
            d[b] = depth[j]
            filled[b] = True
        elif lo < rel < hi:
            right = int(torch.searchsorted(beams, torch.tensor(rel, device=beams.device)))
            d[b] = torch.minimum(depth[right - 1], depth[right])
            filled[b] = True
    d = d.clamp(max=LIDAR_RANGE)
    return ((LIDAR_RANGE - d) / LIDAR_RANGE).reshape(-1), filled


def ego_features(observation, goal):
    """(10,) ego block shared by both layouts; also returns yaw."""
    ego = observation['ego'].float()
    pos, quat, vel = ego[:3], ego[3:7], ego[7:10]
    yaw = yaw_of(quat)
    gd = goal - pos
    gn = gd.norm().clamp(min=1e-6)
    own = torch.cat([vel[:2] / VMAX, vel[2:3] / VZMAX, yaw.cos()[None], yaw.sin()[None], gd / gn,
                     (gd.norm() / GOAL_NORM)[None], (pos[2:3] - CRUISE_Z)])
    return own, yaw


def pack_shared_observation(observation, goal):
    """Shared policy packet -> sensor="shared" observation (10 + 4 n_az + 40). Returns (obs, extras)."""
    own, yaw = ego_features(observation, goal)
    depth = observation['depth'].float().clamp(max=CAM_RANGE).reshape(-1)       # (n_az, 4) row-major
    rows, valid = observation['dynamic'].float(), observation['dynamic_valid'].bool()
    v = valid.float()[:K, None]
    slots = torch.cat([v, v * rows[:K, 0:3] / 4.0, v * rows[:K, 3:6] / 1.5, v * rows[:K, 9:10] / 4.0], -1)
    obs = torch.cat([own, (CAM_RANGE - depth) / CAM_RANGE, slots.flatten()])
    return obs, dict(yaw=float(yaw), lidar_bins_filled=None, n_visible=int(valid.sum()))


def pack_observation(observation, goal, horizontal):
    """Shared policy packet -> (194,) legacy RQ1 observation (sensor="lidar"). Returns (obs, extras)."""
    ego = observation['ego'].float()
    own, yaw = ego_features(observation, goal)
    lidar, filled = lidar_from_depth(observation['depth'].float(), horizontal, yaw)
    rows, valid = observation['dynamic'].float(), observation['dynamic_valid'].bool()
    slots = torch.zeros(K, 8, device=ego.device)
    vis = rows[valid]
    if len(vis):
        rel, v = vis[:, :3], vis[:, 3:6]
        dist = rel.norm(dim=-1)
        order = dist.argsort()[:K]
        n = len(order)
        slots[:n] = torch.cat([torch.ones(n, 1, device=ego.device), rel[order] / 4.0, v[order] / 1.5,
                               dist[order, None] / 4.0], -1)
    obs = torch.cat([own, lidar, slots.flatten()])
    return obs, dict(yaw=float(yaw), lidar_bins_filled=int(filled.sum()), n_visible=int(valid.sum()))


def action_to_velocity(action):
    """(4,) policy mean -> (3,) world velocity in m/s; a[3] (yaw rate) is not used."""
    a = action.clamp(-1, 1)
    vh = a[:2] * VMAX
    vh = vh * (VMAX / vh.norm().clamp(min=VMAX))
    return torch.cat([vh, a[2:3] * VZMAX])


class RQ1Controller:
    def __init__(self, config):
        checkpoint = config.get('checkpoint') or os.environ.get('RQ1_CHECKPOINT')
        if not checkpoint:
            raise ValueError('set method.checkpoint (or RQ1_CHECKPOINT) to a runs_3d/<cond>_s<seed>/policy.pt')
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.policy, ckpt = load_policy(checkpoint, self.device, config.get('train_py', DEFAULT_TRAIN_PY))
        self.cond = ckpt.get('cond')
        cfg = ckpt.get('cfg', {})
        self.sensor = cfg.get('sensor', 'lidar')
        self.horizontal = tuple(config.get('horizontal', (-80, 80, 10)))
        want = expected_obs_dim(cfg, self.horizontal)
        if int(ckpt.get('obs_dim', -1)) != want:
            raise ValueError(f'{self.cond}: obs_dim {ckpt.get("obs_dim")} does not fit sensor={self.sensor} with '
                             f'horizontal={self.horizontal} (expected {want})')
        if self.sensor == 'shared' and 'fov' in cfg and abs(float(cfg['fov']) - (self.horizontal[1] - self.horizontal[0])) > 1e-6:
            raise ValueError(f'{self.cond}: trained with fov {cfg["fov"]}, sensor grid is {self.horizontal}')
        zb = tuple(float(z) for z in cfg.get('z_bounds', ENVELOPE_Z))
        self.z_bounds = None if zb == ENVELOPE_Z else zb
        self.alt_filter = load_function(config.get('env3d_py', DEFAULT_ENV3D_PY), 'alt_filter') if self.z_bounds else None
        self.goal_source = config.get('goal_source', 'final')          # 'final' or 'runner' (planner waypoint)
        self.final_goal = torch.tensor(config.get('goal', DEFAULT_GOAL), dtype=torch.float32, device=self.device)
        self.physics_dt = 1.0 / float(config.get('physics_hz', 62.0))
        self.decision_dt = float(config.get('decision_dt', DECISION_DT))
        self.log_ticks = bool(config.get('log_ticks', True))
        # test only (interface test c): replace the policy mean by a fixed action, e.g. [0, 0, 1, 0] = full climb
        ta = config.get('test_action')
        self.test_action = None if ta is None else torch.tensor(list(ta), dtype=torch.float32, device=self.device)
        self.reset(seed=None, map_prior=None)

    def reset(self, *, seed, map_prior):
        self.h = self.policy.init_h(1, self.device)
        self.first = torch.ones(1, dtype=torch.bool, device=self.device)
        self.tick = 0
        self.decisions = 0
        self.velocity = None
        self.log = dict(seed=seed, cond=self.cond, goal_source=self.goal_source, decision_ticks=[],
                        goal_mismatch_ticks=0, max_goal_mismatch_m=0.0, obs_min=None, obs_max=None,
                        lidar_bins_filled=None, max_abs_yaw_rad=0.0, actions=[], visible_counts=[],
                        sensor=self.sensor, z_bounds=self.z_bounds, alt_filter_active_ticks=0, max_vz_cut=0.0,
                        test_action=None if self.test_action is None else self.test_action.tolist())
        EPISODE_LOGS.append(self.log)

    def _decision_due(self):
        # Decision k is taken at the physics tick nearest to k * 0.1 s: ticks 0, 6, 12, 19, 25, ...
        return self.tick == round(self.decisions * self.decision_dt / self.physics_dt)

    @torch.no_grad()
    def __call__(self, observation):
        runner_goal = observation['goal'].float().to(self.device)
        mismatch = float((runner_goal - self.final_goal).norm())
        if mismatch > 1e-4:
            self.log['goal_mismatch_ticks'] += 1
            self.log['max_goal_mismatch_m'] = max(self.log['max_goal_mismatch_m'], mismatch)
        if self._decision_due():
            obs = {k: v.to(self.device) for k, v in observation.items()}
            goal = self.final_goal if self.goal_source == 'final' else runner_goal
            if self.sensor == 'shared':
                x, extra = pack_shared_observation(obs, goal)
            else:
                x, extra = pack_observation(obs, goal, self.horizontal)
            mu, _, self.h = self.policy.step(x[None], self.h, self.first)
            self.first = torch.zeros_like(self.first)
            a = mu[0] if self.test_action is None else self.test_action
            self.velocity = action_to_velocity(a)
            self.decisions += 1
            lg = self.log
            lg['decision_ticks'].append(self.tick)
            lg['obs_min'] = x.tolist() if lg['obs_min'] is None else [min(p, q) for p, q in zip(lg['obs_min'], x.tolist())]
            lg['obs_max'] = x.tolist() if lg['obs_max'] is None else [max(p, q) for p, q in zip(lg['obs_max'], x.tolist())]
            lg['lidar_bins_filled'] = extra['lidar_bins_filled']
            lg['max_abs_yaw_rad'] = max(lg['max_abs_yaw_rad'], abs(extra['yaw']))
            if self.log_ticks:
                lg['actions'].append([round(v, 4) for v in a.tolist()])
                lg['visible_counts'].append(extra['n_visible'])
        self.tick += 1
        out = self.velocity.clone()
        if self.alt_filter is not None:     # method-side altitude hold, every tick with the current z
            z = observation['ego'][2].float().to(self.device)
            vz = self.alt_filter(z, out[2], self.z_bounds[0], self.z_bounds[1], VZMAX)
            cut = float((out[2] - vz).abs())
            if cut > 1e-6:
                self.log['alt_filter_active_ticks'] += 1
                self.log['max_vz_cut'] = max(self.log['max_vz_cut'], cut)
            out[2] = vz
        return out


def create(config):
    return RQ1Controller(dict(config))
