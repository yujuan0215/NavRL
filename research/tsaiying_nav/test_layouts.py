"""Tests of run_rq1_train_layouts.py without Isaac Sim: python test_layouts.py FLAT [cpu]   (needs torch, pyyaml)
FLAT = folder with yujuan's 7.24 files (isaac_train/*.py, train.py). Stubbed: physics (the commanded velocity is reached with a 0.15 s
lag), USD, and the LiDAR, which here intersects the cells that the benchmark's own _paint_shelf_terrain has painted. Everything else is
the real code: environment, missions, cubes, scoring, observation, network and PPO. Not covered: Isaac's terrain mesh and ray caster
(-> 'check' mode) and flight dynamics."""
import ast
import json
import math
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TMP = Path(tempfile.mkdtemp())
DEV = 'cpu' if 'cpu' in sys.argv[2:] or not torch.cuda.is_available() else 'cuda'
FLAT = TMP / 'flat'
shutil.copytree(sys.argv[1], FLAT)
for f in ('run_rq1_train_final', 'run_rq1_train_layouts', 'shelf_layouts', 'check_final', 'check_layouts', 's1_frame'):
    shutil.copy(HERE / f'{f}.py', FLAT)
os.environ.update(RQ1_FLAT=str(FLAT), NAVRL_SHARED_ROOT=str(ROOT))
sys.path[:0] = [str(FLAT), str(ROOT / 'benchmark')]


class D(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def wrap(x):
    return D({k: wrap(v) for k, v in x.items()}) if isinstance(x, dict) else [wrap(v) for v in x] if isinstance(x, list) else x


def module(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m
    return m


class Any:
    def __init__(self, *a, **k): self.__dict__.update(k)
    def __getattr__(self, n): return Any
    def __call__(self, *a, **k): return self


# ---- stubs
class Drone:
    n, params = 1, None

    def __init__(self, n):
        self.s = torch.zeros(n, 1, 13, device=DEV); self.s[..., 3] = 1.; self.cmd = torch.zeros(n, 1, 4, device=DEV)

    def get_state(self, env_frame=False): return self.s.clone()
    def _reset_idx(self, ids, _): pass
    def set_world_poses(self, p, q, ids): self.s[ids, :, :3], self.s[ids, :, 3:7] = p, q
    def set_velocities(self, v, ids): self.s[ids, :, 7:13] = v
    def apply_action(self, m): self.cmd = m


class NavigationEnv:
    def __init__(self, cfg):
        self.cfg, self.num_envs, self.device, self.dt = cfg, cfg.env.num_envs, torch.device(DEV), 1 / 62
        self.lidar_range, self.lidar_hbeams, self.lidar_vbeams, self.lidar_resolution = 4., 17, 4, (17, 4)
        self.drone = Drone(self.num_envs)
        self.init_vels = torch.zeros(self.num_envs, 1, 6, device=DEV)
        self.sim = types.SimpleNamespace(step=self._physics)
        self._design_scene()
        from sensor import pattern
        self.rays = pattern(D(horizontal=(-80, 80, 10), vertical=(-10, 0, 10, 20)), DEV)[1]
        self.lidar = types.SimpleNamespace(cfg=Any(), data=types.SimpleNamespace(), reset=lambda ids: self._cast(), update=lambda dt, **k: self._cast())
        self._cast()

    def enable_render(self, _): pass
    def _terrain_shelves(self): return reference_env.SHELF_LAYOUT if self.shelf_scene else []

    def _design_scene(self):                       # paints the terrain with the benchmark's function
        self.shelf_scene = True
        paint['_SHELF_TERRAIN'] = self._terrain_shelves()
        size = reference_env.TerrainGeneratorCfg(size=(40., 40.)).size
        self.cells = painted(size)

    def _physics(self, render=False):
        s, c = self.drone.s, self.drone.cmd
        yaw = 2 * torch.atan2(s[..., 6], s[..., 3])
        yaw = yaw + (torch.remainder(c[..., 3] - yaw + math.pi, 2 * math.pi) - math.pi) * min(1, self.dt / .1)
        s[..., 7:10] += (c[..., :3] - s[..., 7:10]) * self.dt / .15
        s[..., :3] += s[..., 7:10] * self.dt
        s[..., 3:7] = torch.stack([(yaw / 2).cos(), 0 * yaw, 0 * yaw, (yaw / 2).sin()], -1)

    def _cast(self):
        from sensor import _box_intersections, rotate_yaw
        s = self.drone.s[:, 0]
        o, r = s[:, :3].clone(), rotate_yaw(self.rays.expand(len(s), -1, 3), s[:, 3:7])
        t = torch.full(r.shape[:2], torch.inf, device=DEV)
        near = ((self.cells[:, :2] - o[:, None, :2]).abs() < 9).all(-1).any(0)
        for b in self.cells[near]:
            t = torch.minimum(t, _box_intersections(b[:3] - o[:, None], r, b[3:]))
        t = torch.minimum(t, torch.where(r[..., 2] < 0, -o[:, None, 2] / r[..., 2], torch.inf))         # floor
        self.lidar._ray_directions_w = r
        self.lidar.data.pos_w = o
        self.lidar.data.ray_hits_w = torch.where(t[..., None].isfinite(), o[:, None] + r * t[..., None], torch.inf)      # a miss is inf, as in Isaac Lab


def painted(size):
    """World boxes (centre, size) of the painted cells, indexed as Isaac Lab's height_field_to_mesh does: it keeps a border of one
    cell, so the painter gets size - 0.1 m and its vertex i lies at (i + 1) * 0.1 - size / 2."""
    import numpy as np
    full, size = size, [v - .1 for v in size]
    out = []
    for shelf in paint['_SHELF_TERRAIN']:
        hf, keep = np.zeros([round(v * 10) for v in size]), paint['_SHELF_TERRAIN']
        paint['_SHELF_TERRAIN'] = [shelf]
        paint['_paint_shelf_terrain'](hf, D(size=size, horizontal_scale=.1, vertical_scale=.1))
        paint['_SHELF_TERRAIN'] = keep
        ix, iy = hf.any(1).nonzero()[0], hf.any(0).nonzero()[0]
        lo = [(ix[0] + 1) * .1 - full[0] / 2, (iy[0] + 1) * .1 - full[1] / 2, 0.]
        hi = [(ix[-1] + 1) * .1 - full[0] / 2, (iy[-1] + 1) * .1 - full[1] / 2, hf.max() * .1]
        out.append([*((a + b) / 2 for a, b in zip(lo, hi)), *(b - a for a, b in zip(lo, hi))])
    return torch.tensor(out, device=DEV, dtype=torch.float32)


tree = ast.parse((ROOT / 'benchmark/reference_env.py').read_text(encoding='utf-8'))
paint = {}
exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_paint_shelf_terrain'], []), 'paint', 'exec'), paint)
reference_env = module('reference_env', NavigationEnv=NavigationEnv, TerrainGeneratorCfg=lambda **k: D(k))


class Body:
    def __init__(self, cfg): self.data = types.SimpleNamespace(root_pos_w=None)
    def write_root_state_to_sim(self, s): self.data.root_pos_w = s[:, :3].clone()
    def write_data_to_sim(self): pass
    def update(self, dt): pass


RC = type('RC', (Any,), dict(InitialStateCfg=Any))
module('isaaclab'); module('isaaclab.sim', **{k: Any for k in ('CuboidCfg', 'RigidBodyPropertiesCfg', 'CollisionPropertiesCfg', 'MassPropertiesCfg', 'PreviewSurfaceCfg')})
sys.modules['isaaclab'].sim = sys.modules['isaaclab.sim']
module('isaaclab.assets', RigidObject=Body, RigidObjectCfg=RC)
module('isaacsim'); module('isaacsim.core'); module('isaacsim.core.simulation_manager', SimulationManager=type('S', (), dict(get_physics_sim_view=staticmethod(lambda: None))))
lee = type('Lee', (), dict(__init__=lambda s, *a: None, to=lambda s, d: s, __call__=lambda s, ego, target_vel, target_yaw: torch.cat([target_vel, target_yaw], -1)))
module('omni_drones'); module('omni_drones.controllers', LeePositionController=lee)
module('utils', vec_to_new_frame=None); module('navrl_visibility', filter_actor_observations=None)
from contextlib import nullcontext  # noqa: E402
module('omegaconf', open_dict=nullcontext, OmegaConf=type('O', (), dict(save=staticmethod(lambda *a, **k: None))))
module('run', navrl_runtime_config=lambda a, config: D(env=D(), env_dyn=D(), sensor=D(), benchmark=config, headless=True, warehouse_training=False))
y = lambda p: wrap(yaml.safe_load(Path(p).read_text(encoding='utf-8')))
cfgs = Path(os.environ.get('RQ1_CONFIG', FLAT / 'config'))
config = D(scenario=y(ROOT / 'benchmark/config/scenario/reference.yaml'), limits=y(ROOT / 'benchmark/config/limits/reference.yaml'),
           sensor=y(ROOT / 'benchmark/config/sensor/reference.yaml'), simulation=D(frequency=62), evaluation=D(tolerance=.4), protocol='canonical', rule=D(peek=[]),
           **{g: y(cfgs / g / f'{n}.yaml') for g, n in (('rq1_action', 'planar_yaw_g4'), ('rq1_obsheight', 'h044'), ('rq1_train', 'rstp'), ('rq1_speed', 'k100'),
                                                        ('rq1_ppo', 'lock2400'), ('rq1_policy', 'sym_y'), ('rq1_layout', 'jitter'))})
import layout  # noqa: E402
layout.configure(config)
import placements, planner, shelf_layouts as L, train_s1  # noqa: E402,E401
nominal = planner.NominalMap(layout.shelves_for(config.scenario), tuple(config.scenario.bounds))
scenario = types.SimpleNamespace(nominal_map=nominal, bases=placements.BASE_POSITIONS[:1], stations=placements.STATION_POSITIONS[:1],
                                 max_episode_time_s=1600 / 62, num_controlled_uavs=1, layout='warehouse')


def start(resume=None, **kw):
    """Import the trainer as its launcher does (main() stubbed) and return (train_s1, args)."""
    for m in ('s1_env', 'train_s1', 's1_ppo', 'check_layouts', 'check_final'):
        sys.modules.pop(m, None)
    os.environ.update(RESUME=resume or '', RESUME_IT='1200' if resume else '0')
    import train_s1
    train_s1.main = lambda: None
    sys.argv = ['x', 'train']
    code = (FLAT / 'run_rq1_train_layouts.py').read_text(encoding='utf-8')
    exec(compile(code, 'run_rq1_train_layouts.py', 'exec'), dict(__name__='__main__'))
    out = Path(tempfile.mkdtemp(dir=TMP))
    (out / 'rq1_train.json').write_text('{}')
    return train_s1, types.SimpleNamespace(**{**dict(num_envs=256, seed=0, iters=2, horizon=64, save_every=1, action='planar_yaw_g4', obsheight='h044', train='rstp',
        safety='none', speed='k100', ppo='lock2400', policy='sym_y', layout='jitter', time_limit=0, stop_zero_success_at=0, output_dir=out), **kw})


def ok(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{info}]' if info != '' else ''), flush=True)
    results.append(bool(cond))


results = []
# 1. layouts
ok('layouts are valid', not any(L.problems(x) for x in (*L.TRAIN, *L.HELD_OUT)))
ok('held-out layouts differ from every training layout', not {x.shelves for x in L.TRAIN} & {x.shelves for x in L.HELD_OUT})
paint['_SHELF_TERRAIN'] = list(nominal.shelves); a = painted((40., 40.))
paint['_SHELF_TERRAIN'] = L.terrain_shelves(nominal.shelves); b = painted(L.terrain_size())
ok('benchmark shelves are painted exactly as before', torch.allclose(a, b[:12], atol=1e-4))
want = torch.tensor([[x, y, sx, sy] for _, x, y, sx, sy, _ in paint['_SHELF_TERRAIN']], device=DEV)
err = torch.stack([b[:, 0] - b[:, 3] / 2 - (want[:, 0] - want[:, 2] / 2), b[:, 0] + b[:, 3] / 2 - (want[:, 0] + want[:, 2] / 2),
                   b[:, 1] - b[:, 4] / 2 - (want[:, 1] - want[:, 3] / 2), b[:, 1] + b[:, 4] / 2 - (want[:, 1] + want[:, 3] / 2)], -1)
ok('offsets are those measured in Isaac (7.23.3: 0 and -0.1 m), in every layout', (err - torch.tensor([0., -.1, 0., -.1], device=DEV)).abs().max() < 1e-3,
   [round(v, 2) for v in err[0].tolist()])
for lay in (*L.TRAIN, *L.HELD_OUT):
    planner.GlobalPlanner(planner.NominalMap(lay.shelves, nominal.bounds)).plan((-6.5, lay.aisle_y), (6.5, lay.aisle_y))
ok('A* finds the way through every layout', True)

# 2. environment
T, args = start()
env = T.build_env(args, config, scenario)
import check_layouts  # noqa: E402
g = torch.tensor(env.group, device=DEV)
ok('environment groups 55 / 20 / 25 %', [int((g == k).sum()) for k in range(3)] == [141, 51, 64], [int((g == k).sum()) for k in range(3)])
seen, mid, clear, faces, boxbad = torch.zeros(10, device=DEV), [0, 0], 9., {}, 0
for _ in range(20):
    env.reset_envs(torch.arange(env.num_envs, device=env.device)); env._cast()
    s = env.scene
    seen += torch.bincount(s, minlength=10)
    ok_g = ((g == 0) & (s != 1)) | ((g == 1) & (s == 1)) | ((g == 2) & (s < 2))
    boxbad += int((~ok_g).sum()) + int((env.peer_mode != (g == 2)).sum()) + int((env.open_mode != (s == 1)).sum())
    mid[0] += int((~env.no_mid & (g == 0)).sum()); mid[1] += int((g == 0).sum())
    clear = min(clear, float(torch.where(env.open_mode, 9., env.static_clearance(env.start_pt)).min()))
    for k, r in check_layouts.shelf_faces(env).items():
        faces.setdefault(k, []).append(r)
    for t in (0., 3.1, 7.7):                        # cubes never overlap a shelf of their own layout
        env.tick[:] = int(t * 62); env._move_boxes()
        p, h = env.box_pos[:, None, :5], env.box_dims[:5] / 2
        hit = ((p + h > env._lows[:, :, None]) & (p - h < env._highs[:, :, None])).all(-1)
        boxbad += int((hit.any(-1).any(-1) & ~env.open_mode & (g == 0)).sum())
ok('scenes, modes and cube routes are consistent', boxbad == 0, f'{boxbad} errors')
ok('every scene is drawn', (seen > 0).all(), [int(v) for v in seen])
ok('90% of the warehouse group has the middle cube', abs(mid[0] / mid[1] - .9) < .02, round(mid[0] / mid[1], 3))
ok('starts are clear of shelves', clear > .3, f'{clear:.2f} m')
rep = {k: check_layouts.summary(v) for k, v in faces.items()}
ok('LiDAR hits lie on the shelves that are scored, none in the open scene', 1 not in rep and len(rep) == 9 and all(r['hits'] > 1000 and r['stray'] == 0 for r in rep.values()))
med = {k: [r[n] for n in check_layouts.FACES] for k, r in rep.items()}
ok('LiDAR / scoring offset is the benchmark\'s in every layout', all(None not in m for m in med.values()) and max(abs(a - b) for m in med.values() for a, b in zip(m, med[0])) < .03, med[0])

# 3. scripted flight without the cubes: goals are reachable through observation, action, frames, waypoints and scoring
from s1_obs import wrap as wr, yaw_of  # noqa: E402
move = env._move_boxes
def parked():  # noqa: E302
    move(); env.box_pos = torch.full_like(env.box_pos, 40.); env.box_vel = torch.zeros_like(env.box_vel)
env._move_boxes = parked  # noqa: E305
env.reset_envs(torch.arange(env.num_envs, device=env.device)); env.records = []
finite = torch.tensor(True, device=DEV)
for _ in range(260):
    st = env.state[:, 0]; yaw, d = yaw_of(st[:, 3:7]), env.goal - st[:, :3]
    u = d[:, :2] / d[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6); sp = (d[:, :2].norm(dim=-1) * 1.5).clamp(max=.8); c, s = yaw.cos(), yaw.sin()
    ob, rw, _, _ = env.decision_step(torch.stack([(c * u[:, 0] + s * u[:, 1]) * sp, (-s * u[:, 0] + c * u[:, 1]) * sp, (wr(torch.atan2(u[:, 1], u[:, 0]) - yaw) * 2).clamp(-1, 1)], -1))
    finite &= ob.isfinite().all() & rw.isfinite().all()
r = {m: [x['outcome'] for x in env.records if x['mode'] == m] for m in ('cube_wh', 'cube_new', 'cube_open')}
maps = [nominal.shelves, (), *(x.shelves for x in L.TRAIN)]
corner = lambda x: min(math.dist(x['final'][:2], (a + i * w / 2, b + j * q / 2)) for _, a, b, w, q, _ in maps[x['scene']] for i in (-1, 1) for j in (-1, 1))
clip = [round(corner(x), 2) for x in env.records if x['outcome'] == 'shelf' and x['mode'] != 'peer_wh']
# this pilot is blind and WaypointFollower turns 0.4 m before a waypoint: it may clip the padded corner (0.2 * sqrt 2 = 0.28 m), nothing else
ok('following the A* waypoints arrives; the only contacts are clipped shelf corners', min(v.count('success') / len(v) for v in r.values()) >= .95 and max(clip, default=0) <= .30
   and not any(v.count('oob') + v.count('timeout') + v.count('box') for v in r.values()), ({m: {o: v.count(o) for o in sorted(set(v))} for m, v in r.items()}, clip))
ok('observations and rewards are finite', bool(env.obs.isfinite().all()) and bool(finite), '')

# 4. PPO: two iterations from a saved policy; yaw control on from the start, entropy schedule continued
T, args = start()
base, _ = T.load_trainer(FLAT / 'train.py', {}, None)
import s1_sym  # noqa: E402
pol = s1_sym.policy_class(base, 'sym_y')(133, act_dim=3)
with torch.no_grad():
    pol.logstd[:] = -1.234
good = dict(frame='heading', action='planar_yaw_g4', rq1_policy='sym_y')
torch.save(dict(state=pol.state_dict(), cfg={**good, 'frame': None}), TMP / 'world.pt')
torch.save(dict(state=pol.state_dict(), cfg=good), TMP / 'resume.pt')
try:
    start(str(TMP / 'world.pt')); refused = False
except SystemExit:
    refused = True
ok('a world-frame policy is refused', refused)
T, args = start(str(TMP / 'resume.pt'), num_envs=128)
T.train_mode(args, config, scenario)
run = next(args.output_dir.glob('s1_*'))
rows = [json.loads(x) for x in (run / 'env_log.jsonl').read_text().splitlines()]
modes = [json.loads(x) for x in (run / 'mode_log.jsonl').read_text().splitlines()]
ck = torch.load(run / 'policy.pt', map_location='cpu', weights_only=False)
ok('training runs, starts from the given policy', len(rows) == 2 and all(abs(v + 1.234) < .05 for v in rows[0]['logstd']) and ck['cfg']['resumed_it'] == 1200, rows[0]['logstd'])
ok('yaw control is on when resuming', all(x['w_scale'] == 1. for x in rows), [x['w_scale'] for x in rows])
ok('entropy schedule starts at 0.01', abs(rows[0]['ent_coef'] - .01) < 1e-6 and rows[0]['gamma'] == .997, (rows[0]['ent_coef'], rows[0]['gamma']))
ok('log has the new layouts, checkpoint is marked for evaluation', modes[0]['it'] == 1200 and set(modes[0]['layouts']) == {'benchmark', 'open', *(x.name for x in L.TRAIN)}
   and any(m['cube_new'] for m in modes) and ck['cfg']['frame'] == 'heading' and ck['cfg']['rq1_policy'] == 'sym_y')
print(f'{sum(results)}/{len(results)} passed')
sys.exit(not all(results))
