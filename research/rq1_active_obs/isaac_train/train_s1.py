"""In-container launcher for RQ1 S1 training in Isaac Sim (see run_train.sh).

  smoke  : interface checks on a few envs (yaw-following rays, per-env boxes, packet parity with the shared
           sensor.visible_surfaces, decision timing, flight response) -> smoke.json
  bench  : throughput at --num-envs: env-only decisions/s with random actions, then train.py's recurrent PPO
           for --bench-train-seconds -> bench.json (+ the partial training log)
  check  : (1) drone-centre box collision band from the env's own safety test, (2) yaw target-vs-actual gap at
           full yaw rate, (3) altitude hold at --hold-z with a 10 Hz P controller (no training) -> check.json
  train  : train.py's recurrent PPO (Policy GRU 256, train()), compiled from train.py's own source, on RQ1S1Env;
           --time-limit stops a run early (the last checkpoint every --save-every iterations is kept)

PPO hyperparameters are train.py's argparse defaults (lr 3e-4, gamma 0.99, lambda 0.95, clip 0.2, vf 0.5,
ent 0.01, 4 epochs, 4 minibatches), horizon 64; rq1_yaw / planar_yaw runs use head_unlock (100, 200).
rq1_ppo lock (7.21): gamma 0.997, entropy coefficient schedule and logstd projection (s1_ppo); per-dimension action
std logged in env_log.jsonl every iteration. rq1_layout (7.21): --layout canon | mirror | mix (+rq1_layout=...).
7.23: --policy plain | sym_y (+rq1_policy=..., s1_sym.py; recorded as cfg['rq1_policy'], absent = plain) and
--layout jitter (middle-box centre y drawn per episode).
"""
import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ.get('NAVRL_SHARED_ROOT', '/workspace/NavRL')).resolve()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'benchmark'), str(HERE)]

import run as shared_run          # noqa: E402  (shared benchmark/run.py, unmodified)

PPO = dict(lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, vf=0.5, ent=0.01, epochs=4, minibatches=4)
HEAD_UNLOCK = (100, 200)
LOCK_PPO = ('lock', 'lock2400')     # rq1_ppo variants that use s1_ppo (gamma, entropy schedule, logstd projection)
START_EDGES = (-6.5, -4.2, -1.9, 0.4, 2.7, 5.0)      # training start-x histogram bins (env_log start_x_hist)
START_BASE_X = -6.5


class EarlyStop(Exception):
    pass


class Deadline(Exception):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['smoke', 'bench', 'train', 'check'])
    p.add_argument('--action', choices=['rq1_yaw', 'shared', 'planar_yaw', 'planar_yaw_g4'], default='rq1_yaw')
    p.add_argument('--obsheight', choices=['h044', 'h100', 'h240'], default='h044')
    p.add_argument('--speed', choices=['k075', 'k100', 'k125', 'k150', 'k200', 'krand'], default='k100',
                   help='box speed variant (rq1_speed): frequency multipliers x k')
    p.add_argument('--train', choices=['base', 'rs', 'rstp', 'tp', 'rstpttc'], default='base',
                   help='training variant (rq1_train group); evaluation always uses base')
    p.add_argument('--ppo', choices=['const', 'anneal', *LOCK_PPO], default='const',
                   help='PPO schedule (rq1_ppo): anneal = lr and entropy coefficient fall linearly late in training; '
                        'lock = gamma 0.997, entropy schedule, logstd projection; lock2400 = lock with the '
                        'entropy schedule over iterations 1200-2399')
    p.add_argument('--layout', choices=['canon', 'mirror', 'mix', 'jitter'], default='canon',
                   help='box layout (rq1_layout): mirror = box centres y negated; mix = 50%% of episodes mirrored; '
                        'jitter = middle-box centre y drawn per episode')
    p.add_argument('--policy', choices=['plain', 'sym_y'], default='plain', help='policy network (rq1_policy)')
    p.add_argument('--safety', choices=['none', 'full'], default='none',
                   help='full: the s1_evalopts altitude + wall safety filter inside the training env (default none)')
    p.add_argument('--stop-zero-success-at', type=int, default=0,
                   help='pilot early stop: stop at this iteration if training success has been 0 throughout (0: off)')
    p.add_argument('--hold-z', type=float, default=2.10, help='check mode: altitude-hold target (m)')
    p.add_argument('--num-envs', type=int, default=256)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--iters', type=int, default=400)
    p.add_argument('--horizon', type=int, default=64)
    p.add_argument('--save-every', type=int, default=50)
    p.add_argument('--time-limit', type=float, default=0.0, help='seconds of training before stopping (0: none)')
    p.add_argument('--bench-env-seconds', type=float, default=40.0)
    p.add_argument('--bench-train-seconds', type=float, default=80.0)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--label', default='')
    return p.parse_args()


def compose(args):
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scenario import resolve

    with initialize_config_dir(config_dir=str(ROOT / 'benchmark/config'), version_base=None):
        config = hydra_compose(config_name='rq1_s1', overrides=[
            'scenario=warehouse_single', f'rq1_action={args.action}', f'rq1_obsheight={args.obsheight}',
            f"rq1_train={getattr(args, 'train', 'base')}", f"rq1_speed={getattr(args, 'speed', None) or 'k100'}",
            f"rq1_ppo={getattr(args, 'ppo', None) or 'const'}", f"+rq1_layout={getattr(args, 'layout', None) or 'canon'}",
            f"+rq1_policy={getattr(args, 'policy', None) or 'plain'}"])
    OmegaConf.set_struct(config, True)
    OmegaConf.set_struct(config.method, False)
    scenario = resolve(config)            # shared check: canonical scenario geometry and trajectories
    # shared mission checks (benchmark/run.py main), unchanged
    ref = lambda group: OmegaConf.load(ROOT / f'benchmark/config/{group}/reference.yaml')
    if (config.limits != ref('limits') or config.simulation.frequency != ref('simulation').frequency
            or config.sensor != ref('sensor')):
        raise SystemExit('S1 training uses the canonical limits, timestep and reference sensor')
    if config.protocol != 'canonical' or config.sensor.condition != 'opaque':
        raise SystemExit('S1 training uses canonical opaque observations')
    if scenario.num_controlled_uavs != 1 or len(scenario.stations) != 1 or scenario.layout != 'warehouse':
        raise SystemExit('S1 is warehouse_single')
    return config, scenario


def load_trainer(train_py, conditions, make_env):
    """train.Policy and train.train() compiled from train.py's source (train.py imports research modules whose
    names clash with the shared benchmark's warehouse_env / shared_env, so it cannot be imported here)."""
    import torch
    import torch.nn as nn

    tree = ast.parse(Path(train_py).read_text())
    nodes = [n for n in tree.body if (isinstance(n, ast.ClassDef) and n.name == 'Policy')
             or (isinstance(n, ast.FunctionDef) and n.name == 'train')]
    assert len(nodes) == 2
    ns = dict(torch=torch, nn=nn, json=json, os=os, time=time, CONDITIONS=conditions, make_env=make_env)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(train_py), 'exec'), ns)
    return ns['Policy'], ns['train']


class VecEnv:
    """The interface train.train() uses (observe / step / obs_dim / act_dim / w_scale) + per-iteration env log."""

    def __init__(self, env, log_path, horizon, deadline=None, stop_zero_success_at=0):
        self.env, self.horizon, self.deadline = env, horizon, deadline
        self.stop_at, self.any_success = stop_zero_success_at, False
        self.schedule = None            # callable(it) at the start of each iteration (rq1_ppo anneal)
        self.sched_state = {}           # logged: current lr / entropy coefficient
        self.log_hook = None            # callable() -> dict logged every iteration (rq1_ppo lock: action std)
        self.obs_dim, self.act_dim = env.obs_dim, env.act_dim
        self.log = open(log_path, 'a') if log_path else None
        self.n = 0
        self.t_window = time.time()
        self.t0 = time.time()

    @property
    def w_scale(self):
        return self.env.w_scale

    @w_scale.setter
    def w_scale(self, value):
        self.env.w_scale = value

    def observe(self):
        return self.env.obs

    def step(self, action):
        if self.n % self.horizon == 0:                 # start of training iteration it: schedules
            it = self.n // self.horizon
            if self.env.speed_random:
                self.env.set_speed_iteration(it)
            if self.schedule is not None:
                self.schedule(it)
        out = self.env.decision_step(action)
        self.n += 1
        if self.n % self.horizon == 0:
            self.flush()
        if self.deadline is not None and time.time() > self.deadline:
            raise Deadline()
        return out

    def flush(self):
        import torch
        recs, self.env.records = self.env.records, []
        now = time.time()
        n = len(recs)
        frac = lambda k: sum(r['outcome'] == k for r in recs) / n if n else None
        kind = lambda k: sum(r['oob_kind'] == k for r in recs) / n if n else None
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        succ = [r['time_s'] for r in recs if r['outcome'] == 'success']
        draws, self.env.start_draws = self.env.start_draws, []
        sx = torch.cat(draws).tolist() if draws else []           # starts drawn (episodes begun) this iteration
        edges = START_EDGES
        hist = [sum(lo <= x < hi or (k == len(edges) - 2 and x == hi) for x in sx)
                for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
        rec = dict(it=self.n // self.horizon - 1, episodes=n, succ=frac('success'), coll_shelf=frac('shelf'),
                   coll_box=frac('box'), oob=frac('oob'), timeout=frac('timeout'), arrival_s=mean(succ),
                   mid_z=mean([r['mid_z'] for r in recs if r['mid_z'] is not None]),
                   max_z=mean([r['max_z'] for r in recs]),
                   frac_mid_above_box=mean([r['frac_mid_above_box'] for r in recs if r['frac_mid_above_box'] is not None]),
                   mean_abs_yaw=mean([r['mean_abs_yaw'] for r in recs]), w_scale=self.env.w_scale,
                   decisions_per_s=self.horizon * self.env.num_envs / max(now - self.t_window, 1e-9),
                   wall=now - self.t0, seed_next=getattr(self.env, 'seed_next', None),
                   start_drawn=len(sx), start_x_mean=mean(sx),
                   start_at_base=(sum(abs(x - START_BASE_X) < 1e-3 for x in sx) / len(sx) if sx else None),
                   start_x_hist=hist, oob_ceiling=kind('ceiling'), oob_floor=kind('floor'), oob_side=kind('side'))
        if self.env.speed_random:
            kd, self.env.speed_draws = self.env.speed_draws, []
            rec.update(speed_hi=self.env.speed_hi, k_drawn=len(kd), k_mean=mean(kd), k_max=max(kd) if kd else None)
        if self.env.mid_range is not None:             # rq1_layout jitter: middle-box centre y drawn, success by y
            md, self.env.mid_draws = self.env.mid_draws, []
            rec.update(mid_y_drawn=len(md), mid_y_mean=mean(md), mid_y_min=min(md) if md else None, mid_y_max=max(md) if md else None)
            for key, lo, hi in (('neg', -9, -.1), ('mid', -.1, .1), ('pos', .1, 9)):
                rec[f'succ_midy_{key}'] = mean([r['outcome'] == 'success' for r in recs if lo <= r['mid_y'] < hi])
        elif self.env.box_center_env is not None:      # rq1_layout mirror / mix: layouts drawn, success per layout
            ld, self.env.layout_draws = self.env.layout_draws, []
            sub = lambda m: [r['outcome'] == 'success' for r in recs if r['mirrored'] == m]
            rec.update(layout_drawn=len(ld), mirror_frac=mean(ld), succ_canon=mean(sub(False)), succ_mirror=mean(sub(True)))
        rec.update(self.sched_state)
        if self.log_hook is not None:
            rec.update(self.log_hook())
        st = getattr(self.env, 'ttc_stats', None)
        if st is not None and self.env.reward_cfg.ttc_w > 0:      # TTC penalty (rstpttc): mean per active decision
            rec.update(ttc_mean=st[0] / max(st[2], 1), ttc_frac=st[1] / max(st[2], 1))
            self.env.ttc_stats = [0.0, 0.0, 0.0]
        self.t_window = now
        self.any_success |= bool(rec['succ'])
        if self.log:
            self.log.write(json.dumps(rec) + '\n')
            self.log.flush()
        if self.stop_at and rec['it'] >= self.stop_at and not self.any_success:
            raise EarlyStop(rec['it'])
        return rec


def cond_name(args):
    train = getattr(args, 'train', 'base')
    head = {'rq1_yaw': 'yaw', 'planar_yaw': 'pyaw', 'planar_yaw_g4': 'pyawg4'}.get(args.action, 'fix')
    layout = getattr(args, 'layout', None) or 'canon'
    return (f"s1_{head}_{args.obsheight}" + ('' if train == 'base' else f'_{train}')
            + ('_safe' if getattr(args, 'safety', 'none') == 'full' else '')
            + ('' if (getattr(args, 'speed', None) or 'k100') == 'k100' else f'_{args.speed}')
            + ('' if (getattr(args, 'ppo', None) or 'const') == 'const' else f'_{args.ppo}')
            + ('' if (getattr(args, 'policy', None) or 'plain') == 'plain' else '_sym')
            + ('' if layout == 'canon' else f'_{layout}'))


def build_env(args, config, scenario, **kw):
    from omegaconf import OmegaConf
    import torch
    from s1_env import RQ1S1Env, TRAIN_SEED_STRIDE

    cfg = shared_run.navrl_runtime_config(SimpleNamespace(gui=False), config)
    cfg.env.num_envs = args.num_envs
    cfg.env.max_episode_length = math.ceil(scenario.max_episode_time_s * config.simulation.frequency)
    if 'seeds' not in kw:
        kw['seed_base'] = (args.seed + 1) * TRAIN_SEED_STRIDE
    env = RQ1S1Env(cfg, config, scenario, **kw)
    OmegaConf.save(cfg, args.output_dir / 'resolved.yaml', resolve=True)
    torch.cuda.synchronize()
    return env


def checkpoint_cfg(env, args):
    d = env.describe()
    return dict(env='isaac_s1', recurrent=True, sensor='packet11', fov=160.0, obs_dim=env.obs_dim,
                act_dim=env.act_dim, action=args.action, obsheight=args.obsheight, box_dims=d['box_dims'],
                box_center=d['box_center'], box_amplitude=d['box_amplitude'], decision_ticks=d['decision_ticks'],
                yaw_rate_max=d['yaw_rate_max'], yaw_lead_max=d['yaw_lead_max'], reward=d['reward'], train_seed_base=getattr(env, 'seed_base', None),
                train=d['train_variant'], random_start=d['random_start'], safety=getattr(args, 'safety', 'none'), speed=d['speed'], speed_k=d['speed_k'],
                speed_random=d['speed_random'], ppo=getattr(args, 'ppo', 'const'),
                head_unlock=list(HEAD_UNLOCK) if env.yaw_variant else None,
                altitude_lock=d['altitude_lock'], layout=d['layout'], mirror_prob=d['mirror_prob'],
                rq1_policy=getattr(args, 'policy', None) or 'plain', mid_y_range=d['mid_y_range'])


def train_args(args, out):
    return SimpleNamespace(cond=cond_name(args), seed=args.seed, device='cuda', num_envs=args.num_envs,
                           horizon=args.horizon, iters=args.iters, save_every=args.save_every, out=str(out), **PPO)


# ---------------------------------------------------------------------------------------------- modes
def smoke(args, config, scenario):
    import torch
    from sensor import visible_surfaces, rotate_yaw, pattern
    from s1_env import box_hits, visible_surfaces_batched, yaw_of, wrap, DECISION_TICKS

    report = {}
    env = build_env(args, config, scenario)
    N, dev = env.num_envs, env.device
    report['describe'] = env.describe()
    obs = env.obs
    report['obs_shape'] = list(obs.shape)
    report['obs_finite'] = bool(obs.isfinite().all())
    # (1) per-env boxes: different scenarios, physical prims at the analytic poses
    report['episode_seeds'] = env.ep_seed.tolist()
    report['box_pos_env_spread_m'] = float((env.box_pos - env.box_pos[:1]).norm(dim=-1).max())
    phys = torch.stack([obj.data.root_pos_w for obj in env.dyn_obs_list], 1)      # (N, K, 3)
    report['physical_box_vs_analytic_max_m'] = float((phys - env.box_pos).norm(dim=-1).max())
    report['n_box_prims'] = [int(obj.num_instances) for obj in env.dyn_obs_list]
    # (2) packet parity: batched sensing vs the shared visible_surfaces, env by env
    data = env.lidar.data
    origins, rays, hits = data.pos_w, env.lidar._ray_directions_w, data.ray_hits_w
    static = (hits - origins[:, None]).norm(dim=-1)
    dists = box_hits(origins, rays, env.box_pos, env.box_dims)
    mine = visible_surfaces_batched(origins, static, dists, env.box_pos, env.box_vel, env.box_dims, env.lidar_range, 5)
    worst = 0.0
    for i in range(N):
        ref = visible_surfaces(origins[i:i + 1], static[i:i + 1], dists[i:i + 1], env.box_pos[i], env.box_vel[i],
                               env.box_dims, env.lidar_range, 'opaque', 5)
        for a, b in zip(mine, ref):
            worst = max(worst, float((a[i:i + 1].float() - b.float()).abs().max()))
    report['packet_vs_shared_visible_surfaces_max_abs'] = worst
    # (3) rays follow yaw; (4) flight response; per action variant
    yaw_cmd = 1.0 if env.yaw_variant else 0.0
    a = torch.zeros(N, env.act_dim, device=dev)
    a[:, 0] = 1.0
    if env.yaw_variant:
        a[:, env.yaw_index] = yaw_cmd
    rows, tick0 = [], int(env.tick[0])
    for k in range(20):
        env.decision_step(a)
        st = env.state[0, 0]
        rows.append(dict(dec=k + 1, tick=int(env.tick[0]), x=float(st[0]), z=float(st[2]), vx=float(st[7]),
                         yaw=float(yaw_of(st[3:7])), target_yaw=float(env.target_yaw[0])))
    report['decision_ticks'] = [r['tick'] for r in rows[:4]]
    report['flight'] = rows
    _, dirs = pattern(config.sensor, dev)
    want = rotate_yaw(dirs[None].expand(N, -1, -1), env.state[:, 0, 3:7])
    _ = env.lidar.data
    report['ray_dirs_vs_rotate_yaw_max'] = float((env.lidar._ray_directions_w - want).abs().max())
    first = env.lidar._ray_directions_w[0, 0]
    report['first_ray_azimuth_minus_yaw_deg'] = math.degrees(float(wrap(torch.atan2(first[1], first[0]) - yaw_of(env.state[0, 0, 3:7]))))
    report['finished_records'] = env.records[:4]
    (args.output_dir / 'smoke.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ('flight', 'describe')}), flush=True)


def check(args, config, scenario):
    import torch
    from s1_env import yaw_of, wrap, DECISION_TICKS

    env = build_env(args, config, scenario, seeds=[30000 + i for i in range(args.num_envs)], reset_on_done=False)
    N, dev, dt = env.num_envs, env.device, env.dt
    report = dict(describe=env.describe())

    # (1) collision band: drone at a box's xy, z grid, box centre at the extremes of its vertical motion
    K = env.box_center.shape[0]
    zs = torch.arange(0.0, 2.6001, 0.005, device=dev)
    band = {}
    for cz_off in (-1.0, 0.0, 1.0):
        boxes = env.box_center.clone()
        boxes[:, 2] += cz_off * env.box_amp[:, 2].abs()
        boxes = boxes.expand(len(zs), K, 3).clone()
        k = 2
        pos = torch.stack([boxes[:, k, 0], boxes[:, k, 1], zs], -1)
        _, hit, _ = env.safety(pos, pos, boxes, boxes)
        z_hit = zs[hit]
        band[f'centre_z={float(boxes[0, k, 2]):.2f}'] = [round(float(z_hit.min()), 3), round(float(z_hit.max()), 3)]
    report['box_collision_band'] = dict(by_centre=band, union=env.band, bounds_z=env.bounds[2:],
                                        box_dims=env.box_dims[0].tolist(), padding=env.pad)

    def run(actions_fn, n_dec, lead):
        env.reset_envs(torch.arange(N, device=dev))
        env.finished[:] = False
        env.records = []
        env.obs = env.observe()
        env.yaw_lead = lead
        env.tick_log = []
        for k in range(n_dec):
            env.decision_step(actions_fn(k))
        log = torch.stack(env.tick_log)          # (T, N, 6)
        env.tick_log = None
        return log

    # (2) yaw gap at full yaw rate (hover, and flying forward), with the clamp and without it
    yaw_rows = {}
    for lead in (env.yaw_lead, None):
        def act(k):
            a = torch.zeros(N, env.act_dim, device=dev)
            a[:, env.yaw_index] = 1.0
            a[1::2, 0] = 1.0                     # odd envs also fly forward
            return a
        log = run(act, 30, lead)                 # 2.9 s: forward envs stay short of the first junction
        steady = log[int(1.0 / dt):]             # after the first second
        gap = wrap(steady[..., 4] - steady[..., 3])
        unwrapped = torch.cumsum(torch.cat([log[:1, :, 3] * 0, wrap(log[1:, :, 3] - log[:-1, :, 3])]), 0)
        rate = (unwrapped[-1] - unwrapped[int(1.0 / dt)]) / ((len(log) - 1 - int(1.0 / dt)) * dt)
        yaw_rows['clamp_%s' % lead] = dict(mean_abs_gap_rad=float(gap.abs().mean()), max_abs_gap_rad=float(gap.abs().max()),
                                           actual_yaw_rate_rad_s=float(rate.mean()),
                                           actual_yaw_rate_hover=float(rate[0::2].mean()),
                                           actual_yaw_rate_forward=float(rate[1::2].mean()))
    report['yaw_full_rate'] = yaw_rows

    # (3) altitude hold at hold_z, 10 Hz P control on the measured z; horizontal / yaw profiles per env
    hz = args.hold_z
    profiles = ['forward', 'forward+yaw_sweep', 'stop_go', 'zigzag', 'hover', 'forward+yaw_sweep']
    def act(k):
        st = env.state[:, 0]
        a = torch.zeros(N, env.act_dim, device=dev)
        if not env.planar:                       # planar_yaw: altitude held by the lock (column 2 is the yaw rate)
            a[:, 2] = (2.0 * (hz - st[:, 2]) / env.vzmax).clamp(-1, 1)
        t = k * DECISION_TICKS * dt
        go = (st[:, 0] < 5.5).float()
        for i in range(N):
            p = profiles[i % len(profiles)]
            if p.startswith('forward'):
                a[i, 0] = go[i]
            if p == 'stop_go':
                a[i, 0] = go[i] * float(int(t / 2.0) % 2 == 0)
            if p == 'zigzag':
                a[i, 0] = 0.7 * go[i]
                a[i, 1] = 0.3 * (1.0 if int(t / 1.0) % 2 == 0 else -1.0) * go[i]
            if p.endswith('yaw_sweep') and env.yaw_variant:
                a[i, env.yaw_index] = 1.0 if int(t / 2.0) % 2 == 0 else -1.0
        return a
    log = run(act, env.max_decisions, env.yaw_lead)
    hold = {}
    for i in range(N):
        z, x = log[:, i, 2], log[:, i, 0]
        reached = (z >= hz - 0.02).nonzero()
        if len(reached) == 0:
            hold[f'{i}:{profiles[i % len(profiles)]}'] = dict(reached=False)
            continue
        t0 = int(reached[0]) + int(0.5 / dt)
        end = len(z)
        if profiles[i % len(profiles)] != 'hover':
            past = (x[t0:] > 5.5).nonzero()
            end = t0 + int(past[0]) if len(past) else end
        err = z[t0:end] - hz
        hold[f'{i}:{profiles[i % len(profiles)]}'] = dict(
            reached=True, window_s=float((end - t0) * dt), std_m=float(err.std()), max_abs_m=float(err.abs().max()),
            max_m=float(err.max()), min_m=float(err.min()), mean_m=float(err.mean()),
            mean_speed=float(log[t0:end, i, 5].abs().mean()))
    report['altitude_hold'] = dict(target_z=hz, per_env=hold, records=env.records,
                                   overall_max_abs_m=max(v['max_abs_m'] for v in hold.values() if v['reached']),
                                   overall_std_m=float(torch.tensor([v['std_m'] for v in hold.values() if v['reached']]).max()))
    (args.output_dir / 'check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'describe'}), flush=True)


def bench(args, config, scenario):
    import torch

    env = build_env(args, config, scenario)
    torch.cuda.reset_peak_memory_stats()
    a = lambda: torch.rand(env.num_envs, env.act_dim, device=env.device) * 2 - 1
    for _ in range(10):
        env.decision_step(a())
    torch.cuda.synchronize()
    t0, steps = time.time(), 0
    while time.time() - t0 < args.bench_env_seconds:
        env.decision_step(a())
        steps += 1
    torch.cuda.synchronize()
    env_rate = steps * env.num_envs / (time.time() - t0)
    out = args.output_dir / 'bench_train'
    vec = VecEnv(env, None, args.horizon, deadline=time.time() + args.bench_train_seconds)
    conds = {cond_name(args): checkpoint_cfg(env, args)}
    _, train = load_trainer(HERE / 'train.py', conds, lambda *a_, **k_: vec)
    targs = train_args(args, out)
    targs.save_every = 0
    t1 = time.time()
    try:
        train(targs)
    except Deadline:
        pass
    log = [json.loads(line) for line in open(out / f'{targs.cond}_s{args.seed}' / 'log.jsonl')]
    walls = [r['wall'] for r in log]
    per_iter = [b - a_ for a_, b in zip(walls, walls[1:])]
    sec_iter = sum(per_iter) / len(per_iter) if per_iter else (walls[0] if walls else None)
    result = dict(num_envs=env.num_envs, env_only_decisions_per_s=env_rate, env_only_decisions=steps * env.num_envs,
                  train_iters_done=len(log), train_sec_per_iter=sec_iter,
                  train_decisions_per_s=args.horizon * env.num_envs / sec_iter if sec_iter else None,
                  est_run_hours_400_iters=400 * sec_iter / 3600 if sec_iter else None,
                  torch_max_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                  torch_max_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30,
                  train_log=log, train_wall_s=time.time() - t1)
    (args.output_dir / 'bench.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'train_log'}), flush=True)


def train_mode(args, config, scenario):
    import torch

    env = build_env(args, config, scenario)
    if args.safety == 'full':
        import s1_evalopts
        env.lee = s1_evalopts.LeeHook(env.lee, env, mode='full')
    cond = cond_name(args)
    run_dir = args.output_dir / f'{cond}_s{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.time_limit if args.time_limit > 0 else None
    vec = VecEnv(env, run_dir / 'env_log.jsonl', args.horizon, deadline=deadline,
                 stop_zero_success_at=args.stop_zero_success_at)
    conds = {cond: checkpoint_cfg(env, args)}
    base_policy, train = load_trainer(HERE / 'train.py', conds, lambda *a_, **k_: vec)
    if args.policy != 'plain':              # rq1_policy: train() looks its Policy up in these globals
        import s1_sym
        train.__globals__['Policy'] = s1_sym.policy_class(base_policy, str(config.rq1_policy.name))
    targs = train_args(args, args.output_dir)
    pc = config.rq1_ppo
    adam = torch.optim.Adam
    assert pc.name == args.ppo and pc.name in ('const', 'anneal', *LOCK_PPO), f'rq1_ppo {pc.name}: no code path'
    if pc.name == 'anneal':
        # train.py unchanged: record the Adam it creates; at the start of each iteration set its lr and the args.ent
        # the loss reads. Before `start` both stay at the train.py defaults (identical to const).
        holder = {}

        class RecordingAdam(adam):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                holder['opt'] = self

        torch.optim.Adam = RecordingAdam
        lr0, ent0, a0, last = PPO['lr'], PPO['ent'], int(pc.start), args.iters - 1

        def schedule(it):
            f = min(max((it - a0) / max(last - a0, 1), 0.0), 1.0)
            lr = lr0 + (float(pc.lr_end) - lr0) * f
            targs.ent = ent0 + (float(pc.ent_end) - ent0) * f
            for g in holder['opt'].param_groups:
                g['lr'] = lr
            vec.sched_state.update(lr=lr, ent_coef=targs.ent)
        vec.schedule = schedule
    proj = None
    if pc.name in LOCK_PPO:
        # train.py unchanged: gamma via args.gamma; entropy coefficient via args.ent at the start of each iteration;
        # logstd projected to [logstd_min, logstd_max] after every Adam step (s1_ppo); lr stays 3e-4.
        import s1_ppo
        targs.gamma = float(pc.gamma)
        ns = train.__globals__
        proj = s1_ppo.LogstdProjection(ns, pc.logstd_min, pc.logstd_max).install()

        def schedule(it):
            targs.ent = s1_ppo.ent_at(it, pc, PPO['ent'])
            vec.sched_state.update(ent_coef=targs.ent, gamma=targs.gamma, lr=PPO['lr'])
        vec.schedule = schedule
        vec.log_hook = lambda: dict(std=proj.std(), logstd=proj.logstd())
    ppo_meta = dict(PPO, gamma=targs.gamma, horizon=args.horizon, iters=args.iters, num_envs=args.num_envs,
                    seed=args.seed, save_every=args.save_every, schedule=pc.name)
    if pc.name in LOCK_PPO:
        ppo_meta.update(ent_start=int(pc.ent_start), ent_stop=int(pc.ent_stop), ent_end=float(pc.ent_end),
                        logstd_project=[float(pc.logstd_min), float(pc.logstd_max)])
    meta = json.loads((args.output_dir / 'rq1_train.json').read_text())
    meta.update(cond=cond, checkpoint_cfg=conds[cond], ppo=ppo_meta, time_limit_s=args.time_limit)
    (args.output_dir / 'rq1_train.json').write_text(json.dumps(meta, indent=2))
    stopped, early = False, None
    t0 = time.time()
    try:
        train(targs)
    except Deadline:
        stopped = True
    except EarlyStop as e:
        # pilot rule: training success 0 through iteration stop_at -> stop, record as hovering. policy.pt = the
        # checkpoint saved after iteration stop_at (policy_it<stop_at>.pt), so the evaluators and the queue run on it.
        ck = run_dir / f'policy_it{args.stop_zero_success_at}.pt'
        shutil.copyfile(ck, run_dir / 'policy.pt')
        early = dict(at_iteration=e.args[0], reason='training success 0 throughout (hovering)', policy_pt_from=ck.name)
    torch.optim.Adam = adam
    if proj is not None:
        proj.restore()
        meta.update(final_logstd=proj.logstd(), final_std=proj.std())
    meta.update(stopped_at_time_limit=stopped, early_stop=early, train_wall_s=time.time() - t0,
                train_seeds_used=[getattr(env, 'seed_base', None), env.seed_next - 1],
                torch_max_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    (args.output_dir / 'rq1_train.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(dict(cond=cond, stopped_at_time_limit=stopped, train_wall_s=meta['train_wall_s'])), flush=True)


def main():
    args = parse()
    config, scenario = compose(args)
    import torch
    from omegaconf import OmegaConf
    from isaacsim import SimulationApp

    assert torch.cuda.is_available()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, args.output_dir / 'benchmark.yaml', resolve=True)
    provenance = dict(label=args.label, argv=sys.argv, mode=args.mode, action=args.action, obsheight=args.obsheight,
                      train=args.train, stop_zero_success_at=args.stop_zero_success_at, safety=args.safety,
                      speed=args.speed, ppo=args.ppo, layout=args.layout, policy=args.policy,
                      num_envs=args.num_envs, seed=args.seed,
                      shared_commit=os.environ.get('NAVRL_SHARED_COMMIT'),
                      research_commit=os.environ.get('RQ1_RESEARCH_COMMIT'),
                      research_dirty=os.environ.get('RQ1_RESEARCH_DIRTY'),
                      files_sha256={p.name: sha256(p) for p in sorted(HERE.glob('*.py'))},
                      shared_run_py_sha256=sha256(ROOT / 'benchmark/run.py'),
                      observation='actor and critic: pack_observation(shared packet) only; reward uses simulator truth')
    (args.output_dir / 'rq1_train.json').write_text(json.dumps(provenance, indent=2))
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480, 'fast_shutdown': True})
    try:
        import isaaclab
        runtime = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, isaaclab=isaaclab.__version__,
                       isaacsim=shared_run.isaacsim_version())
        print(json.dumps(runtime), flush=True)
        shared_run.prepare_reference_imports(config)
        shared_run.record_actuator(runtime, SimpleNamespace(checkpoint=None))
        (args.output_dir / 'runtime.json').write_text(json.dumps(runtime, indent=2))
        dict(smoke=smoke, bench=bench, train=train_mode, check=check)[args.mode](args, config, scenario)
        print('RQ1_TRAIN_COMPLETE', flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
