"""The 12 shared seeds of an RQ1 S1 checkpoint through the shared mission runner (benchmark/mission_runner.py).

  (via run_train.sh) run_s1_shared.py eval --checkpoint /inputs/<run>/<cond>_s<seed>/policy.pt

Runs the unmodified shared run_missions (warehouse_single, seeds 10000-10011, evaluation config) with
--method s1_adapter:create. Research-side differences, declared in rq1_shared_eval.json:
1. rq1_obsheight h100 / h240: shared_env.SharedEnv is replaced by s1_shared_env.RQ1S1SharedEnv for this process
   (box size in spawn, sensing, packet dims and safety); h044 runs the unmodified SharedEnv.
2. rq1_yaw: mission_runner._step also passes the adapter's target_yaw to the Lee controller (the shared runner
   passes none, so Lee holds the current yaw); fixed-head checkpoints use the unmodified _step.
3. Evaluator-side diagnostics from simulator truth, never given to the policy: per-tick trajectory, minimum
   clearance to unpadded shelves / boxes (box dims), mid-section altitude, band fractions, heading.
4. --alt-safety / --full-safety (default off): the altitude (or altitude + wall) safety filter of s1_evalopts.py
   on the commanded velocity, every tick between the controller (after the shared limit_velocity) and Lee.
5. --speed kXXX (rq1_speed, default: the checkpoint's): set_scenario draws as shared, then frequencies x k.
6. planar_yaw (7.21): as rq1_yaw (target_yaw passed to Lee); the adapter sets vz from the altitude lock every tick.
   Canonical box layout only. Per-episode z range and ticks over / under a box (drone centre within the padded box
   footprint without a collision) are added to each row; the adapter's per-decision actions and first-tick
   commands are written with the trajectory.
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_s1   # noqa: E402  (puts the shared benchmark on sys.path)
from s1_action import PLANAR, flight_flags, official   # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['eval'])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--label', default='')
    p.add_argument('--alt-safety', action='store_true', help='evaluation-only altitude safety filter (default off)')
    p.add_argument('--full-safety', action='store_true', help='altitude + wall safety filter (default off)')
    p.add_argument('--speed', choices=['k075', 'k100', 'k125', 'k150', 'k200'], default=None,
                   help="box speed variant (default: the checkpoint's training speed)")
    return p.parse_args()


def oob_kind(x, y, z, zmin=0.35, zmax=2.2, tol=0.005):
    """Which bound an out-of-bounds exit crossed, from the last logged position (rounded to 1e-4 m)."""
    return 'ceiling' if z >= zmax - tol else 'floor' if z <= zmin + tol else 'side'


def install(config, ckpt_cfg, output_dir, mode=None):
    import torch
    from tensordict import TensorDict
    import mission_runner
    import shared_env
    import s1_adapter

    if ckpt_cfg['obsheight'] != 'h044':
        from s1_shared_env import RQ1S1SharedEnv
        shared_env.SharedEnv = RQ1S1SharedEnv
    env_cls = shared_env.SharedEnv
    if ckpt_cfg['action'] == 'rq1_yaw' or ckpt_cfg['action'] in PLANAR:
        def _step(env, flight, ego, velocities):
            target = s1_adapter.TARGET_YAW[0].reshape(1, 1, 1).to(ego.device)
            motors = flight(ego, target_vel=velocities, target_yaw=target)
            return env.step(TensorDict({'agents': {'action': motors}}, env.batch_size))['next']
        mission_runner._step = _step
    if mode:
        from s1_evalopts import safety
        inner_step = mission_runner._step
        vmax, vzmax = float(config.limits.horizontal), float(config.limits.vertical)

        def _step_safe(env, flight, ego, velocities):
            v = safety(velocities, ego[..., :3].reshape(velocities.shape), mode, vmax, vzmax)
            return inner_step(env, flight, ego, v)
        mission_runner._step = _step_safe

    k = float(config.rq1_speed.k)
    if k != 1.0:       # rq1_speed: the shared draw, then frequencies x k (same phases, same draws)
        orig_set = env_cls.set_scenario

        def set_scenario(self, seed):
            orig_set(self, seed)
            self.frequencies = self.frequencies * k
            self.update_motion_state()
            self.write_motion()
            self.previous_obstacles = self.dyn_obs_state[:, :3].clone()
        env_cls.set_scenario = set_scenario

    from s1_env import box_geometry
    center, amplitude, dims = (torch.tensor(v) for v in box_geometry(config))
    pad = float(config.scenario.padding)
    band = (float((center[:, 2] - amplitude[:, 2].abs() - dims[:, 2] / 2 - pad).min()),
            float((center[:, 2] + amplitude[:, 2].abs() + dims[:, 2] / 2 + pad).max()))
    orig_reset, orig_done = env_cls._reset_idx, env_cls._compute_reward_and_done

    def record(env, pos, quat, vel, tick):
        q = pos[None]
        static = float(torch.maximum(env._lows - q, q - env._highs).clamp_min(0).norm(dim=-1).amin())
        size = env.dyn_obs_size.to(pos.device)
        dynamic = float(((q - env.dyn_obs_state[:, :3]).abs() - size / 2).clamp_min(0).norm(dim=-1).amin())
        w, x, y, z = quat.tolist()
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tr = env._s1
        tr['min_static'] = min(tr['min_static'], static)
        tr['min_dynamic'] = min(tr['min_dynamic'], dynamic)
        foot = size[..., :2] / 2 + pad
        tr['over'] += int(bool(((q[:, :2] - env.dyn_obs_state[:, :2]).abs() < foot).all(-1).any()))
        tgt = s1_adapter.TARGET_YAW[0]
        tr['rows'].append([tick, *[round(c, 4) for c in pos.tolist()], *[round(c, 3) for c in vel.tolist()],
                           round(yaw, 4), None if tgt is None else round(float(tgt), 4), round(static, 3),
                           round(dynamic, 3), *[round(c, 3) for c in env.dyn_obs_state[:2, 1].tolist()]])

    def reset_idx(self, env_ids):
        orig_reset(self, env_ids)
        self._s1 = dict(min_static=math.inf, min_dynamic=math.inf, rows=[], over=0, wmax=0.0)
        if hasattr(self, '_lows'):
            p = self.previous_pose[0]
            quat = p.new_tensor([1., 0., 0., 0.])
            record(self, p, quat, p.new_zeros(3), 0)

    def compute_reward_and_done(self):
        out = orig_done(self)
        if hasattr(self, '_s1'):
            st = self.root_state[0, 0]
            record(self, st[:3], st[3:7], st[7:10], int(self.progress_buf.item()))
            self._s1['wmax'] = max(self._s1['wmax'], float(st[10:13].norm()))
        return out

    env_cls._reset_idx = reset_idx
    env_cls._compute_reward_and_done = compute_reward_and_done
    orig_episode = mission_runner._episode

    def episode(args_, config_, env, flight, policy, ep, td):
        s1_adapter.EPISODE_LOGS.clear()
        row = orig_episode(args_, config_, env, flight, policy, ep, td)
        tr = env._s1
        rows = tr['rows']
        mid = [r[3] for r in rows if abs(r[1]) < 5.0]
        final = rows[-1]
        kind = None
        if row['out_of_bounds']:
            kind = oob_kind(final[1], final[2], final[3])   # logged positions are rounded: 5 mm tolerance
        row.update(minimum_static_clearance_m=tr['min_static'], minimum_dynamic_clearance_m=tr['min_dynamic'],
                   final_position=final[1:4], out_of_bounds_kind=kind,
                   altitude=dict(mean_mid=sum(mid) / len(mid) if mid else None, max=max(r[3] for r in rows),
                                 frac_mid_above_box=sum(z > band[1] for z in mid) / len(mid) if mid else None,
                                 frac_mid_below_box=sum(z < band[0] for z in mid) / len(mid) if mid else None),
                   mean_abs_yaw=sum(abs(r[7]) for r in rows) / len(rows),
                   decisions=len(s1_adapter.EPISODE_LOGS[-1]['decision_ticks']) if s1_adapter.EPISODE_LOGS else None,
                   z_min=min(r[3] for r in rows[1:]) if len(rows) > 1 else None,
                   z_max=max(r[3] for r in rows[1:]) if len(rows) > 1 else None,
                   over_ticks=tr['over'] - int(bool(row['scripted_dynamic_obstacle_collision'])))   # minus the hit tick
        if ckpt_cfg['action'] in PLANAR:      # evaluation-side rule: official success excludes altitude violations
            row.update(flight_flags(row['z_min'], row['z_max'], tr['min_static'], tr['min_dynamic'], tr['wmax']),
                       max_ang_vel=tr['wmax'])
        log = s1_adapter.EPISODE_LOGS[-1] if s1_adapter.EPISODE_LOGS else None
        tdir = output_dir / 'trajectories'
        tdir.mkdir(exist_ok=True)
        with gzip.open(tdir / f"seed_{ep['seed']}.json.gz", 'wt') as fh:
            json.dump(dict(columns=['tick', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'yaw', 'target_yaw', 'static_clear',
                                    'dynamic_clear', 'box0_y', 'box1_y'], rows=rows,
                           adapter=dict(actions=log.get('actions'), commands=log.get('commands'),
                                        decision_ticks=log.get('decision_ticks')) if log else None), fh)
        return row

    mission_runner._episode = episode
    return band, env_cls.__name__


def main():
    args = parse()
    import torch

    assert not (args.alt_safety and args.full_safety), '--alt-safety or --full-safety, not both'
    mode = 'full' if args.full_safety else 'z' if args.alt_safety else None
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cc = ckpt['cfg']
    targs = SimpleNamespace(action=cc['action'], obsheight=cc['obsheight'], num_envs=1, seed=0,
                            output_dir=args.output_dir, speed=args.speed or cc.get('speed', 'k100'), layout='canon',
                            policy=cc.get('rq1_policy', 'plain'))
    config, scenario = train_s1.compose(targs)
    from omegaconf import OmegaConf
    from isaacsim import SimulationApp

    if scenario.station_service_durations_s is None:
        raise SystemExit('supply scenario.station_service_durations_s')
    config.method.checkpoint = args.checkpoint
    config.method.physics_hz = float(config.simulation.frequency)
    config.method.vmax = float(config.limits.horizontal)
    config.method.vzmax = float(config.limits.vertical)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, args.output_dir / 'benchmark.yaml', resolve=True)
    meta = dict(label=args.label, argv=sys.argv, checkpoint=args.checkpoint,
                checkpoint_sha256=train_s1.sha256(args.checkpoint), checkpoint_cfg=cc, cond=ckpt.get('cond'),
                runner='benchmark/mission_runner.run_missions (shared, 384d6bc)', method='s1_adapter:create',
                env_replaced=cc['obsheight'] != 'h044',
                step_passes_target_yaw=cc['action'] == 'rq1_yaw' or cc['action'] in PLANAR, altitude_lock=cc.get('altitude_lock'),
                alt_safety=__import__('s1_evalopts').alt_safety_desc() if args.alt_safety else None,
                safety_filter=__import__('s1_evalopts').safety_desc(mode), checkpoint_safety=cc.get('safety', 'none'),
                rq1_policy=targs.policy, research_dirty=os.environ.get('RQ1_RESEARCH_DIRTY'),
                speed=targs.speed, speed_k=float(config.rq1_speed.k),
                set_scenario_scaled=float(config.rq1_speed.k) != 1.0,
                shared_commit=os.environ.get('NAVRL_SHARED_COMMIT'), research_commit=os.environ.get('RQ1_RESEARCH_COMMIT'),
                files_sha256={p.name: train_s1.sha256(p) for p in sorted(HERE.glob('*.py'))})
    (args.output_dir / 'rq1_shared_eval.json').write_text(json.dumps(meta, indent=2))
    app = SimulationApp({'headless': True, 'width': 960, 'height': 720, 'fast_shutdown': True})
    try:
        import isaaclab
        import warp
        import torchrl
        import tensordict
        runtime = dict(gpu=torch.cuda.get_device_name(), python=sys.version, torch=torch.__version__,
                       cuda=torch.version.cuda, torchrl=torchrl.__version__, tensordict=tensordict.__version__,
                       warp=warp.__version__, isaaclab=isaaclab.__version__,
                       isaacsim=train_s1.shared_run.isaacsim_version(), shutdown_mode='fast')
        train_s1.shared_run.prepare_reference_imports(config)
        from mission_runner import run_missions
        rargs = SimpleNamespace(mode='eval', method='s1_adapter:create', allocator=None, output_dir=args.output_dir,
                                repo_root=train_s1.ROOT, checkpoint=None, verify_peer_contact=False, gui=False,
                                scenario='warehouse_single')
        cfg = train_s1.shared_run.navrl_runtime_config(rargs, config)
        train_s1.shared_run.record_actuator(runtime, rargs)
        band, env_name = install(config, cc, args.output_dir, mode=mode)
        meta.update(box_collision_band=band, env_class=env_name)
        (args.output_dir / 'rq1_shared_eval.json').write_text(json.dumps(meta, indent=2))
        run_missions(rargs, cfg, config, None, runtime, scenario)
        if cc['action'] in PLANAR:
            eps = json.loads((args.output_dir / 'episodes.json').read_text())
            lock = dict(official(eps, lambda e: e['mission_success']), n=len(eps),
                        z_min=min(e['z_min'] for e in eps), z_max=max(e['z_max'] for e in eps),
                        over_ticks=sum(e['over_ticks'] for e in eps))
            (args.output_dir / 'lock_summary.json').write_text(json.dumps(lock, indent=2))
            print(json.dumps(lock), flush=True)
        print('NAVRL_RUN_COMPLETE', flush=True)
        app.close(skip_cleanup=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
