"""Research-side launcher for the shared opt-in missions (RQ1 adapter).

Runs the unmodified shared code from feat/shared-benchmark (benchmark/run.py helpers and
benchmark/mission_runner.run_missions) with three research-side differences, all declared in
rq1_run.json and RESULTS.md 7.14:

1. ``--config rq1_fov90`` composes benchmark/config/rq1_fov90.yaml (sensor=rq1_fov90, 90 deg
   fan). The shared run.py only composes ``benchmark`` and rejects any horizontal grid other than
   [-80, 80, 10]; this launcher accepts exactly that grid or the declared rq1_fov90 grid
   [-45, 45, 10]. All other shared mission checks are repeated unchanged.
2. Evaluator-side diagnostics, computed from simulator truth after each physics step and never
   given to the policy: minimum static / dynamic clearance with the shared definition (drone
   centre to unpadded shelf boxes / 0.44 m cubes, sampled at reset and every tick; the
   warehouse_single episode record has no clearance field), and a per-tick trajectory.
3. method.horizontal / method.physics_hz are filled from the composed sensor and simulation
   groups so the adapter maps the depth fan it actually receives.

Usage (inside the Isaac Sim 5.1 image, see run_isaac.sh):
  python.sh run_rq1.py {init,smoke,eval} --config {benchmark,rq1_fov90} --scenario warehouse_single \
      --method rq1_adapter:create --override method.checkpoint=/inputs/... --output-dir /outputs/NAME
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('NAVRL_SHARED_ROOT', '/workspace/NavRL')).resolve()
BRIDGE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'benchmark'), str(BRIDGE)]

import run as shared_run          # noqa: E402  (shared benchmark/run.py, unmodified)

GRIDS = {'benchmark': [-80, 80, 10], 'rq1_fov90': [-45, 45, 10]}
COLLISION_BAND = (1.2 - 0.1 - 0.22 - 0.20, 1.2 + 0.1 + 0.22 + 0.20)   # cube centre +-0.1 m, half 0.22, pad 0.20


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse():
    from scenario import PRESETS
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['init', 'smoke', 'eval'])
    p.add_argument('--config', choices=sorted(GRIDS), default='benchmark')
    p.add_argument('--scenario', choices=PRESETS, default='warehouse_single')
    p.add_argument('--method', default='rq1_adapter:create')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--override', action='append', default=[])
    p.add_argument('--shutdown-mode', choices=['default', 'graceful', 'fast'], default='fast')
    p.add_argument('--gui', action='store_true')
    p.add_argument('--label', default='')
    p.add_argument('--dump-packets', type=int, default=0, metavar='STRIDE',
                   help='test only: every STRIDE ticks save the raw policy packet with the simulator truth it was '
                        'built from (drone state, sensor origin, mover centres / velocities) to packets/seed_N.pt')
    args = p.parse_args()
    args.headless = not args.gui
    args.allocator = None
    args.scenario_bank = None
    args.checkpoint = None
    args.repo_root = ROOT
    return p, args


def compose(p, args):
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    from scenario import apply_overrides, resolve

    with initialize_config_dir(config_dir=str(ROOT / 'benchmark/config'), version_base=None):
        config = hydra_compose(config_name=args.config, overrides=[f'scenario={args.scenario}'])
    OmegaConf.set_struct(config, True)
    OmegaConf.set_struct(config.method, False)
    config = apply_overrides(config, args.override)
    scenario = resolve(config)
    # Shared mission checks from benchmark/run.py main(), unchanged except the horizontal grid.
    canonical_limits = OmegaConf.load(ROOT / 'benchmark/config/limits/reference.yaml')
    canonical_simulation = OmegaConf.load(ROOT / 'benchmark/config/simulation/reference.yaml')
    canonical_range = OmegaConf.load(ROOT / 'benchmark/config/sensor/reference.yaml').max_range
    if (config.limits != canonical_limits or config.simulation.frequency != canonical_simulation.frequency
            or config.sensor.max_range != canonical_range):
        p.error('shared missions require the canonical flight limits, timestep, and LiDAR range')
    if config.protocol != 'canonical' or config.sensor.condition != 'opaque':
        p.error('shared missions require canonical opaque observations')
    if ':' not in args.method:
        p.error('use a module:factory method')
    s = config.sensor
    if list(s.horizontal) != GRIDS[args.config] or list(s.vertical) != [-10, 0, 10, 20] or s.slots != 5:
        p.error(f'config {args.config} must use horizontal {GRIDS[args.config]}, the reference elevations and 5 slots')
    if args.mode == 'eval':
        if scenario.station_service_durations_s is None:
            p.error('supply scenario.station_service_durations_s')
        if scenario.num_controlled_uavs > 1 or len(scenario.stations) > 1:
            p.error('this launcher has no allocator; use a single-UAV, single-station scenario')
    config.method.horizontal = list(s.horizontal)
    config.method.physics_hz = float(config.simulation.frequency)
    return config, scenario


def install_diagnostics(args, config):
    """Evaluator-side clearance and trajectory logging (simulator truth; not visible to the policy)."""
    import torch
    import mission_runner
    import shared_env
    import rq1_adapter

    env_cls = shared_env.SharedEnv
    width = float(config.scenario.box_width)
    orig_reset, orig_done = env_cls._reset_idx, env_cls._compute_reward_and_done

    def sample(env, positions):
        q = positions[:, None]
        static = torch.maximum(env._lows - q, q - env._highs).clamp_min(0).norm(dim=-1).amin(-1)
        if len(env.dyn_obs_state):
            movers = env.dyn_obs_state[:, :3]
            dynamic = ((q - movers[None]).abs() - width / 2).clamp_min(0).norm(dim=-1).amin(-1)
            rel = movers[None] - q
            dxy = rel[..., :2].norm(dim=-1)
            k = dxy.argmin(-1)
            near_dxy = dxy.gather(1, k[:, None])[:, 0]
            near_dz = rel[..., 2].gather(1, k[:, None])[:, 0]
        else:
            dynamic = near_dxy = near_dz = torch.full_like(static, float('inf'))
        return static, dynamic, near_dxy, near_dz

    def record(env, positions, velocities, quats, tick):
        static, dynamic, near_dxy, near_dz = sample(env, positions)
        tr = env._rq1
        tr['min_static'] = min(tr['min_static'], float(static.min()))
        tr['min_dynamic'] = min(tr['min_dynamic'], float(dynamic.min()))
        w, x, y, z = quats[0].tolist()
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        p, v = positions[0].tolist(), velocities[0].tolist()
        tr['rows'].append([tick, *[round(c, 4) for c in p], *[round(c, 3) for c in v], round(yaw, 4),
                           round(float(static[0]), 3), round(float(dynamic[0]), 3),
                           round(float(near_dxy[0]), 3), round(float(near_dz[0]), 3)])

    def reset_idx(self, env_ids):
        orig_reset(self, env_ids)
        self._rq1 = dict(min_static=math.inf, min_dynamic=math.inf, rows=[])
        if not hasattr(self, '_lows'):          # reset issued during construction, before the scene boxes exist
            return
        n = self.drone.n
        quats = torch.zeros(n, 4, device=self.device)
        quats[:, 0] = 1
        record(self, self.previous_pose.clone(), torch.zeros(n, 3, device=self.device), quats, 0)

    def compute_reward_and_done(self):
        out = orig_done(self)
        if not hasattr(self, '_rq1'):
            return out
        state = self.root_state[0]
        record(self, state[:, :3], state[:, 7:10], state[:, 3:7], int(self.progress_buf.item()))
        return out

    env_cls._reset_idx = reset_idx
    env_cls._compute_reward_and_done = compute_reward_and_done

    if args.dump_packets:
        orig_obs = env_cls._compute_state_and_obs

        def compute_state_and_obs(self):
            td = orig_obs(self)
            if hasattr(self, '_rq1'):
                k = self._rq1.setdefault('obs_calls', 0)
                self._rq1['obs_calls'] = k + 1
                if k % args.dump_packets == 0:
                    ob = td['agents', 'observation']
                    self._rq1.setdefault('packets', []).append(dict(
                        call=k, ego=ob['ego'][0, 0].cpu(), depth=ob['depth'][0, 0].cpu(),
                        dynamic=ob['dynamic'][0, 0].cpu(), dynamic_valid=ob['dynamic_valid'][0, 0].cpu(),
                        origin=self.lidars[0].data.pos_w[0].cpu(), movers=self.dyn_obs_state[:, :3].cpu(),
                        mover_vel=self.dyn_obs_vel.cpu()))
            return td

        env_cls._compute_state_and_obs = compute_state_and_obs
    orig_episode = mission_runner._episode

    def episode(args_, config_, env, flight, policy, ep, td):
        rq1_adapter.EPISODE_LOGS.clear()
        row = orig_episode(args_, config_, env, flight, policy, ep, td)
        tr = env._rq1
        if tr.get('packets'):
            pdir = args_.output_dir / 'packets'
            pdir.mkdir(exist_ok=True)
            torch.save(dict(packets=tr['packets'], lows=env._lows.cpu(), highs=env._highs.cpu(),
                            box_width=width), pdir / f'seed_{row["seed"]}.pt')
        rows = tr['rows']
        x = [r[1] for r in rows]
        z = [r[3] for r in rows]
        mid = [r[3] for r in rows if abs(r[1]) < 5.0]
        near = [abs(r[11]) for r in rows if r[10] < 1.0]
        band = [COLLISION_BAND[0] <= h <= COLLISION_BAND[1] for h in mid]
        final = rows[-1]
        goal = list(config_.method.get('goal', rq1_adapter.DEFAULT_GOAL))
        adapter = rq1_adapter.EPISODE_LOGS[-1] if rq1_adapter.EPISODE_LOGS else {}
        ticks = adapter.get('decision_ticks', [])
        gaps = [b - a for a, b in zip(ticks, ticks[1:])]
        row.update(
            minimum_static_clearance_m=tr['min_static'], minimum_dynamic_clearance_m=tr['min_dynamic'],
            final_position=final[1:4], final_goal_distance_m=math.dist(final[1:4], list(goal)),
            altitude=dict(mean_mid=sum(mid) / len(mid) if mid else None, max=max(z), min=min(z),
                          frac_mid_in_collision_band=sum(band) / len(band) if band else None,
                          median_abs_dz_mover_within_1m=sorted(near)[len(near) // 2] if near else None,
                          ticks_mover_within_1m=len(near), max_x=max(x)),
            max_abs_yaw_rad=max(abs(r[7]) for r in rows),
            adapter=dict(cond=adapter.get('cond'), decisions=len(ticks), ticks=row['steps'],
                         decision_gap_ticks=sorted(set(gaps)), goal_source=adapter.get('goal_source'),
                         goal_mismatch_ticks=adapter.get('goal_mismatch_ticks'),
                         max_goal_mismatch_m=adapter.get('max_goal_mismatch_m'),
                         lidar_bins_filled=adapter.get('lidar_bins_filled'),
                         obs_min=min(adapter['obs_min']) if adapter.get('obs_min') else None,
                         obs_max=max(adapter['obs_max']) if adapter.get('obs_max') else None,
                         max_visible=max(adapter.get('visible_counts') or [0]),
                         sensor=adapter.get('sensor'), z_bounds=adapter.get('z_bounds'),
                         alt_filter_active_ticks=adapter.get('alt_filter_active_ticks'),
                         max_vz_cut=adapter.get('max_vz_cut'), test_action=adapter.get('test_action')))
        if args_.output_dir is not None:
            tdir = args_.output_dir / 'trajectories'
            tdir.mkdir(exist_ok=True)
            with gzip.open(tdir / f"seed_{ep['seed']}.json.gz", 'wt') as fh:
                json.dump(dict(columns=['tick', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'yaw', 'static_clear',
                                        'dynamic_clear', 'nearest_mover_dxy', 'nearest_mover_dz'],
                               rows=rows, decision_ticks=ticks, actions=adapter.get('actions'),
                               visible_counts=adapter.get('visible_counts'),
                               obs_min=adapter.get('obs_min'), obs_max=adapter.get('obs_max')), fh)
        return row

    mission_runner._episode = episode


def main():
    p, args = parse()
    config, scenario = compose(p, args)
    from omegaconf import OmegaConf
    if args.output_dir.resolve().is_relative_to(ROOT):
        p.error('choose an output directory outside the repository')
    import torch
    import torchrl
    import tensordict
    from isaacsim import SimulationApp

    assert torch.cuda.is_available(), 'a CUDA device is required'
    gpu = torch.cuda.get_device_name()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, args.output_dir / 'benchmark.yaml', resolve=True)
    checkpoint = config.method.get('checkpoint')
    try:
        ckpt_cfg = torch.load(checkpoint, map_location='cpu', weights_only=True).get('cfg', {}) if checkpoint else {}
    except Exception:   # tuples in cfg on older torch; our own trusted file
        ckpt_cfg = torch.load(checkpoint, map_location='cpu', weights_only=False).get('cfg', {})
    shared_sensor = ckpt_cfg.get('sensor', 'lidar') == 'shared'
    trained_fov = float(ckpt_cfg.get('fov', 90.0))
    grid_fov = float(config.sensor.horizontal[1] - config.sensor.horizontal[0])
    reasons = ['dynamics: trained on first-order velocity lag (tau 0.4 s / 0.3 s), run on Hummingbird + Lee at 62 Hz']
    if not shared_sensor:
        reasons.append('static LiDAR: trained 360 deg static-only; here only the shared front depth fan '
                       '(also returns moving cubes), other bins = no hit')
    if abs(trained_fov - grid_fov) > 1e-6:
        reasons.append(f'camera: trained {trained_fov:g} deg, run with the {grid_fov:g} deg fan')
    if shared_sensor:
        reasons.append('surfaces: trained depth sees floor (z=0 plane) + shelf boxes + mover cubes; Isaac depth '
                       'sees the warehouse meshes / height field (small offsets, see interface test)')
    provenance = dict(
        label=args.label, argv=sys.argv, config=args.config, scenario=args.scenario, mode=args.mode,
        sensor_horizontal=list(config.sensor.horizontal),
        variant='rq1_fov90 (named sensor variant: 90 deg fan)' if args.config == 'rq1_fov90' else 'shared reference sensor (160 deg)',
        checkpoint_sensor=ckpt_cfg.get('sensor', 'lidar'), checkpoint_fov=trained_fov,
        checkpoint_z_bounds=list(ckpt_cfg.get('z_bounds', (0.35, 2.2))),
        zero_shot_transfer=not shared_sensor or abs(trained_fov - grid_fov) > 1e-6,
        transfer_gaps=reasons,
        shared_commit=os.environ.get('NAVRL_SHARED_COMMIT'), research_commit=os.environ.get('RQ1_RESEARCH_COMMIT'),
        checkpoint=checkpoint, checkpoint_sha256=sha256(checkpoint) if checkpoint else None,
        adapter_sha256=sha256(BRIDGE / 'rq1_adapter.py'), launcher_sha256=sha256(Path(__file__)),
        shared_run_py_sha256=sha256(ROOT / 'benchmark/run.py'),
        diagnostics='evaluator-side clearance and trajectories from simulator truth; not given to the policy',
    )
    (args.output_dir / 'rq1_run.json').write_text(json.dumps(provenance, indent=2))
    launch = {'headless': args.headless, 'width': 960, 'height': 720}
    if args.shutdown_mode != 'default':
        launch['fast_shutdown'] = args.shutdown_mode == 'fast'
    app = SimulationApp(launch)
    try:
        import isaaclab
        import warp
        runtime = dict(gpu=gpu, python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                       torchrl=torchrl.__version__, tensordict=tensordict.__version__, warp=warp.__version__,
                       isaaclab=isaaclab.__version__, isaacsim=shared_run.isaacsim_version(),
                       shutdown_mode=args.shutdown_mode)
        print(json.dumps(runtime), flush=True)
        shared_run.prepare_reference_imports(config)
        from mission_runner import run_missions
        cfg = shared_run.navrl_runtime_config(args, config)
        shared_run.record_actuator(runtime, args)
        if checkpoint:
            runtime['checkpoint_sha256'] = sha256(checkpoint)
        install_diagnostics(args, config)
        run_missions(args, cfg, config, None, runtime, scenario)
        print('NAVRL_RUN_COMPLETE', flush=True)
        if args.headless and args.shutdown_mode == 'fast':
            app.close(skip_cleanup=True)
        else:
            app.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
