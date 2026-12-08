"""Bounded smoke tests and paired warehouse evaluations."""
import argparse
import hashlib
import importlib
import importlib.util
from importlib import metadata
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTUATOR_SOURCE_COMMIT = '6b761c76c7950a7a19c227b30ba35e8e8222a4f1'
ACTUATOR_SOURCE_SHA256 = 'a784f9c0d19fdb324eb8d462da5110df259987064692145636cc4187d6c47c51'


def isaacsim_version():
    try:
        return metadata.version('isaacsim')
    except metadata.PackageNotFoundError:
        try:
            from isaacsim.core.version import get_version

            core, prerelease, *_, build_tag = get_version()
            if not core:
                return 'unknown'
            return core + (f'-{prerelease}' if prerelease else '') + (f'+{build_tag}' if build_tag else '')
        except (ImportError, OSError, ValueError) as exc:
            print(f'Isaac Sim Kit version unavailable: {exc}', file=sys.stderr, flush=True)
            return 'unknown'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'smoke', 'eval'])
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--headless', dest='gui', action='store_false')
    parser.add_argument('--method', default='reactive_dwa')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--scenario-bank', type=Path)
    parser.add_argument('--override', action='append', default=[])
    parser.add_argument('--shutdown-mode', choices=['default', 'graceful', 'fast'], default='default')
    args = parser.parse_args()
    import torch
    import torchrl
    import tensordict
    from omegaconf import OmegaConf
    from isaacsim import SimulationApp

    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_name()
    assert (torch.arange(7, device='cuda').square().sum().item() == 91)
    print(f'CUDA PASS {gpu} torch={torch.__version__} CUDA={torch.version.cuda}', flush=True)
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT/'benchmark/config'), version_base=None):
        config = compose(config_name='benchmark')
    OmegaConf.set_struct(config, True)
    OmegaConf.set_struct(config.method, False)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.override))
    if config.protocol not in ('canonical', 'historical'):
        parser.error('invalid protocol')
    sensor = config.sensor
    if list(sensor.horizontal) != [-80, 80, 10] or list(sensor.vertical) != [-10, 0, 10, 20] or sensor.slots != 5 or not math.isfinite(sensor.max_range) or sensor.max_range <= 0:
        parser.error('invalid benchmark sensor dimensions or range')
    if sensor.condition not in ('opaque', 'transparent_dynamic') or (config.protocol == 'historical' and sensor.condition != 'opaque'):
        parser.error('invalid sensing condition for this protocol')
    if args.method == 'peek_dwa' and not config.information.map_prior:
        parser.error('peek_dwa requires information.map_prior=true')
    if args.mode == 'eval' and args.output_dir is None:
        parser.error('eval requires a fresh --output-dir')
    if args.method == 'ppo' and args.checkpoint is None:
        parser.error('ppo requires --checkpoint')
    bank = json.loads(args.scenario_bank.read_text()) if args.scenario_bank else None
    positive = (config.simulation.frequency, config.simulation.historical_dt,
                config.limits.horizontal, config.limits.vertical, config.evaluation.tolerance)
    if not all(math.isfinite(value) and value > 0 for value in positive):
        parser.error('simulation timing, command limits, and goal tolerance must be finite and positive')
    if config.evaluation.steps < 1 or (bank is not None and not bank) or not config.evaluation.seeds:
        parser.error('evaluation requires a positive step cap and nonempty seeds')
    if args.output_dir and args.output_dir.resolve().is_relative_to(ROOT):
        parser.error('choose an output directory outside the repository')
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(config, args.output_dir/'benchmark.yaml', resolve=True)
    launch = {'headless': not args.gui, 'width': 960, 'height': 720}
    if args.shutdown_mode != 'default':
        launch['fast_shutdown'] = args.shutdown_mode == 'fast'
    app = SimulationApp(launch)
    try:
        import isaaclab
        import warp
        runtime = dict(gpu=gpu, python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                       torchrl=torchrl.__version__, tensordict=tensordict.__version__,
                       warp=warp.__version__, warp_path=warp.__file__, isaaclab=isaaclab.__version__, isaaclab_path=isaaclab.__file__,
                       isaacsim=isaacsim_version(), shutdown_mode=args.shutdown_mode)
        print(json.dumps(runtime), flush=True)
        if args.mode != 'check':
            run(args, config, bank, runtime)
        print("NAVRL_RUN_COMPLETE", flush=True)
        app.close()
        print("NAVRL_KIT_CLOSED", flush=True)
    except BaseException:
        import os
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def run(args, config, bank, runtime):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.envs.transforms import TransformedEnv, Compose
    from torchrl.envs.utils import set_exploration_type, ExplorationType
    from omni_drones.controllers import LeePositionController
    from omni_drones.robots.drone import multirotor
    from omni_drones.utils.torchrl.transforms import VelController
    import layout
    from sensor import legacy_depth

    layout.configure(config)
    utils_path = ROOT/'isaac-training/training/scripts/utils.py'
    spec = importlib.util.spec_from_file_location('utils', utils_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['utils'] = module
    spec.loader.exec_module(module)
    from warehouse_env import WarehouseEnv
    from controllers import RuleController, limit_velocity

    with initialize_config_dir(config_dir=str(ROOT/'isaac-training/training/cfg'), version_base=None):
        cfg = compose(config_name='train')
    OmegaConf.set_struct(cfg, False)
    cfg.benchmark = config
    cfg.headless = not args.gui
    cfg.warehouse_training = False
    cfg.env.num_envs = 1
    cfg.env.max_episode_length = config.evaluation.steps
    cfg.algo.feature_extractor.dyn_obs_num = config.sensor.slots
    cfg.algo.actor.action_limit = 1.2
    cfg.sensor.lidar_range = config.sensor.max_range
    cfg.sim.dt = 1/config.simulation.frequency if config.protocol == 'canonical' else config.simulation.historical_dt
    cfg.viewer.eye = [-11., -12., 12.]
    cfg.viewer.lookat = [0., 0., 0.]
    env = WarehouseEnv(cfg)
    wrapped = TransformedEnv(env, Compose(VelController(LeePositionController(9.81, env.drone.params).to(cfg.device), yaw_control=False)))
    wrapped.eval()
    env.eval()
    wrapped.set_seed(0)
    canonical = config.protocol == 'canonical'
    runtime.update(physics_dt=env.dt, requested_dt=cfg.sim.dt, method=args.method,
                   protocol=config.protocol, information=OmegaConf.to_container(config.information),
                   sensing=config.sensor.condition, ideal_dynamic_slots=True,
                   zero_shot_transfer=canonical and args.method == 'ppo',
                   standard_settings=canonical and config.sensor.condition == 'opaque'
                   and not any(not override.startswith('method.') for override in args.override)
                   and args.scenario_bank is None and abs(env.dt-cfg.sim.dt) < 1e-6)
    actuator_sha256 = hashlib.sha256(Path(multirotor.__file__).read_bytes()).hexdigest()
    runtime.update(actuator_source_sha256=actuator_sha256,
                   actuator_source_commit=ACTUATOR_SOURCE_COMMIT if actuator_sha256 == ACTUATOR_SOURCE_SHA256 else None)
    if args.checkpoint:
        runtime['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.output_dir:
        OmegaConf.save(cfg, args.output_dir/'resolved.yaml', resolve=True)
        (args.output_dir/'runtime.json').write_text(json.dumps(runtime, indent=2))
    policy = None
    factory = None
    if args.method == 'ppo':
        from reference_ppo import PPO
        observation = wrapped.observation_spec.clone()
        if canonical:
            lidar = observation['agents','observation','lidar']
            from torchrl.data import UnboundedContinuousTensorSpec
            observation['agents','observation','lidar'] = UnboundedContinuousTensorSpec(
                (*lidar.shape[:-2], 36, 4), device=cfg.device)
        policy = PPO(cfg.algo, observation, wrapped.action_spec, cfg.device)
        policy.load_state_dict(torch.load(args.checkpoint, map_location=cfg.device, weights_only=True), strict=True)
    elif ':' in args.method:
        if not canonical:
            raise ValueError('custom controllers require canonical observations')
        name, factory_name = args.method.split(':', 1)
        sys.path.insert(0, str(ROOT))
        factory = getattr(importlib.import_module(name), factory_name)
    elif args.method not in ('direct', 'reactive_dwa', 'slow_dwa', 'peek_dwa'):
        raise ValueError(f'unknown method {args.method}')

    entries = bank if bank is not None else [{'seed': seed} for seed in config.evaluation.seeds]
    if args.mode == 'smoke':
        entries = entries[:1]
    results, replay = [], []
    for episode in entries:
        if 'phase' in episode:
            if not all(len(episode[key]) == config.sensor.slots for key in ('phase', 'frequencies')):
                raise ValueError('scenario bank row must supply phase and frequency for every box')
            env.replay_motion(episode['phase'], episode['frequencies'])
        else:
            env.set_scenario(episode['seed'])
        replay.append(dict(seed=episode['seed'], phase=env.phase.tolist(), frequencies=env.frequencies.tolist(),
                           initial_obstacles=env.dyn_obs_state[:, :3].tolist()))
        td = wrapped.reset()
        initial = torch.tensor([*layout.START, 1., 0., 0., 0., *([0.] * 6)], device=cfg.device)
        if not torch.allclose(env.root_state[0,0,:13], initial, atol=2e-4):
            raise RuntimeError('warehouse reset did not reproduce the required pose and velocity')
        custom = factory(OmegaConf.to_container(config.method)) if factory else None
        rule = RuleController(args.method, cfg.device) if not custom and not policy else None
        if custom:
            map_prior = layout.SHELVES if config.information.map_prior else None
            custom.reset(seed=episode['seed'], map_prior=map_prior)
        static_clearance = float(env.warehouse_metrics['static_clearance'].item())
        dynamic_clearance = float(env.warehouse_metrics['dynamic_clearance'].item())
        cap = min(64, config.evaluation.steps) if args.mode == 'smoke' else config.evaluation.steps
        with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
            for step in range(1, cap+1):
                if policy:
                    inputs = td.clone()
                    if canonical:
                        inputs['agents','observation','lidar'] = legacy_depth(env.readings[0][:, None], config.sensor.max_range, config.sensor)
                    action = policy(inputs)['agents','action']
                elif custom:
                    depth, hit, rows, valid = (value[0].clone() for value in env.readings)
                    action = custom(dict(depth=depth, hit=hit, dynamic=rows, dynamic_valid=valid,
                                         ego=td['info','drone_state'][0,0].clone(),
                                         goal=torch.tensor(layout.GOAL, device=cfg.device)))
                else:
                    action = rule(td, env.lidar._ray_directions_w)
                action = torch.as_tensor(action, device=cfg.device, dtype=torch.float32).reshape(1, 3)
                if not action.isfinite().all():
                    raise ValueError('controller returned nonfinite action')
                if canonical:
                    action = limit_velocity(action, config.limits.horizontal, config.limits.vertical)
                td['agents','action'] = action
                td = wrapped.step(td)['next']
                m = env.warehouse_metrics
                static_clearance = min(static_clearance, m['static_clearance'].item())
                dynamic_clearance = min(dynamic_clearance, m['dynamic_clearance'].item())
                if td['done'].any():
                    break
        keys = ('success','collision','timeout','shelf_collision','moving_collision','boundary_failure','path_length')
        row = {key: m[key].item() for key in keys}
        row.update(seed=episode['seed'], steps=step, duration_s=step*env.dt,
                   minimum_static_clearance_m=static_clearance, minimum_dynamic_clearance_m=dynamic_clearance)
        if args.mode == 'eval':
            assert sum(row[key] for key in ('success','collision','timeout')) == 1
        results.append(row)
        print(json.dumps(row), flush=True)
        if args.output_dir:
            (args.output_dir/'episodes.json').write_text(json.dumps(results, indent=2))
            (args.output_dir/'scenario_bank.json').write_text(json.dumps(replay, indent=2))
    if args.output_dir and args.mode == 'eval':
        successes = [row for row in results if row['success']]
        summary = {f'{key}_rate': sum(row[key] for row in results)/len(results)
                   for key in ('success','collision','timeout')}
        summary['successful_episodes'] = len(successes)
        for key in ('duration_s','path_length'):
            summary[f'mean_success_{key}'] = sum(row[key] for row in successes)/len(successes) if successes else None
        (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
