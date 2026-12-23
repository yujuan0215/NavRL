"""Bounded initialization and opt-in mission evaluation in Isaac Sim."""

from dataclasses import asdict
import importlib
import json
import math
import sys

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from torchrl.envs.utils import set_exploration_type, ExplorationType

from controllers import limit_velocity
from mission import count_at_base, minimum_separation, stations_for
from navigation import MissionView, WaypointFollower, ppo_inputs
from planner import GlobalPlanner
from sensor import angle_axes
from sensor_config import DYNAMIC_SLOTS


def _factory(specification, config):
    module, factory = specification.split(':', 1)
    return getattr(importlib.import_module(module), factory)(OmegaConf.to_container(config))


def _ppo(config, checkpoint, device):
    from reference_ppo import PPO, load_checkpoint
    from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

    def continuous(*dims):
        return UnboundedContinuousTensorSpec(dims, device=device)

    features = CompositeSpec(state=continuous(8), lidar=continuous(1, 36, 4),
                             direction=continuous(1, 3), dynamic_obstacle=continuous(1, DYNAMIC_SLOTS, 10))
    obs_spec = CompositeSpec(agents=CompositeSpec(observation=features)).expand(1)
    action_spec = CompositeSpec(agents=CompositeSpec(action=continuous(3))).expand(1)
    policy = PPO(config.algo, obs_spec, action_spec, device)
    load_checkpoint(policy, checkpoint, device)
    return policy


def _save(directory, name, value):
    if directory is not None:
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _reset_episode(env, episode):
    if 'phase' in episode:
        env.replay_motion(episode['phase'], episode['frequencies'])
    else:
        env.set_scenario(episode['seed'])
    td = env.reset()
    ego = td['agents', 'observation', 'ego'][0]
    identity = ego.new_tensor([1., 0., 0., 0., *([0.] * 6)]).expand_as(ego[:, 3:])
    if (not torch.allclose(ego[:, :3], ego.new_tensor(env.scenario.bases), atol=2e-4)
            or not torch.allclose(ego[:, 3:], identity, atol=2e-4)):
        raise RuntimeError('mission reset did not reproduce the required bases and initial states')
    return td


def _step(env, flight, ego, velocities, target_yaw=None):
    if target_yaw is None:
        motors = flight(ego, target_vel=velocities)
    else:
        motors = flight(ego, target_vel=velocities, target_yaw=target_yaw)
    return env.step(TensorDict({'agents': {'action': motors}}, env.batch_size))['next']


def _verify_peer_contact(env, flight, td):
    """One clean step, then a rotor-to-rotor overlap within the open left aisle."""
    ego = td['agents', 'observation', 'ego']
    zero = torch.zeros_like(ego[..., :3])
    _step(env, flight, ego, zero)
    if env.safety.failed:
        raise RuntimeError('unexpected safety failure from the separated bases in the contact check')
    positions = env.root_state[..., :3].clone()
    attitudes = torch.zeros_like(env.root_state[..., 3:7])
    attitudes[..., 0] = 1
    positions[0, 1] = positions[0, 0] + positions.new_tensor((0.46, 0., 0.))
    env.drone.set_world_poses(positions, attitudes)
    env.drone.set_velocities(env.init_vels)
    env.previous_pose = positions[0].clone()
    ego = env.drone.get_state(env_frame=False)[..., :13]
    td = _step(env, flight, ego, zero)
    if not env.safety.uav_to_uav_collision or not td['terminated'].item():
        raise RuntimeError('authored Hummingbird rotor contact was not reported as a terminal collision')
    print('NAVRL_PEER_CONTACT_PASS', flush=True)


def _controller_action(controller, policy, sensor, observation):
    if policy is not None:
        return policy(ppo_inputs(observation, sensor))['agents', 'action'].reshape(3)
    return controller(observation)


def _episode(args, config, env, flight_controller, policy, episode, td, *, axes=None):
    scenario = env.scenario
    controllers = [_factory(args.method, config.method) for _ in scenario.bases] if policy is None else []
    allocators = [_factory(args.allocator, config.method) for _ in scenario.bases] if args.allocator else []
    map_prior = scenario.nominal_map if config.information.map_prior else None
    for controller in (*controllers, *allocators):
        controller.reset(seed=episode['seed'], map_prior=map_prior)

    planner = GlobalPlanner(scenario.nominal_map)
    routes = [WaypointFollower(planner) for _ in scenario.bases]
    positions = env.previous_pose.tolist()
    separation = minimum_separation(positions)
    step = 0
    while not bool(td['done'].item()) and (args.mode != 'smoke' or step < 64):
        actions = []
        yaw_targets = []
        readings = td['agents', 'observation'][0]
        stations = env.mission.stations if env.mission else stations_for(scenario)
        all_complete = all(s.completed for s in stations)
        station_positions = {station.station_id: station.position for station in stations}
        for i, base in enumerate(scenario.bases):
            obs = {key: value[i].clone() for key, value in readings.items()}
            target_yaw = None
            if axes:
                obs.update({key: axis.clone() for key, axis in axes.items()})
            if all_complete and scenario.return_to_base:
                destination = base
            elif allocators:
                selection = allocators[i](MissionView(i + 1, base, stations),
                                          {key: value.clone() for key, value in obs.items()})
                if isinstance(selection, dict):
                    if selection != {'action': 'return_to_base'}:
                        raise ValueError(f'allocator returned an unknown command {selection!r}')
                    destination = base
                elif selection is not None and selection not in station_positions:
                    raise ValueError(f'allocator returned an unknown station ID {selection!r}')
                else:
                    destination = station_positions.get(selection)
            else:
                destination = stations[0].position if len(stations) == len(scenario.bases) == 1 else None
            if destination is None:
                action = obs['ego'].new_zeros(3)
            else:
                obs['goal'] = obs['ego'].new_tensor(routes[i].goal(positions[i], destination))
                controller = controllers[i] if controllers else None
                result = _controller_action(controller, policy, config.sensor, obs)
                if isinstance(result, dict):
                    if set(result) != {'velocity', 'target_yaw'}:
                        raise ValueError('yaw-capable controller must return velocity and target_yaw')
                    target_yaw = torch.as_tensor(result['target_yaw'], device=env.device, dtype=torch.float32)
                    if target_yaw.numel() != 1 or not target_yaw.isfinite().all():
                        raise ValueError('local controller must return a finite scalar heading in radians')
                    result = result['velocity']
                action = torch.as_tensor(result, device=env.device, dtype=torch.float32)
                if action.numel() != 3 or not action.isfinite().all():
                    raise ValueError('local controller must return three finite velocity components')
                action = action.reshape(3)
            actions.append(action)
            yaw_targets.append(target_yaw)
        velocities = limit_velocity(torch.stack(actions), config.limits.horizontal, config.limits.vertical)
        if any(target is not None for target in yaw_targets):
            # An idle UAV, or a controller with the velocity-only interface,
            # keeps its measured heading while other UAVs steer independently.
            w, x, y, z = readings['ego'][:, 3:7].unbind(-1)
            targets = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
            for i, target in enumerate(yaw_targets):
                if target is not None:
                    targets[i] = target.reshape(())
            td = _step(env, flight_controller, readings['ego'][None], velocities[None],
                       target_yaw=targets[None, :, None])
        else:
            td = _step(env, flight_controller, readings['ego'][None], velocities[None])
        positions = env.previous_pose.tolist()
        if separation is not None:
            separation = min(separation, minimum_separation(positions))
        step += 1

    completed = sum(s.completed for s in env.mission.stations) if env.mission else None
    return dict(seed=episode['seed'], steps=step, duration_s=step * env.dt,
                mission_success=env.mission.success if env.mission else None,
                timeout=bool(td['truncated'].item()), **asdict(env.safety),
                completed_stations=completed, uavs_at_base=count_at_base(positions, scenario.bases),
                minimum_inter_uav_separation_m=separation,
                path_length_by_uav_m=env.path_m.tolist(),
                episode_complete=bool(td['done'].item()))


def run_missions(args, cfg, config, bank, runtime, scenario):
    # Imported after Kit and the reference layout and utility modules are set up.
    from omni_drones.controllers import LeePositionController
    from shared_env import SharedEnv

    cfg.env.max_episode_length = math.ceil(scenario.max_episode_time_s * config.simulation.frequency)
    env = SharedEnv(cfg, scenario)
    env.eval()
    env.set_seed(0)
    runtime.update(physics_dt=env.dt, requested_dt=cfg.sim.dt, profile=args.scenario,
                   method=args.method, allocator=args.allocator, protocol='canonical',
                   sensing='opaque', ideal_dynamic_slots=True, standard_settings=False,
                   zero_shot_transfer=args.method == 'ppo', mission_evaluation_available=env.mission is not None)
    if args.output_dir:
        OmegaConf.save(cfg, args.output_dir / 'resolved.yaml', resolve=True)
        _save(args.output_dir, 'runtime.json', runtime)
        _save(args.output_dir, 'placements.json', asdict(scenario))

    entries = bank if bank is not None else [{'seed': seed} for seed in config.evaluation.seeds]
    if args.mode in ('smoke', 'init'):
        entries = entries[:1]
    results, replay = [], []
    sys.path.insert(0, str(args.repo_root))
    policy = _ppo(cfg, args.checkpoint, env.device) if args.method == 'ppo' and args.mode != 'init' else None
    flight = LeePositionController(9.81, env.drone.params).to(env.device)
    axes = None
    if args.config != 'benchmark':
        azimuth, elevation = angle_axes(config.sensor, env.device)
        axes = dict(azimuth_deg=azimuth, elevation_deg=elevation)
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        for episode in entries:
            td = _reset_episode(env, episode)
            replay.append(dict(seed=episode['seed'], phase=env.phase.tolist(), frequencies=env.frequencies.tolist(),
                               initial_obstacles=env.dyn_obs_state[:, :3].tolist()))
            _save(args.output_dir, 'scenario_bank.json', replay)
            if args.mode == 'init':
                print(json.dumps(dict(initialized=True, layout=scenario.layout, controlled=env.drone.n,
                                      scripted=len(env.dyn_obs_list), stations=len(scenario.stations),
                                      dt_s=env.dt, peer_contact_views_initialized=env.peer_contacts is not None),
                                 allow_nan=False), flush=True)
                if args.verify_peer_contact:
                    _verify_peer_contact(env, flight, td)
                continue
            row = _episode(args, config, env, flight, policy, episode, td, axes=axes)
            results.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            _save(args.output_dir, 'episodes.json', results)
    if args.mode == 'eval':
        keys = ('mission_success', 'timeout', 'static_obstacle_collision',
                'scripted_dynamic_obstacle_collision', 'uav_to_uav_collision', 'out_of_bounds')
        _save(args.output_dir, 'summary.json',
              {f'{key}_rate': sum(row[key] for row in results) / len(results) for key in keys})
