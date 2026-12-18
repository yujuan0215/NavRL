"""Train the tsaiying NavRL PPO on S0 (open layout, five scripted UAVs, no shelves) with the shared dynamics.

Run inside the verified Isaac Sim 5.1 container through train_s0.sh. Differences from junction_ppo/run.py:
* Scene: shared WarehouseEnv with the open layout and the five canonical scripted UAVs (same as
  `--scenario open_single --override scenario.num_scripted_obstacles=5`); goal S01 (6.5, 0, 1.2).
* Yaw is locked: the heading command is forced to 0, which is what the shared XYZ interface can express
  (Lee holds the initial +x heading). The checkpoint keeps its 3-d action layout, so it loads in the adapter.
* The motion timing is re-seeded every --reseed-every batches from a training seed range that excludes the
  evaluation seeds 10000-10011 and the dev seeds 20000-20047 (a fresh phase and frequency draw per seed).
* Reward: shared2d_ttc (unchanged from the junction runs). Observations: canonical opaque inputs only.
* Training starts follow the shared WarehouseEnv training-mode rule (x ~ U(-6.5, 5.0), y ~ +-0.1).

    python train_s0.py --out DIR --checkpoint INIT.pt --frames 1000000 --seed 1
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get('NAVRL_ROOT', Path(__file__).resolve().parents[2]))
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path, help='initial weights (read only)')
parser.add_argument('--frames', type=int, default=1_000_000)
parser.add_argument('--envs', type=int, default=16)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--reseed-every', type=int, default=4, help='collector batches between timing re-draws')
parser.add_argument('--snapshot-every', type=int, default=100_000, help='frames between numbered copies')
parser.add_argument('--yaw', choices=('lock', 'free'), default='lock')
parser.add_argument('--active', default='0,1,2,3,4', help='scripted UAV indices that fly; the others are parked at y=100')
parser.add_argument('--lr', type=float, default=None, help='override feature-extractor/actor/critic learning rate')
parser.add_argument('--entropy', type=float, default=None, help='override the entropy loss coefficient')
args = parser.parse_args()
if args.out.exists() and any(args.out.iterdir()):
    raise SystemExit(f'{args.out} is not empty')
args.out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / 'benchmark'), str(ROOT)]
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': True, 'width': 960, 'height': 720})


def bind(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.data import UnboundedContinuousTensorSpec
    from torchrl.envs.transforms import TransformedEnv, Compose
    from torchrl.envs.utils import ExplorationType
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    from omni_drones.utils.torchrl import SyncDataCollector

    utils = bind('utils', ROOT / 'isaac-training/training/scripts/utils.py')
    with initialize_config_dir(config_dir=str(ROOT / 'benchmark/config'), version_base=None):
        benchmark = compose(config_name='benchmark', overrides=['scenario=open_single',
                                                                'scenario.num_scripted_obstacles=5'])
    limits, timing = benchmark.limits, benchmark.simulation
    active = {int(k) for k in args.active.split(',')}
    for k, center in enumerate(benchmark.scenario.center):
        if k not in active:
            center[1] = 100.   # parked far outside sensing range and the flight bounds
    import layout
    layout.configure(benchmark)
    from sensor import legacy_depth
    import warehouse_env as warehouse
    from reference_ppo import PPO

    class OpenS0(warehouse.WarehouseEnv):
        def _scene_layout(self):
            return 'open'

        def _terrain_shelves(self):
            return ()

        def _scripted_count(self):
            return 5

        def __init__(self, cfg):
            super().__init__(cfg)
            # No shelves: a single far-away dummy box keeps the clearance/collision formulas well defined.
            self._lows = torch.tensor([[100., 100., 0.]], device=self.device)
            self._highs = torch.tensor([[101., 101., 1.]], device=self.device)
            self.navigation_command = torch.zeros(self.num_envs, 3, device=self.device)
            self.previous_navigation_command = torch.zeros_like(self.navigation_command)

        def _reset_idx(self, env_ids):
            super()._reset_idx(env_ids)
            self.navigation_command[env_ids] = 0.
            self.previous_navigation_command[env_ids] = 0.

        def _compute_state_and_obs(self):
            previous_distance = self.prev_distance
            previous_return = self.stats['return'].clone()
            td = super()._compute_state_and_obs()
            obs = td['agents', 'observation']
            obs['lidar'] = legacy_depth(self.readings[0][:, None], benchmark.sensor.max_range, benchmark.sensor)
            q = self.root_state[:, 0, 3:7]
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            obs['state'] = torch.cat((obs['state'], torch.stack((yaw.cos(), yaw.sin()), -1)), -1)
            _, _, slots, valid = self.readings
            positions = self.dyn_obs_state[None, :, :3] - self.root_state[:, 0, None, :3]
            visible = (((positions[:, :, None] - slots[:, None, :, :3]).norm(dim=-1) < 1e-4) & valid[:, None]).any(-1)
            self.warehouse_metrics['visible'] = visible
            metrics = self.warehouse_metrics
            relative = self.dyn_obs_state[None, :, :2] - self.root_state[:, 0, None, :2]
            distance = relative.norm(dim=-1)
            radius = warehouse.DRONE_RADIUS + warehouse.OBSTACLE_WIDTH / 2
            gap = distance - radius
            time_cost = .03
            remaining = (self.max_episode_length - self.progress_buf).clamp_min(0).reshape(-1, 1)
            reward = previous_distance - metrics['goal_distance'] - time_cost
            reward += 10. * metrics['success'].float()
            reward -= (10. + time_cost * remaining) * metrics['collision'].float()
            reward -= .2 * (1. - gap).relu().sum(-1, keepdim=True)
            command = self.navigation_command
            reward -= .01 * command[:, 2:3].square()
            reward -= .01 * (command - self.previous_navigation_command).square().sum(-1, keepdim=True)
            self.previous_navigation_command.copy_(command)
            relative_velocity = self.dyn_obs_vel[None, :, :2] - self.root_state[:, 0, None, 7:9]
            approach = -(relative * relative_velocity).sum(-1)
            closest_time = approach / relative_velocity.square().sum(-1).clamp_min(1e-6)
            horizon = 1.5
            projected = relative + closest_time.clamp(0., horizon)[..., None] * relative_velocity
            clearance = projected.norm(dim=-1) - radius
            urgency = (1. - closest_time / horizon).clamp(0., 1.)
            proximity = (1. - clearance / .35).clamp(0., 1.)
            reward -= .15 * (urgency * proximity * (metrics['visible'] & (approach > 0.))).amax(-1, keepdim=True)
            self.reward = reward
            self.stats['return'] = previous_return + reward
            td['stats'] = self.stats.clone()
            return td

        def _set_specs(self):
            super()._set_specs()
            self.observation_spec['agents', 'observation', 'lidar'] = UnboundedContinuousTensorSpec(
                (self.num_envs, 1, 36, 4), device=self.device)
            self.observation_spec['agents', 'observation', 'state'] = UnboundedContinuousTensorSpec(
                (self.num_envs, 10), device=self.device)

    class PlanarController(VelController):
        def transform_input_spec(self, input_spec):
            spec = super().transform_input_spec(input_spec)
            key = ('full_action_spec', *self.action_key)
            original = spec[key]
            spec[key] = UnboundedContinuousTensorSpec(original.shape[:-1] + (3,), device=original.device)
            return spec

        def _inv_call(self, td):
            action = td[self.action_key]
            if args.yaw == 'lock':
                action = torch.cat((action[..., :2], torch.zeros_like(action[..., 2:])), -1)
            altitude = td['info', 'drone_state'][..., 2].squeeze(-1)
            env.navigation_command.copy_(action.reshape(env.num_envs, 3) / action.new_tensor([1.2, .8, .5]))
            vertical = ((1.2 - altitude) * 1.5).unsqueeze(-1)
            xy = action[..., :2]
            xy = xy * (limits.horizontal / xy.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
            vertical = vertical.clamp(-limits.vertical, limits.vertical)
            td[self.action_key] = torch.cat((xy, vertical, action[..., 2:]), dim=-1)
            return super()._inv_call(td)

    class ViewpointPPO(PPO):
        def __call__(self, td):
            self.feature_extractor(td)
            self.actor(td)
            normalized = td['agents', 'action_normalized']
            td['sample_log_prob'] = self.actor.get_dist(td).log_prob(normalized)
            self.critic(td)
            action = 2 * normalized - 1
            velocity = torch.cat((action[..., :2] * action.new_tensor([1.2, .8]),
                                  torch.zeros_like(action[..., :1])), dim=-1)
            world = utils.vec_to_world(velocity, td['agents', 'observation', 'direction']).reshape_as(velocity)
            td['agents', 'action'] = torch.cat((world[..., :2], action[..., 2:] * .5), dim=-1)
            return td

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(ROOT / 'isaac-training/training/cfg'), version_base=None):
        cfg = compose(config_name='train')
    OmegaConf.set_struct(cfg, False)
    cfg.benchmark = benchmark
    cfg.headless = True
    cfg.warehouse_training = True
    cfg.env.scene = 'open'
    cfg.env.num_obstacles = 0
    cfg.sim.dt = 1 / timing.frequency
    cfg.env.num_envs = args.envs
    cfg.env.max_episode_length = benchmark.evaluation.steps
    cfg.env_dyn.num_obstacles = 5
    cfg.algo.feature_extractor.dyn_obs_num = 5
    cfg.algo.training_frame_num = 64
    cfg.algo.training_epoch_num = 4
    cfg.algo.num_minibatches = 4
    if args.lr is not None:
        for group in (cfg.algo.feature_extractor, cfg.algo.actor, cfg.algo.critic):
            group.learning_rate = args.lr
    if args.entropy is not None:
        cfg.algo.entropy_loss_coefficient = args.entropy
    cfg.sensor.lidar_range = benchmark.sensor.max_range
    cfg.viewer.eye = [-5., -10., 15.]
    cfg.viewer.lookat = [0., 0., 0.]
    cfg.viewer.resolution = [960, 720]
    env = OpenS0(cfg)
    wrapped = TransformedEnv(env, Compose(PlanarController(
        LeePositionController(9.81, env.drone.params).to(cfg.device), yaw_control=True)))
    wrapped.set_seed(args.seed)
    timing_seed_base = 700_000 + 1000 * args.seed
    env.set_scenario(timing_seed_base)
    policy = ViewpointPPO(cfg.algo, wrapped.observation_spec, wrapped.action_spec, cfg.device)
    (args.out / 'config.yaml').write_text(OmegaConf.to_yaml(cfg))
    if args.checkpoint is not None:
        policy.load_state_dict(torch.load(args.checkpoint, map_location=cfg.device, weights_only=True))
    collector = SyncDataCollector(wrapped, policy=policy, frames_per_batch=args.envs * 64,
                                  total_frames=args.frames, device=cfg.device, return_same_td=True,
                                  exploration_type=ExplorationType.RANDOM)
    next_snapshot = args.snapshot_every
    history = []
    for i, batch in enumerate(collector):
        if i and i % args.reseed_every == 0:
            env.set_scenario(timing_seed_base + i)
        losses = policy.train(batch)
        assert all(math.isfinite(v) for v in losses.values()), losses
        stats = batch['next', 'stats']
        done = batch['next', 'done'].reshape(-1)
        row = dict(frames=collector._frames, **losses)
        if done.any():
            row.update(episodes=int(done.sum()),
                       success=float(stats['reach_goal'].reshape(-1)[done].mean()),
                       collision=float(stats['collision'].reshape(-1)[done].mean()),
                       timeout=float(stats['truncated'].reshape(-1)[done].mean()),
                       episode_return=float(stats['return'].reshape(-1)[done].mean()))
        history.append(row)
        if i % 8 == 0 or collector._frames >= args.frames:
            print('TRAIN', json.dumps(row), flush=True)
            temporary = args.out / 'policy.tmp'
            torch.save(policy.state_dict(), temporary)
            temporary.replace(args.out / 'policy.pt')
        if collector._frames >= next_snapshot:
            torch.save(policy.state_dict(), args.out / f'policy_{collector._frames // 1000}k.pt')
            next_snapshot += args.snapshot_every
    (args.out / 'history.json').write_text(json.dumps(history))
    print('TRAIN_COMPLETE', collector._frames, flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
else:
    app.close()
