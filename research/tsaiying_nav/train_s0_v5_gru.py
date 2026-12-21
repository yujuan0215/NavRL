"""v2 (after the yujuan x tsaiying review): per-environment scripted UAVs drawn at episode start (no mid-episode
jumps), per-step terms rescaled for 62 Hz (--step-scale), timeout penalty, gamma 0.9983, more environments.

Train the tsaiying NavRL PPO on S0 (open layout, five scripted UAVs, no shelves) with the shared dynamics.

Run inside the verified Isaac Sim 5.1 container through train_s0.sh. Differences from junction_ppo/run.py:
* Scene: shared WarehouseEnv with the open layout and the five canonical scripted UAVs (same as
  `--scenario open_single --override scenario.num_scripted_obstacles=5`); goal S01 (6.5, 0, 1.2).
* Yaw is locked: the heading command is forced to 0, which is what the shared XYZ interface can express
  (Lee holds the initial +x heading). The checkpoint keeps its 3-d action layout, so it loads in the adapter.
* The motion timing (phase U[0, 2 pi), frequency x U[0.8, 1.2)) is drawn per environment at every episode start.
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
parser.add_argument('--envs', type=int, default=64)
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--snapshot-every', type=int, default=100_000, help='frames between numbered copies')
parser.add_argument('--yaw', choices=('lock', 'free'), default='lock')
parser.add_argument('--active', default='0,1,2,3,4', help='scripted UAV indices that fly; the others are parked at y=100')
parser.add_argument('--lr', type=float, default=None, help='override feature-extractor/actor/critic learning rate')
parser.add_argument('--entropy', type=float, default=None, help='override the entropy loss coefficient')
parser.add_argument('--lr-final', type=float, default=1.0, help='final lr as a fraction of --lr (linear decay)')
parser.add_argument('--step-scale', type=float, default=6., help='per-step shaping terms are divided by this (62 Hz -> ~10 Hz design)')
parser.add_argument('--gamma', type=float, default=0.9983)
parser.add_argument('--timeout-penalty', type=float, default=10.)
parser.add_argument('--gru', action='store_true', help='residual GRU memory between the shared feature MLP and the actor / critic')
parser.add_argument('--p-conflict', type=float, default=0., help='fraction of episodes whose fast crossing UAV (0 or 1) reaches y=0 as the drone arrives')
parser.add_argument('--p-blocker', type=float, default=0., help='fraction of episodes with the central UAV parked on the route')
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

    from sensor import _box_intersections

    class OpenS0(warehouse.WarehouseEnv):
        """Open layout; every environment owns its five scripted UAVs (phase / frequency drawn at episode start)."""
        _motion_ready = False

        def _scene_layout(self):
            return 'open'

        def _terrain_shelves(self):
            return ()

        def _scripted_count(self):
            return 5

        def __init__(self, cfg):
            super().__init__(cfg)
            self.navigation_command = torch.zeros(self.num_envs, 3, device=self.device)
            self.previous_navigation_command = torch.zeros_like(self.navigation_command)

        def _ensure_motion(self):
            if self._motion_ready:
                return
            N, K, dev = self.num_envs, 5, self.device
            scenario = benchmark.scenario
            self.m_center = torch.tensor([list(r) for r in scenario.center], device=dev, dtype=torch.float32)
            self.m_amp = torch.tensor([list(r) for r in scenario.amplitude], device=dev, dtype=torch.float32)
            self.m_base = torch.tensor(list(scenario.frequency), device=dev, dtype=torch.float32)
            self.rng = torch.Generator(device=dev).manual_seed(args.seed + 12345)
            self.env_phase = torch.zeros(N, K, device=dev)
            self.env_freq = self.m_base.expand(N, K).clone()
            self.env_step = torch.zeros(N, device=dev)
            self.env_center = self.m_center.expand(N, K, 3).clone()
            self.env_amp = self.m_amp.expand(N, K, 3).clone()
            self.env_pos = torch.zeros(N, K, 3, device=dev)
            self.env_vel = torch.zeros(N, K, 3, device=dev)
            self.env_prev = torch.zeros(N, K, 3, device=dev)
            self._motion_ready = True

        def _update_env_motion(self):
            t = (self.env_step * self.dt)[:, None]
            angle = self.env_phase + self.env_freq * t
            self.env_pos = self.env_center + self.env_amp * angle.sin()[..., None]
            self.env_vel = self.env_amp * (self.env_freq * angle.cos())[..., None]

        def _mirror_visual(self):
            self.dyn_obs_state[:, :3] = self.env_pos[0]   # decoration only; physics checks use env_pos
            self.dyn_obs_vel[:] = self.env_vel[0]
            self.write_motion()

        def move_dynamic_obstacle(self):
            self._ensure_motion()
            self.env_prev = self.env_pos.clone()
            self.env_step += 1
            self._update_env_motion()
            self._mirror_visual()

        def _reset_idx(self, env_ids):
            self._ensure_motion()
            super()._reset_idx(env_ids)
            E, dev = len(env_ids), self.device
            pos = torch.tensor(warehouse.START, device=dev).expand(E, 1, 3).clone()
            pos[:, 0, 0] = -6.5 + 11.5 * torch.rand(E, device=dev, generator=self.rng)
            pos[:, 0, 1] = .2 * (torch.rand(E, device=dev, generator=self.rng) - .5)
            phase = torch.rand(E, 5, generator=self.rng, device=dev) * 2 * math.pi
            freq = self.m_base * (.8 + .4 * torch.rand(E, 5, generator=self.rng, device=dev))
            center = self.m_center.expand(E, 5, 3).clone()
            amp = self.m_amp.expand(E, 5, 3).clone()
            draw = torch.rand(E, device=dev, generator=self.rng)
            # hard case 1: a fast crossing UAV is at y = 0 when the drone (~1 m/s) reaches its lane
            conflict = draw < args.p_conflict
            lane = (torch.rand(E, device=dev, generator=self.rng) < .5).long()      # UAV 0 (x=-2) or 1 (x=+2)
            lane_x = self.m_center[lane, 0]
            arrive = ((lane_x - pos[:, 0, 0]) / 1.0).clamp_min(0.)
            jitter = (torch.rand(E, device=dev, generator=self.rng) - .5) * 1.2        # rad
            crossing_phase = -freq.gather(1, lane[:, None])[:, 0] * arrive + jitter
            rows = conflict.nonzero().flatten()
            phase[rows, lane[rows]] = crossing_phase[rows] % (2 * math.pi)
            # hard case 2: the central UAV is parked on the route 2.5-4.5 m ahead (a visible, motionless obstacle)
            blocker = (draw >= args.p_conflict) & (draw < args.p_conflict + args.p_blocker)
            ahead = (pos[:, 0, 0] + 2.5 + 2. * torch.rand(E, device=dev, generator=self.rng)).clamp_max(4.5)
            rows = blocker.nonzero().flatten()
            center[rows, 2, 0] = ahead[rows]
            center[rows, 2, 1] = .1 + .3 * (torch.rand(len(rows), device=dev, generator=self.rng) - .5)
            amp[rows, 2] = 0.
            self.env_center[env_ids], self.env_amp[env_ids] = center, amp
            self.env_phase[env_ids], self.env_freq[env_ids] = phase, freq
            self.env_step[env_ids] = 0.
            self._update_env_motion()
            self.env_prev[env_ids] = self.env_pos[env_ids]
            near = (pos[:, 0, None, :] - self.env_pos[env_ids]).norm(dim=-1).amin(-1) < .8
            pos[near, 0, 0] = -6.5
            quat = torch.zeros(E, 1, 4, device=dev); quat[..., 0] = 1.
            self.drone.set_world_poses(pos, quat, env_ids)
            self.target_dir[env_ids] = self.target_pos[env_ids] - pos
            self.prev_position[env_ids] = pos[:, 0]
            self.prev_distance[env_ids] = (self.target_pos[env_ids, 0] - pos[:, 0]).norm(dim=-1, keepdim=True)
            self.navigation_command[env_ids] = 0.
            self.previous_navigation_command[env_ids] = 0.

        def _compute_state_and_obs(self):
            self._ensure_motion()
            previous_distance = self.prev_distance
            previous_return = self.stats['return'].clone()
            prior_return = previous_return
            td = super(warehouse.WarehouseEnv, self)._compute_state_and_obs()
            obs = dict(td['agents', 'observation'])
            sensor = benchmark.sensor
            origin = self.lidar.data.pos_w
            static = (self.lidar.data.ray_hits_w - origin[:, None]).norm(dim=-1)
            pos_o, vel_o = self.env_pos, self.env_vel
            width = warehouse.OBSTACLE_WIDTH
            distances = _box_intersections(pos_o[:, None] - origin[:, None, None],
                                           self.lidar._ray_directions_w[:, :, None], width)
            dynamic, index = distances.min(-1)
            depth = static.minimum(dynamic)
            hit = depth <= sensor.max_range
            seen = (dynamic <= sensor.max_range) & ((dynamic < static) | (sensor.condition == 'transparent_dynamic'))
            wins = torch.arange(5, device=self.device) == index[..., None]
            distance_k = torch.where(wins & seen[..., None], dynamic[..., None], torch.inf).amin(1)
            order = distance_k.argsort(stable=True)[:, :5]
            ranked = distance_k.gather(1, order)
            valid = ranked.isfinite()
            gather = order[..., None].expand(-1, -1, 3)
            rows = torch.cat((pos_o.gather(1, gather) - origin[:, None], vel_o.gather(1, gather),
                              torch.full_like(pos_o, width), ranked[..., None]), -1)
            rows = torch.where(valid[..., None], rows, 0.)
            depth = depth.clamp_max(sensor.max_range).reshape(self.num_envs, *self.lidar_resolution)
            hit = hit.reshape_as(depth)
            self.readings = (depth, hit, rows, valid)
            self.active_probe_visibility = {'visible': valid}
            obs['lidar'] = self.lidar_range - depth[:, None]
            rg = warehouse.vec_to_new_frame(rows[..., :3], self.target_dir)
            velocity = warehouse.vec_to_new_frame(rows[..., 3:6], self.target_dir)
            value = torch.cat((rg / rg.norm(dim=-1, keepdim=True).clamp_min(1e-6),
                               rg[..., :2].norm(dim=-1, keepdim=True), rg[..., 2:3], velocity,
                               rows[..., 6:7] / self.dyn_obs_width_res - 1, rows[..., 8:9]), -1)
            obs['dynamic_obstacle'] = torch.where(valid[..., None], value, 0.)[:, None]
            # ---- policy inputs in the junction/adapter layout
            obs['lidar'] = legacy_depth(depth[:, None], sensor.max_range, sensor)
            q = self.root_state[:, 0, 3:7]
            yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
            obs['state'] = torch.cat((obs['state'], torch.stack((yaw.cos(), yaw.sin()), -1)), -1)
            td['agents', 'observation'] = obs
            # ---- truth for reward / termination only
            pos = self.root_state[:, 0, :3]
            start = self.prev_position[:, None] - self.env_prev
            end = pos[:, None] - pos_o
            extent = width / 2 + warehouse.DRONE_RADIUS
            moving_hit = warehouse.segment_box(start, end, torch.full_like(start, -extent),
                                               torch.full_like(start, extent)).any(-1, keepdim=True)
            bx, by, zmin, zmax = benchmark.scenario.bounds
            bounds = ((pos[:, 0].abs() > bx) | (pos[:, 1].abs() > by) | (pos[:, 2] < zmin) | (pos[:, 2] > zmax))[:, None]
            collision = moving_hit | bounds
            goal_distance = (self.target_pos[:, 0] - pos).norm(dim=-1, keepdim=True)
            success, timeout = warehouse.episode_outcomes(collision, goal_distance, benchmark.evaluation.tolerance,
                                                          self.progress_buf, self.max_episode_length)
            self.terminated = success | collision
            self.truncated = timeout
            self.path_length += (pos - self.prev_position).norm(dim=-1, keepdim=True)
            self.prev_distance = goal_distance.detach().clone()
            visible = valid
            # ---- reward (shared2d_ttc, per-step shaping divided by step_scale; timeout penalised)
            relative = (pos_o - self.root_state[:, 0, None, :3])[..., :2]
            gap = relative.norm(dim=-1) - (warehouse.DRONE_RADIUS + width / 2)
            time_cost = .03 / args.step_scale
            remaining = (self.max_episode_length - self.progress_buf).clamp_min(0).reshape(-1, 1)
            reward = previous_distance - goal_distance - time_cost
            reward += 10. * success.float()
            reward -= (10. + time_cost * remaining) * collision.float()
            reward -= args.timeout_penalty * timeout.float()
            reward -= .2 / args.step_scale * (1. - gap).relu().sum(-1, keepdim=True)
            command = self.navigation_command
            reward -= .01 / args.step_scale * command[:, 2:3].square()
            reward -= .01 / args.step_scale * (command - self.previous_navigation_command).square().sum(-1, keepdim=True)
            self.previous_navigation_command.copy_(command)
            relative_velocity = vel_o[..., :2] - self.root_state[:, 0, None, 7:9]
            approach = -(relative * relative_velocity).sum(-1)
            closest_time = approach / relative_velocity.square().sum(-1).clamp_min(1e-6)
            horizon = 1.5
            projected = relative + closest_time.clamp(0., horizon)[..., None] * relative_velocity
            clearance = projected.norm(dim=-1) - (warehouse.DRONE_RADIUS + width / 2)
            urgency = (1. - closest_time / horizon).clamp(0., 1.)
            proximity = (1. - clearance / .35).clamp(0., 1.)
            reward -= .15 / args.step_scale * (urgency * proximity * (visible & (approach > 0.))).amax(-1, keepdim=True)
            self.reward = reward
            self.stats['return'] = prior_return + reward
            self.stats['reach_goal'] = success.float()
            self.stats['collision'] = collision.float()
            self.stats['truncated'] = timeout.float()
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

    from tensordict import TensorDict
    from torchrl.envs.transforms import InitTracker
    import torch.nn as nn
    import torch.nn.functional as F

    class RecurrentPPO(ViewpointPPO):
        """Same network and losses as ViewpointPPO, plus  out = feature + W * GRU(feature, h)  with W = 0 at start, so a
        loaded feed-forward checkpoint starts as exactly the same policy. Sequences of 64 steps per environment, BPTT."""

        def __init__(self, *a, **k):
            self._rnn_ready = False
            super().__init__(*a, **k)
            width = 256
            self.gru = nn.GRUCell(width, width).to(self.device)
            self.mem_proj = nn.Linear(width, width).to(self.device)
            nn.init.zeros_(self.mem_proj.weight); nn.init.zeros_(self.mem_proj.bias)
            self.rnn_optim = torch.optim.Adam(list(self.gru.parameters()) + list(self.mem_proj.parameters()),
                                              lr=self.cfg.feature_extractor.learning_rate)
            self.h = None
            self._rnn_ready = True

        def __call__(self, td):
            self.feature_extractor(td)
            if self._rnn_ready:
                feat = td['_feature']
                if self.h is None or self.h.shape[0] != feat.shape[0]:
                    self.h = torch.zeros_like(feat)
                init = td.get('is_init', None)
                h_prev = self.h if init is None else self.h * (~init.reshape(-1, 1)).float()
                h_new = self.gru(feat, h_prev)
                td['_feature'] = feat + self.mem_proj(h_new)
                td['h_in'], td['h_out'] = h_prev.detach(), h_new.detach()
                self.h = h_new.detach()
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

        def _features(self, flat):
            self.feature_extractor(flat)
            return flat['_feature']

        def train(self, td):
            N, T = td.shape[:2]
            with torch.no_grad():
                nxt = torch.vmap(self.feature_extractor)(td['next'])
                nf = nxt['_feature'].reshape(N * T, -1)
                hn = self.gru(nf, td['h_out'].reshape(N * T, -1))
                out = nf + self.mem_proj(hn)
                next_values = self.critic(TensorDict({'_feature': out}, [N * T]))['state_value'].reshape(N, T, 1)
            rewards = td['next', 'agents', 'reward']
            dones = td['next', 'terminated']
            values = self.value_norm.denormalize(td['state_value'])
            next_values = self.value_norm.denormalize(next_values)
            adv, ret = self.gae(rewards, dones, values, next_values)
            adv = (adv - adv.mean()) / adv.std().clip(1e-7)
            self.value_norm.update(ret)
            ret = self.value_norm.normalize(ret)
            td.set('adv', adv); td.set('ret', ret)
            infos = []
            for _ in range(self.cfg.training_epoch_num):
                perm = torch.randperm(N, device=td.device)
                for idx in perm.chunk(self.cfg.num_minibatches):
                    infos.append(self._update_seq(td[idx]))
            infos = torch.stack(infos).to_tensordict().apply(torch.mean, batch_size=[])
            return {k: v.item() for k, v in infos.items()}

        def _update_seq(self, sub):
            n, T = sub.shape[:2]
            flat = sub.reshape(-1)
            f = self._features(flat).reshape(n, T, -1)
            init = sub['is_init'].reshape(n, T)
            h = sub['h_in'][:, 0]
            hs = []
            for t in range(T):
                if t > 0:
                    h = h * (~init[:, t]).float()[:, None]
                h = self.gru(f[:, t], h)
                hs.append(h)
            H = torch.stack(hs, 1)
            feat = (f + self.mem_proj(H)).reshape(n * T, -1)
            flat['_feature'] = feat
            dist = self.actor.get_dist(flat)
            log_probs = dist.log_prob(flat['agents', 'action_normalized'])
            entropy_loss = -self.cfg.entropy_loss_coefficient * torch.mean(dist.entropy())
            advantage = flat['adv']
            ratio = torch.exp(log_probs - flat['sample_log_prob']).unsqueeze(-1)
            clip = self.cfg.actor.clip_ratio
            actor_loss = -torch.mean(torch.min(advantage * ratio, advantage * ratio.clamp(1. - clip, 1. + clip))) * self.action_dim
            b_value, ret = flat['state_value'], flat['ret']
            value = self.critic(flat)['state_value']
            vclip = b_value + (value - b_value).clamp(-self.cfg.critic.clip_ratio, self.cfg.critic.clip_ratio)
            critic_loss = torch.max(self.critic_loss_fn(ret, vclip), self.critic_loss_fn(ret, value))
            loss = entropy_loss + actor_loss + critic_loss
            for o in (self.feature_extractor_optim, self.actor_optim, self.critic_optim, self.rnn_optim):
                o.zero_grad()
            loss.backward()
            ag = nn.utils.clip_grad.clip_grad_norm_(self.actor.parameters(), max_norm=5.)
            cg = nn.utils.clip_grad.clip_grad_norm_(self.critic.parameters(), max_norm=5.)
            nn.utils.clip_grad.clip_grad_norm_(list(self.gru.parameters()) + list(self.mem_proj.parameters()), max_norm=5.)
            for o in (self.feature_extractor_optim, self.actor_optim, self.critic_optim, self.rnn_optim):
                o.step()
            return TensorDict({'actor_loss': actor_loss, 'critic_loss': critic_loss, 'entropy': entropy_loss,
                               'actor_grad_norm': ag, 'critic_grad_norm': cg,
                               'explained_var': 1 - F.mse_loss(value, ret) / ret.var()}, [])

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
    transforms = ([InitTracker()] if args.gru else []) + [PlanarController(
        LeePositionController(9.81, env.drone.params).to(cfg.device), yaw_control=True)]
    wrapped = TransformedEnv(env, Compose(*transforms))
    wrapped.set_seed(args.seed)
    policy = (RecurrentPPO if args.gru else ViewpointPPO)(cfg.algo, wrapped.observation_spec, wrapped.action_spec, cfg.device)
    policy.gae = utils.GAE(args.gamma, 0.95)
    (args.out / 'config.yaml').write_text(OmegaConf.to_yaml(cfg))
    (args.out / 'args.json').write_text(json.dumps({k: str(v) for k, v in vars(args).items()}))
    if args.checkpoint is not None:
        missing = policy.load_state_dict(torch.load(args.checkpoint, map_location=cfg.device, weights_only=True), strict=not args.gru)
        print('LOAD', missing, flush=True)
    collector = SyncDataCollector(wrapped, policy=policy, frames_per_batch=args.envs * 64,
                                  total_frames=args.frames, device=cfg.device, return_same_td=True,
                                  exploration_type=ExplorationType.RANDOM)
    next_snapshot = args.snapshot_every
    history = []
    for i, batch in enumerate(collector):
        if args.lr is not None and args.lr_final != 1.0:
            lr = args.lr * (1. - (1. - args.lr_final) * min(1., collector._frames / args.frames))
            for optimizer in (policy.feature_extractor_optim, policy.actor_optim, policy.critic_optim, *([policy.rnn_optim] if args.gru else [])):
                for group in optimizer.param_groups:
                    group['lr'] = lr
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
