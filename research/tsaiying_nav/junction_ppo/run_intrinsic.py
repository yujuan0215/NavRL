"""Train/replay NavRL PPO with planar velocity and independent heading."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path('/workspace/warehouse-probe-20261129')
SHARED = Path('/workspace/shared-scene-settings-20261129/warehouse')
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('train', 'eval'))
parser.add_argument('--method', choices=('ppo','grpo','gr2po','a2c'), default='ppo')
parser.add_argument('--reward', choices=('original','safety','clearance','closing','shared2d','shared2d_ttc', 'shared2d_terminal', 'shared2d_intrinsic'), default='original')
parser.add_argument('--movers', choices=('all','crossing','static'), default='all')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--frames', type=int, default=196608)
parser.add_argument('--envs', type=int, default=16)
parser.add_argument('--cases', type=int, nargs='+', default=[42101, 42102, 42103, 42104, 42105, 42106])
parser.add_argument('--conditions', nargs='+', choices=('opaque','no_side','fixed_yaw'), default=['opaque','no_side','fixed_yaw'])
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--render-case', type=int)
parser.add_argument('--intersection', action='store_true')
parser.add_argument('--outer-route', action='store_true')
parser.add_argument('--fallback', choices=('keep','refuge'), default='keep')
parser.add_argument('--approach-cap', action='store_true')
parser.add_argument('--aisle', choices=('direct','wait','pocket','learned','local'))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT), str(SHARED), str(BASE/'snapshot/scripts'),
                str(BASE/'snapshot/third_party/OmniDrones'), str(BASE)]
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 960, 'height': 720})


def bind(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    import subprocess
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.data import UnboundedContinuousTensorSpec
    from torchrl.envs.transforms import TransformedEnv, Compose
    from torchrl.envs.utils import set_exploration_type, ExplorationType
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    from omni_drones.utils.torchrl import SyncDataCollector

    utils = bind('utils', BASE/'snapshot/scripts/utils.py')
    shared = ROOT / 'shared' / 'benchmark'
    sys.path.insert(0, str(shared))
    with initialize_config_dir(config_dir=str(shared / 'config'), version_base=None):
        benchmark = compose(config_name='benchmark', overrides=['scenario=warehouse_single'])
    variant = OmegaConf.load(ROOT / os.environ.get('JUNCTION_CONFIG', 'junction.yaml'))
    benchmark.scenario.start = variant.start
    benchmark.scenario.goal = variant.goal
    for center in benchmark.scenario.center[0 if variant.get("no_traffic", False) else 1:]:
        center[1] = variant.inactive_obstacle_y
    benchmark.evaluation.steps = variant.steps
    limits, timing = benchmark.limits, benchmark.simulation
    import layout
    layout.configure(benchmark)
    from sensor import legacy_depth, box_distances
    from isaaclab.sensors import RayCaster
    from isaaclab.utils.warp import raycast_mesh
    import warehouse_env as warehouse
    from ppo import PPO

    class ViewpointWarehouse(warehouse.WarehouseEnv):
        def _reset_idx(self, env_ids):
            super()._reset_idx(env_ids)
            if args.reward in ('shared2d', 'shared2d_ttc', 'shared2d_terminal', 'shared2d_intrinsic'):
                if not hasattr(self, 'navigation_command'):
                    self.navigation_command = torch.zeros(self.num_envs, 3, device=self.device)
                    self.previous_navigation_command = torch.zeros_like(self.navigation_command)
                if args.reward == 'shared2d_intrinsic':
                    if not hasattr(self, 'seen_targets'):
                        self.seen_targets = torch.zeros(self.num_envs, 5, dtype=torch.bool, device=self.device)
                    self.seen_targets[env_ids] = False
                self.navigation_command[env_ids] = 0.
                self.previous_navigation_command[env_ids] = 0.

        def _compute_state_and_obs(self):
            previous_distance = self.prev_distance
            previous_reward = self.stats['return'].clone()
            td = super()._compute_state_and_obs()
            obs = td['agents','observation']
            obs['lidar'] = legacy_depth(self.readings[0][:, None], benchmark.sensor.max_range, benchmark.sensor)
            q = self.root_state[:, 0, 3:7]
            yaw = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]), 1-2*(q[:,2]**2+q[:,3]**2))
            obs['state'] = torch.cat((obs['state'], torch.stack((yaw.cos(), yaw.sin()), -1)), -1)
            _, _, slots, valid = self.readings
            positions = self.dyn_obs_state[None,:,:3] - self.root_state[:,0,None,:3]
            visible = (((positions[:,:,None] - slots[:,None,:,:3]).norm(dim=-1) < 1e-4) & valid[:,None]).any(-1)
            self.warehouse_metrics['visible'] = visible
            if args.reward == 'original':
                return td
            metrics = self.warehouse_metrics
            if args.reward in ('closing', 'shared2d', 'shared2d_ttc', 'shared2d_terminal', 'shared2d_intrinsic'):
                relative = self.dyn_obs_state[None, :, :2] - self.root_state[:, 0, None, :2]
                distance = relative.norm(dim=-1)
                radius = warehouse.DRONE_RADIUS + warehouse.OBSTACLE_WIDTH / 2
                gap = distance - radius
            if args.reward in ('shared2d', 'shared2d_ttc', 'shared2d_terminal', 'shared2d_intrinsic'):
                time_cost = .03
                remaining = (self.max_episode_length - self.progress_buf).clamp_min(0).reshape(-1, 1)
                shelf_distance = (self.lidar_range - self.lidar_scan).flatten(1).amin(-1, keepdim=True)
                reward = previous_distance - metrics['goal_distance'] - time_cost
                reward -= .5 * (.45 - shelf_distance).relu()
                reward += 10. * metrics['success'].float()
                reward -= (10. + time_cost * remaining) * metrics['collision'].float()
                reward -= .2 * (1. - gap).relu().sum(-1, keepdim=True)
                command = self.navigation_command
                reward -= .01 * command[:, 2:3].square()
                reward -= .01 * (command - self.previous_navigation_command).square().sum(-1, keepdim=True)
                self.previous_navigation_command.copy_(command)
                if args.reward in ('shared2d_ttc', 'shared2d_intrinsic'):
                    relative_velocity = self.dyn_obs_vel[None, :, :2] - self.root_state[:, 0, None, 7:9]
                    approach = -(relative * relative_velocity).sum(-1)
                    closest_time = approach / relative_velocity.square().sum(-1).clamp_min(1e-6)
                    horizon = 1.5
                    projected = relative + closest_time.clamp(0., horizon)[..., None] * relative_velocity
                    clearance = projected.norm(dim=-1) - radius
                    urgency = (1. - closest_time / horizon).clamp(0., 1.)
                    proximity = (1. - clearance / .35).clamp(0., 1.)
                    visible_risk = metrics['visible'] & (approach > 0.)
                    reward -= .15 * (urgency * proximity * visible_risk).amax(-1, keepdim=True)
                if args.reward == 'shared2d_intrinsic':
                    origin = self.lidar.data.pos_w
                    center = origin.clone()
                    center[:, 1] = 0.
                    rays = self.lidar._ray_directions_w.contiguous()
                    starts = center[:, None].expand_as(rays).contiguous()
                    depth = torch.full_like(rays[..., 0], torch.inf)
                    for path in self.lidar.cfg.mesh_prim_paths:
                        hit = raycast_mesh(starts, rays, RayCaster.meshes[path],
                            max_dist=benchmark.sensor.max_range, return_distance=True)
                        depth = depth.minimum(hit[1])
                    distance, index = box_distances(center, rays, self.dyn_obs_state[:, :3],
                        warehouse.OBSTACLE_WIDTH).min(-1)
                    hit = (distance <= benchmark.sensor.max_range) & (distance < depth)
                    ids = torch.arange(self.dyn_obs_state.shape[0], device=self.device)
                    center_visible = ((index[..., None] == ids) & hit[..., None]).any(1)
                    first_side_sighting = visible & ~self.seen_targets & ~center_visible
                    eligible = (self.progress_buf.reshape(-1, 1) > 0) & ~metrics['collision']
                    self.intrinsic_event = first_side_sighting & eligible
                    reward += .5 * self.intrinsic_event.any(-1, keepdim=True).float()
                    self.seen_targets |= visible
                if args.reward == 'shared2d_terminal':
                    reward += 10. * metrics['success'].float() - 10. * metrics['collision'].float()
                self.reward = reward
                self.stats['return'] = previous_reward + reward
                td['stats'] = self.stats.clone()
                return td
            extra = 25. * metrics['success'].float() - 30. * metrics['collision'].float()
            extra -= 4. * metrics['timeout'].float()
            if args.reward == 'closing':
                relative_velocity = self.dyn_obs_vel[None, :, :2] - self.root_state[:, 0, None, 7:9]
                closing_speed = (-(relative * relative_velocity).sum(-1) / distance.clamp_min(1e-6)).relu()
                braking_gap = .15 + closing_speed.square() / (2 * 1.2)
                risk = ((braking_gap - gap) / braking_gap).clamp(0., 1.)
                extra -= .1 * (risk * closing_speed.clamp(max=2.) * metrics['visible']).amax(-1, keepdim=True)
            if args.reward == 'clearance':
                offset = (self.root_state[:,0,None,:3] - self.dyn_obs_state[None,:,:3]).abs()
                gap = offset.amax(dim=-1).amin(dim=-1, keepdim=True) - (.35 + warehouse.OBSTACLE_WIDTH/2)
                extra -= .025 * ((.55 - gap) / .55).clamp(0., 1.).square()
            self.reward += extra
            self.stats['return'] += extra
            td['stats'] = self.stats.clone()
            return td

        def _set_specs(self):
            super()._set_specs()
            self.observation_spec['agents','observation','lidar'] = UnboundedContinuousTensorSpec(
                (self.num_envs, 1, 36, 4), device=self.device)
            self.observation_spec['agents','observation','state'] = UnboundedContinuousTensorSpec(
                (self.num_envs, 10), device=self.device)

    class PlanarController(VelController):
        def transform_input_spec(self, input_spec):
            spec = super().transform_input_spec(input_spec)
            key = ("full_action_spec", *self.action_key)
            original = spec[key]
            spec[key] = UnboundedContinuousTensorSpec(original.shape[:-1]+(3,), device=original.device)
            return spec

        def _inv_call(self, td):
            action = td[self.action_key]
            altitude = td['info','drone_state'][..., 2].squeeze(-1)
            if args.reward in ('shared2d', 'shared2d_ttc', 'shared2d_terminal', 'shared2d_intrinsic'):
                env.navigation_command.copy_(action.reshape(env.num_envs, 3) / action.new_tensor([1.2, .8, .5]))
            vertical = ((1.2 - altitude)*1.5).unsqueeze(-1)
            velocity = torch.cat((action[..., :2], vertical), -1)
            xy = velocity[..., :2]
            xy = xy * (limits.horizontal / xy.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
            vertical = vertical.clamp(-limits.vertical, limits.vertical)
            action = torch.cat((xy, action[..., 2:]), -1)
            td[self.action_key] = torch.cat((action[..., :2], vertical, action[..., 2:]), dim=-1)
            return super()._inv_call(td)

    class ViewpointPPO(PPO):
        def __call__(self, td):
            self.feature_extractor(td)
            self.actor(td)
            normalized = td['agents','action_normalized']
            td['sample_log_prob'] = self.actor.get_dist(td).log_prob(normalized)
            self.critic(td)
            action = (2 * normalized - 1)
            velocity = torch.cat((action[..., :2] * action.new_tensor([1.2, .8]),
                                  torch.zeros_like(action[..., :1])), dim=-1)
            td['agents','action'] = torch.cat((utils.vec_to_world(
                velocity, td['agents','observation','direction']).reshape_as(velocity)[..., :2], action[..., 2:] * .5), dim=-1)
            return td

        def _update(self, batch):
            if args.method != 'a2c':
                return super()._update(batch)
            from tensordict import TensorDict
            self.feature_extractor(batch)
            dist = self.actor.get_dist(batch)
            log_prob = dist.log_prob(batch["agents", "action_normalized"]).reshape_as(batch["adv"])
            actor_loss = -(log_prob * batch["adv"]).mean()
            value_loss = self.critic_loss_fn(self.critic(batch)["state_value"], batch["ret"])
            entropy = dist.entropy().mean()
            optimizers = (self.feature_extractor_optim, self.actor_optim, self.critic_optim)
            for optimizer in optimizers:
                optimizer.zero_grad()
            (actor_loss + value_loss - self.cfg.entropy_loss_coefficient * entropy).backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 5.)
            for optimizer in optimizers:
                optimizer.step()
            return TensorDict(dict(actor_loss=actor_loss.detach(), critic_loss=value_loss.detach(),
                                   entropy=entropy.detach()), [])

        def train(self, batch):
            if args.method in ('ppo', 'a2c'):
                return super().train(batch)
            reward = batch["next", "agents", "reward"]
            ended = batch["next", "done"]
            assert reward.shape[:2] == (args.envs, cfg.algo.training_frame_num), reward.shape
            signal = reward
            if args.method == 'gr2po':
                signal = torch.empty_like(reward)
                future = torch.zeros_like(reward[:, 0])
                for t in reversed(range(reward.shape[1])):
                    future = reward[:, t] + .99 * future * (~ended[:, t])
                    signal[:, t] = future
            advantages = (signal - signal.mean(dim=0, keepdim=True)) / signal.std(
                dim=0, keepdim=True, unbiased=True).clamp_min(1e-6)
            batch["adv"] = advantages.clamp(-5., 5.)
            losses = []
            for _ in range(self.cfg.training_epoch_num):
                for mini in utils.make_batch(batch, self.cfg.num_minibatches):
                    self.feature_extractor(mini)
                    dist = self.actor.get_dist(mini)
                    log_ratio = dist.log_prob(mini["agents", "action_normalized"]) - mini["sample_log_prob"]
                    ratio = log_ratio.exp().reshape_as(mini["adv"])
                    adv = mini["adv"]
                    clip = self.cfg.actor.clip_ratio
                    objective = torch.minimum(ratio * adv, ratio.clamp(1-clip, 1+clip) * adv)
                    loss = -objective.mean() - self.cfg.entropy_loss_coefficient * dist.entropy().mean()
                    self.feature_extractor_optim.zero_grad()
                    self.actor_optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.feature_extractor.parameters(), 5.)
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.)
                    self.feature_extractor_optim.step()
                    self.actor_optim.step()
                    losses.append(loss.detach())
            return {"actor_loss": torch.stack(losses).mean().item()}

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(BASE/'snapshot/cfg'), version_base=None):
        cfg = compose(config_name='train')
    OmegaConf.set_struct(cfg, False)
    cfg.benchmark = benchmark
    cfg.headless = True
    cfg.env.scene = 'shelves'
    cfg.env.num_obstacles = 0
    cfg.warehouse_training = args.mode == 'train' and not args.intersection
    cfg.sim.dt = 1 / timing.frequency
    cfg.env.num_envs = args.envs if args.mode == 'train' else 1
    cfg.env.max_episode_length = 768 if args.intersection else benchmark.evaluation.steps
    cfg.viewpoint_intersection = args.intersection
    cfg.viewpoint_method = args.method
    cfg.viewpoint_reward = args.reward
    cfg.viewpoint_movers = args.movers
    cfg.env_dyn.num_obstacles = 5
    cfg.algo.feature_extractor.dyn_obs_num = 5
    cfg.algo.training_frame_num = 64
    cfg.algo.training_epoch_num = 1 if args.method == "a2c" else 4
    cfg.algo.num_minibatches = 1 if args.method == "a2c" else 4
    cfg.viewer.eye = [-5., -10., 15.]
    cfg.viewer.lookat = [0., 0., 0.]
    if args.intersection:
        cfg.viewer.eye = [-5., -5.5, 9.]
        cfg.viewer.lookat = [-2., 0., 1.]
    cfg.viewer.resolution = [960,720]
    env = ViewpointWarehouse(cfg)
    wrapped = TransformedEnv(env, Compose(PlanarController(
        LeePositionController(9.81, env.drone.params).to(cfg.device), yaw_control=True)))
    if args.mode == 'eval' and args.conditions != ['opaque']:
        raise ValueError('This benchmark variant currently supports opaque evaluation only')
    wrapped.set_seed(args.seed)
    env.set_scenario(args.seed)
    policy = ViewpointPPO(cfg.algo, wrapped.observation_spec, wrapped.action_spec, cfg.device)
    (args.out/'config.yaml').write_text(OmegaConf.to_yaml(cfg))
    if args.checkpoint is not None:
        policy.load_state_dict(torch.load(args.checkpoint, map_location=cfg.device, weights_only=True))
    if args.mode == 'train':
        collector = SyncDataCollector(wrapped, policy=policy, frames_per_batch=args.envs*64,
            total_frames=args.frames, device=cfg.device, return_same_td=True,
            exploration_type=ExplorationType.RANDOM)
        for i, batch in enumerate(collector):
            losses = policy.train(batch)
            assert all(math.isfinite(v) for v in losses.values()), losses
            if i % 8 == 0 or collector._frames >= args.frames:
                print('TRAIN', json.dumps(dict(frames=collector._frames, **losses)), flush=True)
                temporary = args.out/'policy.tmp'
                torch.save(policy.state_dict(), temporary)
                temporary.replace(args.out/'policy.pt')
        print('TRAIN_COMPLETE', collector._frames, flush=True)
        return

    if args.checkpoint is None and not args.outer_route and args.aisle in (None, 'learned'):
        raise ValueError('Evaluation requires --checkpoint or --outer-route')
    if args.outer_route and args.intersection:
        raise ValueError('The outer route is defined for the full warehouse')
    wrapped.eval()
    env.eval()
    env.audit_viewpoint = True
    rows = []
    for condition in args.conditions:
        env.sensing = 'no_side' if condition == 'no_side' else 'opaque'
        for case in args.cases:
            env.set_scenario(case)
            td = wrapped.reset()
            trace = []
            plan_found = None
            local_start = None
            reserve = None
            last_replan = -10.
            replan_count = 0
            if args.aisle and args.aisle not in ("learned", "local"):
                from aisle_plan import plan, STEP
                path = plan(args.aisle, env.phase[2].item(), env.frequencies[2].item())
                plan_found = path is not None

            waypoint_index = 0
            waypoints = [(-6.5,-5.1),(6.5,-5.1),(6.5,0.)]
            writer = None
            if args.render_case == case and condition == 'opaque':
                import imageio.v2 as imageio
                env.enable_render(True)
                writer = imageio.get_writer(args.out/f'isaac_{case}.mp4', fps=62/4)
            first_seen = first_brake = brake_speed = None
            target_first_seen = [None] * cfg.env_dyn.num_obstacles
            try:
                with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
                    for step in range(cfg.env.max_episode_length):
                        if args.aisle == "local":
                            from local_aisle_plan import plan, STEP
                            state = env.root_state[0,0]
                            planar = state[:2]
                            now = step * env.dt
                            velocity = planar.new_tensor([.52, -1.3*planar[1].item()])
                            if step % 8 == 0 and now-last_replan >= 1.:
                                grid_error = (planar - (planar / STEP).round()*STEP).norm().item()
                                if local_start is not None and grid_error > .14:
                                    slots = []
                                else:
                                    slots = td['agents','observation','dynamic_obstacle'][0,0]
                                for slot in slots:
                                    distance = torch.sqrt(slot[3].square()+slot[4].square())
                                    if distance.item() <= 1e-6:
                                        continue
                                    observed_x = planar[0].item() + (slot[0]*distance).item()
                                    observed_vx = slot[5].item()
                                    # Fit a known motion family using the visible sample only.
                                    sine = max(-.999, min(.999, observed_x/4.5))
                                    cosine = math.copysign(math.sqrt(1.-sine*sine), observed_vx)
                                    frequency = min(.55,max(.35,abs(observed_vx)/(4.5*abs(cosine))))
                                    phase = math.atan2(sine,cosine)
                                    start_x = round(planar[0].item()/STEP)*STEP
                                    last_replan = now
                                    speed = min(1.1, abs(state[7].item()))
                                    # Calibrated stopping displacement at 1.10 m/s is 0.449 m.
                                    braking = .449*(speed/1.10)**2
                                    candidate = plan('pocket', phase, frequency, start_x=start_x,
                                                     start_y=planar[1].item(), brake_distance=braking)
                                    if candidate:
                                        if args.fallback == 'refuge':
                                            # Save the prefix to the next refuge before leaving it behind.
                                            refuge_end = next((k for k, point in enumerate(candidate)
                                                               if k and (point[1] <= -1 or point[0] <= -6)), None)
                                            reserve = (candidate[:refuge_end+1], now) if refuge_end else None
                                            if reserve is None:
                                                escape = plan('pocket', phase, frequency, start_x=start_x,
                                                              start_y=planar[1].item(), brake_distance=braking, refuge=True)
                                                if escape:
                                                    reserve = (escape, now)
                                        path = candidate
                                        local_start = now
                                        replan_count += 1
                                        plan_found = True
                                    else:
                                        if args.fallback == 'refuge' and reserve:
                                            escape, origin = reserve
                                            index = min(int((now-origin)/STEP),len(escape)-1)
                                            if math.dist(escape[index],planar.tolist()) < .45:
                                                path, local_start = escape, origin
                                        if local_start is None:
                                            plan_found = False
                                    break
                            if local_start is not None:
                                elapsed = now-local_start
                                segment = min(int(elapsed/STEP), len(path)-1)
                                p0 = planar.new_tensor(path[segment])
                                p1 = planar.new_tensor(path[min(segment+1,len(path)-1)])
                                feedforward = (p1-p0)/STEP
                                desired = p0 + feedforward*(elapsed-segment*STEP)
                                velocity = feedforward + 2.5*(desired-planar)
                            elif plan_found is False:
                                velocity[0] = 0.
                            elif step % 8 == 0:
                                # Keep the probe slow when the mover has not been acquired.
                                velocity[0] = .42
                            if args.approach_cap:
                                for slot in td['agents','observation','dynamic_obstacle'][0,0]:
                                    gap = slot[3].item()
                                    if 1e-5 < gap < 1.3:
                                        unit = slot[:2] / slot[:2].norm().clamp_min(1e-6)
                                        closing = torch.dot(velocity, unit).item()
                                        allowed = max(0., (gap-.75)*.65)
                                        velocity -= max(0., closing-allowed)*unit
                            velocity *= min(1.,1.2/max(velocity.norm().item(),1e-6))
                            td['agents','action'] = torch.cat((velocity, planar.new_zeros(1))).unsqueeze(0)
                        elif args.aisle and args.aisle != "learned":
                            planar = env.root_state[0,0,:2]
                            velocity = planar.new_zeros(2)
                            if path:
                                timestamp = step * env.dt
                                segment = min(int(timestamp/STEP), len(path)-1)
                                p0 = planar.new_tensor(path[segment])
                                p1 = planar.new_tensor(path[min(segment+1,len(path)-1)])
                                feedforward = (p1-p0)/STEP
                                desired = p0 + feedforward*(timestamp-segment*STEP)
                                velocity = feedforward + 2.5*(desired-planar)
                                velocity = velocity * min(1., 1.2/max(velocity.norm().item(),1e-6))
                            td['agents','action'] = torch.cat((velocity, planar.new_zeros(1))).unsqueeze(0)
                        elif args.outer_route:
                            planar = env.root_state[0,0,:2]
                            goal = planar.new_tensor(waypoints[waypoint_index])
                            if waypoint_index < len(waypoints)-1 and (goal-planar).norm().item() < .16:
                                waypoint_index += 1
                                goal = planar.new_tensor(waypoints[waypoint_index])
                            delta = goal-planar
                            velocity = delta * min(2.8, 1.35/max(delta.norm().item(), 1e-6))
                            td['agents','action'] = torch.cat((velocity, planar.new_zeros(1))).unsqueeze(0)
                        else:
                            td = policy(td)
                        action = td['agents','action']
                        if condition == 'fixed_yaw':
                            action[..., 2] = 0
                        state = env.root_state[0,0]
                        q0, q1, q2, q3 = state[3:7].tolist()
                        yaw = math.atan2(2*(q0*q3+q1*q2), 1-2*(q2*q2+q3*q3))
                        seen = env.warehouse_metrics['visible'][0].tolist()
                        now = step * env.dt
                        if any(seen) and first_seen is None:
                            first_seen = now
                        for target_index, visible in enumerate(seen):
                            if visible and target_first_seen[target_index] is None:
                                target_first_seen[target_index] = now
                        command = action[0].tolist()
                        if first_seen is not None and first_brake is None and state[7].item() > .3 and command[0] < .15:
                            first_brake = now
                            brake_speed = state[7].item()
                        if step % 4 == 0 or args.reward == 'shared2d_intrinsic':
                            trace.append(dict(t=now, pos=state[:3].tolist(), yaw=yaw,
                                vx=state[7].item(), action=command, visible=seen,
                                intrinsic_event=bool(env.intrinsic_event[0].any()) if args.reward == 'shared2d_intrinsic' else False,
                                
                                targets=env.dyn_obs_state[:,:3].tolist()))
                            if writer is not None:
                                env.sim.render()
                                frame = env.render('rgb_array')
                                if frame is not None:
                                    writer.append_data(frame)
                        td = wrapped.step(td)['next']
                        if td['done'].any():
                            break
            finally:
                if writer is not None:
                    writer.close()
                    env.enable_render(False)
            metrics = env.warehouse_metrics
            row = dict(replans=replan_count, plan_found=plan_found, condition=condition, case=case, duration_s=(step+1)*env.dt,
                       first_visible_s=first_seen, first_brake_s=first_brake,
                       first_crossing_visible_s=target_first_seen[0], brake_speed_mps=brake_speed, path_length_m=metrics['path_length'].item(),
                       moving_collision=int(metrics['moving_collision'].item()),
                       shelf_collision=int(metrics['shelf_collision'].item()),
                       boundary_failure=int(metrics['boundary_failure'].item()),
                       **{k:int(metrics[k].item()) for k in ('success','collision','timeout')})
            rows.append(row)
            (args.out/f'{condition}_{case}.json').write_text(json.dumps(dict(result=row,target_first_seen_s=target_first_seen,trace=trace)))
            with (args.out/'episodes.csv').open('w', newline='') as file:
                csv_writer = csv.DictWriter(file, fieldnames=row)
                csv_writer.writeheader()
                csv_writer.writerows(rows)
            print('EVAL', json.dumps(row), flush=True)

    if set(args.conditions) == {'opaque','no_side','fixed_yaw'}:
        subprocess.run([sys.executable, str(ROOT/'summarize.py'), str(args.out)], check=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
else:
    app.close()
