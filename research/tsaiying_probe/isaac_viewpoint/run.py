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
parser.add_argument('--method', choices=('ppo','grpo','gr2po'), default='ppo')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--frames', type=int, default=196608)
parser.add_argument('--envs', type=int, default=16)
parser.add_argument('--cases', type=int, nargs='+', default=[42101, 42102, 42103, 42104, 42105, 42106])
parser.add_argument('--conditions', nargs='+', choices=('opaque','no_side','fixed_yaw'), default=['opaque','no_side','fixed_yaw'])
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path)
parser.add_argument('--render-case', type=int)
parser.add_argument('--intersection', action='store_true')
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
    layout = bind('layout', SHARED/'layout.py')
    bind('env', BASE/'snapshot/scripts/env.py')
    bind('navrl_visibility', ROOT/'navrl_visibility.py')
    warehouse = bind('warehouse_env', BASE/'warehouse_env.py')
    warehouse.DRONE_RADIUS = .35
    if args.intersection:
        warehouse.START = (-4.4, 0., 1.2)
        warehouse.GOAL = (-.5, 0., 1.2)
    from ppo import PPO

    class ViewpointWarehouse(warehouse.WarehouseEnv):
        def update_motion_state(self):
            super().update_motion_state()
            if args.intersection:
                self.dyn_obs_state[1:, 1] = 100.
                self.dyn_obs_vel[1:] = 0.

        def _set_specs(self):
            super()._set_specs()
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
            vertical = ((1.2 - altitude)*1.5).clamp(-.4,.4).unsqueeze(-1)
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

        def train(self, batch):
            if args.method == 'ppo':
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
    cfg.headless = True
    cfg.env.scene = 'shelves'
    cfg.env.num_obstacles = 0
    cfg.warehouse_training = args.mode == 'train' and not args.intersection
    cfg.env.num_envs = args.envs if args.mode == 'train' else 1
    cfg.env.max_episode_length = 768 if args.intersection else layout.MAX_STEPS
    cfg.viewpoint_intersection = args.intersection
    cfg.viewpoint_method = args.method
    cfg.env_dyn.num_obstacles = 5
    cfg.algo.feature_extractor.dyn_obs_num = 5
    cfg.algo.training_frame_num = 64
    cfg.algo.training_epoch_num = 4
    cfg.algo.num_minibatches = 4
    cfg.viewer.eye = [-5., -10., 15.]
    cfg.viewer.lookat = [0., 0., 0.]
    if args.intersection:
        cfg.viewer.eye = [-5., -5.5, 9.]
        cfg.viewer.lookat = [-2., 0., 1.]
    cfg.viewer.resolution = [960,720]
    env = ViewpointWarehouse(cfg)
    wrapped = TransformedEnv(env, Compose(PlanarController(
        LeePositionController(9.81, env.drone.params).to(cfg.device), yaw_control=True)))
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

    if args.checkpoint is None:
        raise ValueError('Evaluation requires --checkpoint')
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
                        td = policy(td)
                        action = td['agents','action']
                        if condition == 'fixed_yaw':
                            action[..., 2] = 0
                        state = env.root_state[0,0]
                        q0, q1, q2, q3 = state[3:7].tolist()
                        yaw = math.atan2(2*(q0*q3+q1*q2), 1-2*(q2*q2+q3*q3))
                        seen = env.active_probe_visibility['visible'][0].tolist()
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
                        if step % 4 == 0:
                            trace.append(dict(t=now, pos=state[:3].tolist(), yaw=yaw,
                                vx=state[7].item(), action=command, visible=seen,
                                viewpoint=env.viewpoint_reveal[0].tolist(), yaw_reveal=env.yaw_reveal[0].tolist(),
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
            row = dict(condition=condition, case=case, duration_s=(step+1)*env.dt,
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
