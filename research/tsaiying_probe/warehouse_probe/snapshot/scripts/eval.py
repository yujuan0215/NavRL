import argparse
import os
import hydra
import datetime
import wandb
from wandb.sdk.lib.runid import generate_id
import torch
from omegaconf import DictConfig, OmegaConf
from omni.isaac.kit import SimulationApp
from ppo import PPO
from omni_drones.controllers import LeePositionController
from omni_drones.utils.torchrl.transforms import VelController, ravel_composite
from omni_drones.utils.torchrl import SyncDataCollector, EpisodeStats
from torchrl.envs.transforms import TransformedEnv, Compose
from utils import evaluate
from torchrl.envs.utils import ExplorationType


FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cfg")
@hydra.main(config_path=FILE_PATH, config_name="train", version_base=None)
def main(cfg):
    # Simulation App
    sim_app = SimulationApp({"headless": cfg.headless, "anti_aliasing": 1})

    # Use Wandb to monitor training
    if (cfg.wandb.run_id is None):
        run = wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}/{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
            id=generate_id(),
        )
    else:
        run = wandb.init(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.name}/{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
            entity=cfg.wandb.entity,
            config=cfg,
            mode=cfg.wandb.mode,
            id=cfg.wandb.run_id,
            resume="must"
        )

    # Navigation Training Environment
    from env import NavigationEnv, SHELF_WAYPOINTS
    env = NavigationEnv(cfg)

    # Transformed Environment
    transforms = []
    # transforms.append(ravel_composite(env.observation_spec, ("agents", "intrinsics"), start_dim=-1))
    controller = LeePositionController(9.81, env.drone.params).to(cfg.device)
    vel_transform = VelController(controller, yaw_control=False)
    transforms.append(vel_transform)
    transformed_env = TransformedEnv(env, Compose(*transforms)).train()
    transformed_env.set_seed(cfg.seed)    
    # Evaluation policy. Waypoints fly the aisle. Zero velocity only checks hover.
    if cfg.get("eval_waypoints", False):
        class WaypointPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.waypoints = torch.tensor(SHELF_WAYPOINTS, device=cfg.device, dtype=torch.float32)

            def forward(self, tensordict):
                pos = tensordict[("info", "drone_state")][..., :3]
                flat = pos.reshape(-1, 3)
                action_shape = tuple(tensordict.batch_size) + (3,)
                velocity = torch.zeros(action_shape, device=flat.device)
                speed = torch.where(
                    flat[:, 0] < SHELF_WAYPOINTS[-1][0],
                    torch.full((flat.shape[0],), 0.8, device=flat.device),
                    torch.zeros(flat.shape[0], device=flat.device),
                )
                velocity[..., 0] = speed.reshape(velocity[..., 0].shape)
                self.n = getattr(self, "n", 0) + 1
                if self.n <= 2 or self.n % 200 == 0:
                    print(
                        f"[WP] n={self.n} batch={tuple(tensordict.batch_size)} "
                        f"pos={flat[0].tolist()} vel={velocity.reshape(-1, 3)[0].tolist()}",
                        flush=True,
                    )
                tensordict.set(("agents", "action"), velocity)
                return tensordict

        policy = WaypointPolicy()
    elif cfg.get("eval_zero_velocity", False):
        class ZeroVelocityPolicy(torch.nn.Module):
            def forward(self, tensordict):
                action_shape = tuple(tensordict.batch_size) + (3,)
                tensordict.set(
                    ("agents", "action"),
                    torch.zeros(action_shape, device=cfg.device),
                )
                return tensordict

        policy = ZeroVelocityPolicy()
    else:
        policy = PPO(cfg.algo, transformed_env.observation_spec, transformed_env.action_spec, cfg.device)
        checkpoint = cfg.checkpoint
        if not checkpoint:
            raise ValueError("Set checkpoint=/path/to/checkpoint.pt to evaluate a saved policy.")
        policy.load_state_dict(torch.load(checkpoint, map_location=cfg.device))
    
    # Episode Stats Collector
    episode_stats_keys = [
        k for k in transformed_env.observation_spec.keys(True, True) 
        if isinstance(k, tuple) and k[0]=="stats"
    ]
    episode_stats = EpisodeStats(episode_stats_keys)

    # RL Data Collector
    collector = SyncDataCollector(
        transformed_env,
        policy=policy, 
        frames_per_batch=cfg.env.num_envs * cfg.algo.training_frame_num, 
        total_frames=cfg.max_frame_num,
        device=cfg.device,
        return_same_td=True, # update the return tensordict inplace (should set to false if we need to use replace buffer)
        exploration_type=ExplorationType.RANDOM, # sample from normal distribution
    )

    # Training Loop
    for i, data in enumerate(collector):
        # print("data: ", data)
        # print("============================")
        # Log Info
        info = {"env_frames": collector._frames, "rollout_fps": collector._fps}

        # # Train Policy
        # train_loss_stats = policy.train(data)
        # info.update(train_loss_stats) # log training loss info

        # # Calculate and log training episode stats
        # episode_stats.add(data)
        # if len(episode_stats) >= transformed_env.num_envs: # evaluate once if all agents finished one episode
        #     stats = {
        #         "train/" + (".".join(k) if isinstance(k, tuple) else k): torch.mean(v.float()).item() 
        #         for k, v in episode_stats.pop().items(True, True)
        #     }
        #     info.update(stats)

        # Evaluate policy and log info
        # if i % cfg.eval_interval == 0:
        print("[NavRL]: start evaluating policy at training step: ", i)
        env.eval()
        eval_info = evaluate(
            env=transformed_env, 
            policy=policy,
            seed=cfg.seed, 
            cfg=cfg,
            exploration_type=ExplorationType.MEAN
        )
        env.train()
        env.reset()
        info.update(eval_info)
        print("\n[NavRL]: evaluation done.")
        
        # Update wand info
        run.log(info)


        # # Save Model
        # if i % cfg.save_interval == 0:
        #     ckpt_path = os.path.join(run.dir, f"checkpoint_{i}.pt")
        #     torch.save(policy.state_dict(), ckpt_path)
        #     print("[NavRL]: model saved at training step: ", i)

    # ckpt_path = os.path.join(run.dir, "checkpoint_final.pt")
    # torch.save(policy.state_dict(), ckpt_path)
    wandb.finish()
    sim_app.close()

if __name__ == "__main__":
    main()
    
