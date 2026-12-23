"""RQ1 S1 checkpoints (isaac_train/train_s1.py) as a shared-benchmark local method: --method s1_adapter:create.

Same decision rule as RQ1S1Env: a decision on ticks 0, 6, 12, ... (every DECISION_TICKS = 6 physics ticks),
observation = s1_obs.pack_observation(packet) with the final goal S01, deterministic mean action clamped to
[-1, 1], velocity [a0, a1] * vmax, a2 * vzmax (the runner applies the shared limit_velocity), held between
decisions. rq1_yaw checkpoints: every tick target_yaw += a3 * yaw_rate_max * dt, then clamped to the measured
yaw +- yaw_lead_max; the runner launcher (run_s1_shared.py) passes TARGET_YAW to the Lee controller. Fixed-head
checkpoints return only the velocity (the shared interface; Lee holds the current yaw).
planar_yaw / planar_yaw_g4 checkpoints (7.21; act_dim 3; lock z / gain / vmax from the checkpoint cfg): the action is expanded with s1_action.expand_planar
to [vx, vy, 0, yaw rate] and handled as rq1_yaw; every tick (not only on decision ticks) the vz component is
s1_action.altitude_lock_vz(measured z), as in RQ1S1Env.
"""
import os
from pathlib import Path

import torch

from s1_obs import DECISION_TICKS, pack_observation, wrap, yaw_of
from s1_sym import policy_class
from s1_action import PLANAR, expand_planar, altitude_lock_vz

HERE = Path(__file__).resolve().parent
DEFAULT_GOAL = (6.5, 0.0, 1.2)
TARGET_YAW = [None]           # read by run_s1_shared.py's _step (single UAV)
EPISODE_LOGS = []


def load_policy(checkpoint, device):
    from rq1_adapter import load_policy_class

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt['cfg']
    policy = policy_class(load_policy_class(HERE / 'train.py'), cfg.get('rq1_policy', 'plain'))(int(ckpt['obs_dim']), act_dim=int(ckpt['act_dim']),
        recurrent=cfg.get('recurrent', True)).to(device)
    policy.load_state_dict(ckpt['state'], strict=True)
    policy.eval()
    return policy, ckpt


class S1Controller:
    def __init__(self, config):
        checkpoint = config.get('checkpoint') or os.environ.get('RQ1_CHECKPOINT')
        self.device = torch.device(config.get('device', 'cuda'))
        self.policy, ckpt = load_policy(checkpoint, self.device)
        cfg = ckpt['cfg']
        self.cond, self.act_dim = ckpt.get('cond'), int(ckpt['act_dim'])
        self.decision_ticks = int(cfg.get('decision_ticks', DECISION_TICKS))
        self.vmax, self.vzmax = float(config['vmax']), float(config['vzmax'])
        self.wmax = float(cfg.get('yaw_rate_max') or 0.0)
        self.lead = cfg.get('yaw_lead_max')
        self.planar = cfg.get('action') in PLANAR
        lk = cfg.get('altitude_lock') if self.planar else None
        self.lock = None if lk is None else {k: float(lk[k]) for k in ('z', 'gain', 'vmax')}
        assert (self.lock is not None) == self.planar and (not self.planar or self.act_dim == 3)
        self.yaw = self.act_dim == 4 or self.planar
        self.dt = 1.0 / float(config['physics_hz'])
        self.goal = torch.tensor(config.get('goal', DEFAULT_GOAL), dtype=torch.float32, device=self.device)
        self.reset(seed=None, map_prior=None)

    def reset(self, *, seed, map_prior):
        self.h = self.policy.init_h(1, self.device)
        self.first = torch.ones(1, dtype=torch.bool, device=self.device)
        self.tick = 0
        self.target_yaw = torch.zeros((), device=self.device)
        self.velocity, self.w = None, 0.0
        self.log = dict(seed=seed, cond=self.cond, decision_ticks=[], target_yaw=[], actions=[], commands=[])
        EPISODE_LOGS.append(self.log)
        TARGET_YAW[0] = self.target_yaw.clone() if self.yaw else None

    @torch.no_grad()
    def __call__(self, observation):
        obs = {k: v.to(self.device) for k, v in observation.items()}
        if self.tick % self.decision_ticks == 0:
            packet = {k: obs[k][None] for k in ('ego', 'depth', 'dynamic', 'dynamic_valid')}
            x = pack_observation(packet, self.goal, self.vmax, self.vzmax)
            mu, _, self.h = self.policy.step(x, self.h, self.first)
            self.first = torch.zeros_like(self.first)
            a = mu[0].clamp(-1, 1)
            self.log['actions'].append(a.tolist())
            if self.planar:
                a = expand_planar(a)                 # [vx, vy, 0, yaw rate]
            self.velocity = torch.cat([a[:2] * self.vmax, a[2:3] * self.vzmax])
            self.w = float(a[3]) * self.wmax if self.yaw else 0.0
            self.log['decision_ticks'].append(self.tick)
        if self.yaw:
            target = self.target_yaw + self.w * self.dt
            if self.lead is not None:
                now = yaw_of(obs['ego'][3:7].float())
                target = now + wrap(target - now).clamp(-float(self.lead), float(self.lead))
            self.target_yaw = wrap(target)
            TARGET_YAW[0] = self.target_yaw.clone()
        velocity = self.velocity.clone()
        if self.lock is not None:                    # altitude lock, every tick, on the measured z
            velocity[2] = altitude_lock_vz(obs['ego'][2].to(velocity.dtype), self.lock)
        if self.tick % self.decision_ticks == 0:
            self.log['commands'].append(velocity.tolist())
        self.tick += 1
        return velocity


def create(config):
    return S1Controller(dict(config))
