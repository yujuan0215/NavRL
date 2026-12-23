"""Yujuan's S1 policy on shared multi-UAV missions with assigned waypoints."""

from functools import lru_cache
from pathlib import Path

import torch

from ..isaac_bridge.rq1_adapter import VMAX, VZMAX, load_policy_class
from .s1_obs import DECISION_TICKS, pack_observation, wrap, yaw_of

TRAIN_SOURCE = Path(__file__).resolve().parents[1] / 'train.py'


@lru_cache(maxsize=None)
def load_policy(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint['cfg']
    if (cfg.get('sensor') != 'packet11' or checkpoint['obs_dim'] != 133
            or checkpoint['act_dim'] not in (3, 4)):
        raise ValueError('expected an RQ1 S1 packet11 checkpoint with canonical 160-degree sensing')
    policy = load_policy_class(TRAIN_SOURCE)(
        checkpoint['obs_dim'], act_dim=checkpoint['act_dim'], recurrent=cfg.get('recurrent', True)
    ).to(device)
    policy.load_state_dict(checkpoint['state'], strict=True)
    policy.eval()
    return policy, checkpoint


class MissionController:
    def __init__(self, config):
        self.device = torch.device(config.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu'))
        path = str(Path(config['checkpoint']).resolve(strict=True))
        self.policy, checkpoint = load_policy(path, self.device)
        cfg = checkpoint['cfg']
        self.act_dim = int(checkpoint['act_dim'])
        self.decision_ticks = int(cfg.get('decision_ticks', DECISION_TICKS))
        self.dt = 1.0 / float(config.get('physics_hz', 62.0))
        self.vmax = float(config.get('vmax', VMAX))
        self.vzmax = float(config.get('vzmax', VZMAX))
        self.wmax = float(cfg.get('yaw_rate_max') or 0.0)
        self.lead = cfg.get('yaw_lead_max')
        self.reset(seed=None, map_prior=None)

    def reset(self, *, seed, map_prior):
        self.h = self.policy.init_h(1, self.device)
        self.first = torch.ones(1, dtype=torch.bool, device=self.device)
        self.tick = 0
        self.target_yaw = torch.zeros((), device=self.device)
        self.velocity = None
        self.w = 0.0

    @torch.no_grad()
    def __call__(self, observation):
        ego = observation['ego'].to(self.device)
        if self.tick % self.decision_ticks == 0:
            packet = {key: observation[key].to(self.device)[None]
                      for key in ('ego', 'depth', 'dynamic', 'dynamic_valid')}
            goal = observation['goal'].to(self.device)
            features = pack_observation(packet, goal, self.vmax, self.vzmax)
            if features.shape != (1, 133):
                raise ValueError(f'RQ1 policy expects 133 observations; got {features.shape}')
            mean, _, self.h = self.policy.step(features, self.h, self.first)
            self.first = torch.zeros_like(self.first)
            action = mean[0].clamp(-1, 1)
            self.velocity = torch.cat((action[:2] * self.vmax, action[2:3] * self.vzmax))
            self.w = action[3] * self.wmax if self.act_dim == 4 else 0.0

        self.tick += 1
        if self.act_dim == 3:
            return self.velocity.clone()

        # Match the S1 training controller's per-physics-tick heading integration.
        target = self.target_yaw + self.w * self.dt
        if self.lead is not None:
            now = yaw_of(ego[3:7])
            target = now + wrap(target - now).clamp(-float(self.lead), float(self.lead))
        self.target_yaw = wrap(target)
        return {'velocity': self.velocity.clone(), 'target_yaw': self.target_yaw.clone()}


def create(config):
    return MissionController(config)
