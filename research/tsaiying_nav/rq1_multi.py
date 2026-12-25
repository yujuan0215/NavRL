"""yujuan's S1 checkpoints (train_s1.py, rq1_yaw) as a per-UAV local method for the 4-UAV shared S2/S3 runner
(--method rq1_multi:create; research-side file, her files unchanged). One instance per UAV; each reads only its own legal
packet (ego, depth, dynamic, dynamic_valid, goal). The goal is the runner's per-UAV goal (assigned station / waypoint / base).
Same decision rule as her s1_adapter (decision every 6 ticks, yaw-rate target integrated every tick) plus my altitude hold
(HOLD_Z: vz = clamp(1.5 (HOLD_Z - z), +-vzmax)). TARGET_YAW is read by run_rq1_multi.py (index = construction order)."""
import os

import torch

from s1_adapter import load_policy
from s1_obs import DECISION_TICKS, pack_observation, wrap, yaw_of

BODY = os.environ.get('BODY') == '1'      # older checkpoints; newer ones carry cfg['frame'] = 'heading'
INSTANCES = []


def _rot(v, c, s):
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


class MultiController:
    def __init__(self, config):
        self.device = torch.device(config.get('device', 'cuda'))
        self.policy, ckpt = load_policy(config.get('checkpoint') or os.environ['RQ1_CHECKPOINT'], self.device)
        cfg = ckpt['cfg']
        self.decision_ticks = int(cfg.get('decision_ticks', DECISION_TICKS))
        self.vmax, self.vzmax = float(config['vmax']), float(config['vzmax'])
        self.wmax, self.lead = float(cfg.get('yaw_rate_max') or 0.0), cfg.get('yaw_lead_max')
        self.dt = 1.0 / float(config['physics_hz'])
        self.body = BODY or cfg.get('frame') == 'heading'
        self.planar = str(cfg.get('action', '')).startswith('planar_yaw')       # 3-d action (vx, vy, yaw rate) + altitude lock
        self.lock = cfg.get('altitude_lock') if self.planar else None
        self.hold_z = float(os.environ['HOLD_Z']) if os.environ.get('HOLD_Z') else None
        INSTANCES.append(self)
        del INSTANCES[:-4]
        self.reset(seed=None, map_prior=None)

    def reset(self, *, seed, map_prior):
        self.h = self.policy.init_h(1, self.device)
        self.first = torch.ones(1, dtype=torch.bool, device=self.device)
        self.tick = 0
        self.target_yaw = torch.zeros((), device=self.device)
        self.velocity, self.w = None, 0.0

    @torch.no_grad()
    def __call__(self, observation):
        obs = {k: v.to(self.device) for k, v in observation.items()}
        if self.tick % self.decision_ticks == 0:
            packet = {k: obs[k][None] for k in ('ego', 'depth', 'dynamic', 'dynamic_valid')}
            goal = obs['goal'].float()
            self.last_seen = [[round(x, 2) for x in row[:2]] for row in obs['dynamic'][obs['dynamic_valid'].bool()].tolist()]   # world-frame relative xy (log only)
            if self.body:       # observation in the drone's heading frame (matches training with BODY=1)
                ego = packet['ego'].float().clone()
                yw = yaw_of(ego[:, 3:7]); c, sn = yw.cos(), yw.sin()
                ego[:, 7:10] = _rot(ego[:, 7:10], c, sn)
                p0 = packet['ego'][0, :3].float()
                goal = p0 + _rot((goal - p0)[None], c, sn)[0]
                ego[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=ego.device)
                dyn = packet['dynamic'].float().clone()
                dyn[..., 0:3] = _rot(dyn[..., 0:3], c[:, None], sn[:, None]); dyn[..., 3:6] = _rot(dyn[..., 3:6], c[:, None], sn[:, None])
                packet = dict(packet, ego=ego, dynamic=dyn)
            x = pack_observation(packet, goal, self.vmax, self.vzmax)
            mu, _, self.h = self.policy.step(x, self.h, self.first)
            self.first = torch.zeros_like(self.first)
            a = mu[0].clamp(-1, 1)
            if self.planar:
                a = torch.stack([a[0], a[1], torch.zeros_like(a[0]), a[2]])
            self.velocity = torch.cat([a[:2] * self.vmax, a[2:3] * self.vzmax])
            if self.body:       # body-frame command -> world frame (heading at the decision)
                yw0 = yaw_of(obs['ego'][3:7].float()[None])[0]
                self.velocity = torch.stack([yw0.cos() * self.velocity[0] - yw0.sin() * self.velocity[1],
                                             yw0.sin() * self.velocity[0] + yw0.cos() * self.velocity[1], self.velocity[2]])
            self.w = float(a[3]) * self.wmax
        self.last_goal = obs['goal'].float().tolist()
        v = self.velocity.clone()
        if self.lock is not None:
            v[2] = (self.lock['gain'] * (self.lock['z'] - obs['ego'][2].float())).clamp(-self.lock['vmax'], self.lock['vmax'])
        elif self.hold_z is not None:
            v[2] = (1.5 * (self.hold_z - obs['ego'][2].float())).clamp(-self.vzmax, self.vzmax)
        target = self.target_yaw + self.w * self.dt
        if self.lead is not None:
            now = yaw_of(obs['ego'][3:7].float())
            target = now + wrap(target - now).clamp(-float(self.lead), float(self.lead))
        self.target_yaw = wrap(target)
        self.tick += 1
        return v


def create(config):
    return MultiController(dict(config))
