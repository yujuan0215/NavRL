"""tsaiying's NavRL PPO (planar velocity + yaw) as a shared-benchmark local navigation method.

    --method research.tsaiying_nav.adapter:create --override method.checkpoint=/path/to/policy.pt

One instance per controlled UAV (the shared runners call the factory per UAV and per episode). Each instance
keeps only its own state: the goal frame of its currently assigned goal or waypoint, and a short log.
Station allocation, mission progress and other UAVs' goals are outside this module.

Information: the instance reads only the legal per-UAV packet (ego, depth, hit, dynamic, dynamic_valid, goal).
The checkpoint's actor and critic were trained on the same canonical opaque inputs (shared feature extractor),
so no privileged input is needed or available here.

Yaw: the checkpoint also outputs an absolute heading target (a2 * pi / 2 rad). The shared interface carries three
world velocity components and the Lee controller holds the current yaw, so the request is logged and NOT applied
(``yaw_mode: hold``). With the +x start heading this is close to the trained operating point whenever the policy
commands a small heading; otherwise it differs (the original ``fixed_yaw`` condition forced a2 = 0).
"""
import os
from pathlib import Path

import torch

from .policy_io import ACTION_DIM, STATE_DIM, YAW_TARGET_SCALE, decode, goal_direction, pack, yaw_of

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULTS = dict(
    checkpoint=None,          # required: method.checkpoint or $TSAIYING_NAV_CHECKPOINT
    device=None,              # default: cuda if available
    yaw_frame='goal',         # 'goal' | 'world' heading features, see policy_io.heading_features
    direction_mode='assigned',  # 'assigned': goal frame fixed per goal (training); 'current': recomputed per call
    altitude_target=1.2,      # m, training altitude hold
    vertical_limit=0.45,      # m/s, canonical vertical envelope
    decision_ticks=1,         # act every N calls and hold the command in between (altitude hold and yaw integration still run every call)
    yaw_rate_max=0.8, yaw_lead_max=0.3, yaw_dt=1. / 62.,   # yaw_mode='rate' (yujuan's rq1_yaw contract)
    yaw_mode='hold',          # 'hold': shared XYZ interface (yaw dropped). 'command': publish TARGET_YAW for run_yaw.py (research-side launcher)
    goal_change_tolerance=1e-3,  # m, a goal moved by more than this is a new goal
)
_POLICIES = {}
TARGET_YAW = [0.]   # world heading target (rad) of the latest call; read by run_yaw.py when yaw_mode == 'command' (single UAV)


def _bind_utils():
    """Make the NavRL training utilities importable as ``utils`` (the runner already binds them)."""
    import sys
    if 'utils' in sys.modules:
        return
    import importlib.util
    path = REPO / 'isaac-training/training/scripts/utils.py'
    spec = importlib.util.spec_from_file_location('utils', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['utils'] = module
    spec.loader.exec_module(module)


def load_policy(checkpoint, device):
    """Strict load into the unchanged NavRL PPO with this checkpoint's input/output sizes."""
    key = (str(Path(checkpoint).resolve()), str(device))
    if key in _POLICIES:
        return _POLICIES[key]
    _bind_utils()
    from hydra import compose, initialize_config_dir
    from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec
    from reference_ppo import PPO

    with initialize_config_dir(config_dir=str(REPO / 'isaac-training/training/cfg'), version_base=None):
        cfg = compose(config_name='train')
    cfg.algo.feature_extractor.dyn_obs_num = 5

    def continuous(*dims):
        return UnboundedContinuousTensorSpec(dims, device=device)

    features = CompositeSpec(state=continuous(STATE_DIM), lidar=continuous(1, 36, 4),
                             direction=continuous(1, 3), dynamic_obstacle=continuous(1, 5, 10))
    obs_spec = CompositeSpec(agents=CompositeSpec(observation=features)).expand(1)
    action_spec = CompositeSpec(agents=CompositeSpec(action=continuous(ACTION_DIM))).expand(1)
    policy = PPO(cfg.algo, obs_spec, action_spec, device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    memory = {k: state.pop(k) for k in [k for k in state if k.startswith(('gru.', 'mem_proj.'))]}
    policy.load_state_dict(state, strict=True)
    if memory:   # optional residual GRU memory (train_s0_v5_gru.py): out = feature + mem_proj(GRU(feature, h))
        width = memory['gru.weight_hh'].shape[1]
        gru, proj = torch.nn.GRUCell(width, width).to(device), torch.nn.Linear(width, width).to(device)
        gru.load_state_dict({k[4:]: v for k, v in memory.items() if k.startswith('gru.')})
        proj.load_state_dict({k[9:]: v for k, v in memory.items() if k.startswith('mem_proj.')})
        policy.memory = (gru, proj)
    # PPO overrides train(batch), so nn.Module.eval() is unusable; the network has no dropout or batch norm.
    _POLICIES[key] = policy
    return policy


def _sensor():
    from omegaconf import OmegaConf
    return OmegaConf.load(REPO / 'benchmark/config/sensor/reference.yaml')


class TsaiyingNavController:
    def __init__(self, config):
        self.config = {**DEFAULTS, **{k: v for k, v in dict(config).items() if v is not None}}
        checkpoint = self.config['checkpoint'] or os.environ.get('TSAIYING_NAV_CHECKPOINT')
        if not checkpoint:
            raise ValueError('set method.checkpoint or TSAIYING_NAV_CHECKPOINT')
        if self.config['yaw_mode'] not in ('hold', 'command', 'rate'):
            raise ValueError('yaw_mode must be hold, command or rate')
        if self.config['direction_mode'] not in ('assigned', 'current'):
            raise ValueError('direction_mode must be assigned or current')
        device = self.config['device'] or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)
        self.policy = load_policy(checkpoint, self.device)
        self.sensor = _sensor()
        self.reset(seed=None, map_prior=None)

    def reset(self, *, seed, map_prior):
        # map_prior is deliberately ignored: the local policy uses its assigned goal and the sensor packet only.
        self.goal = None
        self.direction = None
        self.hidden = None
        self.target_yaw = 0.
        self.tick = 0
        self.cached = None
        self.log = dict(seed=seed, goal_updates=0, steps=0, yaw_target_requested_abs_sum=0.)

    def _update_goal(self, ego, goal):
        changed = self.goal is None or (goal - self.goal).norm() > self.config['goal_change_tolerance']
        if changed:
            self.goal = goal.clone()
            self.log['goal_updates'] += 1
        if changed or self.config['direction_mode'] == 'current':
            self.direction = goal_direction(ego, goal)

    @torch.no_grad()
    def __call__(self, observation):
        obs = {key: value.to(self.device) for key, value in observation.items()}
        ego, goal = obs['ego'].float(), obs['goal'].float()
        self._update_goal(ego, goal)
        if self.cached is None or self.tick % int(self.config['decision_ticks']) == 0:
            self.cached = self._decide(obs)
        self.tick += 1
        out = decode(self.cached, self.direction, ego[2],
                     float(self.config['altitude_target']), float(self.config['vertical_limit']))
        self.log['steps'] += 1
        self.log['yaw_target_requested_abs_sum'] += abs(out.yaw_target)
        self.last_yaw_target = out.yaw_target
        self._apply_yaw(out, ego)
        return out.velocity

    def _decide(self, obs):
        from torchrl.envs.utils import ExplorationType, set_exploration_type
        td = pack(obs, self.sensor, self.direction, self.config['yaw_frame'])
        with set_exploration_type(ExplorationType.MEAN):
            self.policy.feature_extractor(td)
            memory = getattr(self.policy, 'memory', None)
            if memory is not None:
                feature = td['_feature']
                if self.hidden is None:
                    self.hidden = torch.zeros_like(feature)
                self.hidden = memory[0](feature, self.hidden)
                td['_feature'] = feature + memory[1](self.hidden)
            self.policy.actor(td)
        return td['agents', 'action_normalized']

    def _apply_yaw(self, out, ego):
        if self.config['yaw_mode'] == 'command':
            TARGET_YAW[0] = out.yaw_target
        elif self.config['yaw_mode'] == 'rate':   # a2 in [-1, 1] is a yaw rate; integrate per tick, keep within lead of the measured yaw
            import math
            now = yaw_of(ego[3:7])
            target = self.target_yaw + (out.yaw_target / YAW_TARGET_SCALE) * float(self.config['yaw_rate_max']) * float(self.config['yaw_dt'])
            lead = float(self.config['yaw_lead_max'])
            delta = math.atan2(math.sin(target - now), math.cos(target - now))
            target = now + max(-lead, min(lead, delta))
            self.target_yaw = math.atan2(math.sin(target), math.cos(target))
            TARGET_YAW[0] = self.target_yaw


def create(config):
    return TsaiyingNavController(config)
