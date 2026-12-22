"""CPU checks for the tsaiying navigation adapter (no simulator).

    PYTHONPATH="$PWD:$PWD/benchmark" python -B research/tsaiying_nav/test_adapter.py [CHECKPOINT ...]

1. Observation packing equals the training-time formulas (reference_env state, warehouse_env opaque slots,
   legacy LiDAR) plus the yaw features.
2. Action decoding equals the training-time ViewpointPPO + PlanarController arithmetic.
3. Goal updates: the goal frame is fixed per assigned goal, a new goal or waypoint resets it, reset() clears it,
   and instances are independent (one per UAV).
4. Strict load: a state dict with this contract loads; the 8-state reference NavRL checkpoint is rejected.
   Each CHECKPOINT given on the command line is strictly loaded and run once on a synthetic packet.
5. The research configuration files compose with Hydra without changing the canonical presets.
"""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import types

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmark')]
for name, attrs in (('omni_drones', {}), ('omni_drones.utils', {}),
                    ('omni_drones.utils.torchrl', {'RenderCallback': object}), ('wandb', {})):
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module
spec = importlib.util.spec_from_file_location('utils', ROOT / 'isaac-training/training/scripts/utils.py')
utils = importlib.util.module_from_spec(spec)
sys.modules['utils'] = utils
spec.loader.exec_module(utils)

from omegaconf import OmegaConf  # noqa: E402
from sensor import legacy_depth  # noqa: E402
from research.tsaiying_nav import adapter, policy_io  # noqa: E402

SENSOR = OmegaConf.load(ROOT / 'benchmark/config/sensor/reference.yaml')


def quaternion(yaw):
    return torch.tensor((math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)))


def packet(generator, yaw=0.3, goal=(6.5, 0., 1.2)):
    ego = torch.cat((torch.tensor((-3., 0.4, 1.17)), quaternion(yaw),
                     torch.randn(3, generator=generator) * .5, torch.randn(3, generator=generator) * .1))
    dynamic = torch.randn(5, 10, generator=generator)
    dynamic[:, 6:9] = .44
    dynamic[:, 9] = torch.rand(5, generator=generator) * 4
    valid = torch.tensor((True, False, True, False, False))
    depth = torch.rand(17, 4, generator=generator) * 4
    return dict(ego=ego, goal=torch.tensor(goal), depth=depth, hit=depth < 4,
                dynamic=dynamic, dynamic_valid=valid)


def training_inputs(obs, target_dir):
    """Training-time formulas (reference_env._compute_state_and_obs, warehouse_env canonical branch, run.py)."""
    pos, goal = obs['ego'][:3][None, None], obs['goal'][None, None]
    d2 = target_dir.clone()[None, None]
    d2[..., 2] = 0
    rpos = goal - pos
    distance = rpos.norm(dim=-1, keepdim=True)
    state = torch.cat((utils.vec_to_new_frame(rpos / distance, d2), rpos[..., :2].norm(dim=-1, keepdim=True),
                       rpos[..., 2:3], utils.vec_to_new_frame(obs['ego'][7:10][None, None], d2)), -1).squeeze(1)
    q = obs['ego'][3:7]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    state = torch.cat((state, torch.tensor([[math.cos(yaw), math.sin(yaw)]])), -1)
    rows = obs['dynamic'][None]
    rg = utils.vec_to_new_frame(rows[..., :3], d2)
    velocity = utils.vec_to_new_frame(rows[..., 3:6], d2)
    value = torch.cat((rg / rg.norm(dim=-1, keepdim=True).clamp_min(1e-6), rg[..., :2].norm(dim=-1, keepdim=True),
                       rg[..., 2:3], velocity, rows[..., 6:7] / .25 - 1, rows[..., 8:9]), -1)
    dynamic = torch.where(obs['dynamic_valid'][None, :, None], value, 0.)[:, None]
    lidar = legacy_depth(obs['depth'][None, None], SENSOR.max_range, SENSOR)
    return state, dynamic, lidar


def test_packing():
    g = torch.Generator().manual_seed(0)
    # In training the goal frame was +x, so world-yaw and goal-relative-yaw features coincide there.
    obs = packet(g)
    direction = torch.tensor((1., 0., 0.))
    td = policy_io.pack(obs, SENSOR, direction, yaw_frame='world')
    state, dynamic, lidar = training_inputs(obs, direction)
    o = td['agents', 'observation']
    torch.testing.assert_close(o['state'], state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o['dynamic_obstacle'], dynamic, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o['lidar'], lidar)
    torch.testing.assert_close(policy_io.pack(obs, SENSOR, direction, yaw_frame='goal')['agents', 'observation',
                                                                                        'state'], state, atol=1e-5, rtol=1e-5)
    # A rotated goal frame: the 8 NavRL features follow the training formula for that frame.
    direction = torch.tensor((.6, -.8, 0.))
    td = policy_io.pack(obs, SENSOR, direction, yaw_frame='goal')
    state, dynamic, _ = training_inputs(obs, direction)
    torch.testing.assert_close(td['agents', 'observation', 'state'][:, :8], state[:, :8], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(td['agents', 'observation', 'dynamic_obstacle'], dynamic, atol=1e-5, rtol=1e-5)
    relative = 0.3 - math.atan2(-.8, .6)
    torch.testing.assert_close(td['agents', 'observation', 'state'][0, 8:],
                               torch.tensor((math.cos(relative), math.sin(relative))), atol=1e-5, rtol=1e-5)
    assert (td['agents', 'observation', 'dynamic_obstacle'][0, 0, 1] == 0).all(), 'hidden slot must stay zero'
    print('PASS packing matches the training formulas')


def test_decoding():
    for normalized, direction, z in (((.9, .2, .7), (1., 0., 0.), 1.1), ((.1, .5, .5), (0., 1., 0.), 1.3),
                                     ((.5, 1., 0.), (-.6, .8, 0.), 1.2)):
        n = torch.tensor(normalized)
        d = torch.tensor(direction)
        out = policy_io.decode(n, d, torch.tensor(z), 1.2, .45)
        a = 2 * n - 1
        local = torch.tensor([[[a[0] * 1.2, a[1] * .8, 0.]]])
        world = utils.vec_to_world(local, d[None, None]).reshape(3)
        torch.testing.assert_close(out.velocity[:2], world[:2])
        assert abs(out.velocity[2].item() - max(-.45, min(.45, 1.5 * (1.2 - z)))) < 1e-6
        assert abs(out.yaw_target - a[2].item() * .5 * math.pi) < 1e-6
    print('PASS action decoding matches training (goal-frame xy, altitude hold, heading request)')


def fake_checkpoint(state_dim):
    """A randomly initialized state dict with the contract of a given state size."""
    adapter._bind_utils()
    from hydra import compose, initialize_config_dir
    from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec
    from reference_ppo import PPO

    with initialize_config_dir(config_dir=str(ROOT / 'isaac-training/training/cfg'), version_base=None):
        cfg = compose(config_name='train')
    cfg.algo.feature_extractor.dyn_obs_num = 5
    c = lambda *dims: UnboundedContinuousTensorSpec(dims)  # noqa: E731
    features = CompositeSpec(state=c(state_dim), lidar=c(1, 36, 4), direction=c(1, 3), dynamic_obstacle=c(1, 5, 10))
    policy = PPO(cfg.algo, CompositeSpec(agents=CompositeSpec(observation=features)).expand(1),
                 CompositeSpec(agents=CompositeSpec(action=c(3))).expand(1), 'cpu')
    path = Path(tempfile.mkdtemp()) / f'state{state_dim}.pt'
    torch.save(policy.state_dict(), path)
    return path


def test_goal_updates_and_instances(checkpoint):
    g = torch.Generator().manual_seed(1)
    a = adapter.create(dict(checkpoint=str(checkpoint), device='cpu'))
    b = adapter.create(dict(checkpoint=str(checkpoint), device='cpu'))
    assert a.policy is b.policy, 'weights are shared read-only; state is per instance'
    obs = packet(g, goal=(-0.5, 0., 1.2))
    v = a(obs)
    assert v.shape == (3,) and v.isfinite().all()
    first = a.direction.clone()
    moved = dict(obs, ego=obs['ego'].clone())
    moved['ego'][1] += 1.0                      # lateral drift: the goal frame must not rotate
    a(moved)
    torch.testing.assert_close(a.direction, first)
    a(dict(moved, goal=torch.tensor((2., 2.6, 1.2))))   # a new waypoint: new frame from the current position
    expected = policy_io.goal_direction(moved['ego'], torch.tensor((2., 2.6, 1.2)))
    torch.testing.assert_close(a.direction, expected)
    assert a.log['goal_updates'] == 2 and b.direction is None and b.log['steps'] == 0
    a.reset(seed=10000, map_prior=None)
    assert a.direction is None and a.goal is None and a.log['seed'] == 10000
    c = adapter.create(dict(checkpoint=str(checkpoint), device='cpu', direction_mode='current'))
    c(obs)
    c(moved)
    torch.testing.assert_close(c.direction, policy_io.goal_direction(moved['ego'], moved['goal']))
    print('PASS goal frame per assigned goal, waypoint updates, reset and independent per-UAV instances')


def test_strict_load(checkpoint):
    adapter.load_policy(checkpoint, torch.device('cpu'))
    reference = ROOT / 'quick-demos/ckpts/navrl_checkpoint.pt'
    try:
        adapter._POLICIES.clear()
        adapter.load_policy(reference, torch.device('cpu'))
    except RuntimeError as error:
        assert 'size mismatch' in str(error), error
        print('PASS strict load; the 8-state reference NavRL checkpoint is rejected (size mismatch)')
    else:
        raise AssertionError('reference checkpoint should not load into the 10-state contract')


def test_real_checkpoints(paths):
    g = torch.Generator().manual_seed(2)
    for path in paths:
        adapter._POLICIES.clear()
        controller = adapter.create(dict(checkpoint=path, device='cpu'))
        obs = packet(g, yaw=0., goal=(-0.5, 0., 1.2))
        obs['ego'][:3] = torch.tensor((-4.4, 0., 1.2))
        obs['ego'][7:] = 0
        obs['depth'][:] = 4.
        obs['dynamic_valid'][:] = False
        velocity = controller(obs)
        print(f'PASS strict load + inference {path}: velocity={velocity.tolist()} '
              f'yaw_target_requested={controller.last_yaw_target:.3f}')


def test_configs():
    from hydra import compose, initialize_config_dir
    from scenario import resolve, apply_overrides

    config_dir = str(ROOT / 'benchmark/config')
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        canonical = compose(config_name='benchmark', overrides=['scenario=warehouse_single'])
        for name, movers, layout in (('tsaiying_nav_s0', 5, 'open'), ('tsaiying_nav_s1', 5, 'warehouse')):
            config = compose(config_name=name)
            for group in ('sensor', 'simulation', 'limits', 'evaluation', 'information'):
                assert config[group] == canonical[group], (name, group)
            assert config.scenario.num_scripted_obstacles == movers and config.scenario.layout == layout, name
            assert config.method.yaw_mode == 'hold' and config.method.direction_mode == 'assigned'
            scenario = resolve(config)
            assert scenario.num_controlled_uavs == 1 and len(scenario.stations) == 1
        # The shared-runner command line reaches the same S0 scenario with an override.
        s0 = resolve(apply_overrides(compose(config_name='benchmark', overrides=['scenario=open_single']),
                                     ['scenario.num_scripted_obstacles=5']))
        assert s0.num_scripted_obstacles == 5 and s0.layout == 'open'
    print('PASS research configs compose and keep the canonical sensor, timing, limits and information')


def main():
    checkpoint = fake_checkpoint(policy_io.STATE_DIM)
    test_packing()
    test_decoding()
    test_goal_updates_and_instances(checkpoint)
    test_strict_load(checkpoint)
    test_configs()
    test_real_checkpoints(sys.argv[1:])
    print('ALL PASS')


if __name__ == '__main__':
    main()
