"""CPU checkpoint shape/load/inference check, without launching the simulator."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types

import torch
from torchrl.data import Composite, Unbounded
from torchrl.envs.utils import ExplorationType, set_exploration_type

from sensor import legacy_depth

ROOT = Path(__file__).resolve().parents[1]


def main():
    # The evaluation/video helpers in utils are unused by this inference test.
    module = types.ModuleType('omni_drones.utils.torchrl')
    module.RenderCallback = object
    sys.modules[module.__name__] = module
    sys.modules['wandb'] = types.ModuleType('wandb')
    spec = importlib.util.spec_from_file_location('utils', ROOT/'isaac-training/training/scripts/utils.py')
    utils = importlib.util.module_from_spec(spec)
    sys.modules['utils'] = utils
    spec.loader.exec_module(utils)
    from reference_ppo import PPO, load_checkpoint
    from mission_runner import _ppo
    from navigation import ppo_inputs
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT/'isaac-training/training/cfg'), version_base=None):
        cfg = compose(config_name='train')
    with initialize_config_dir(config_dir=str(ROOT/'benchmark/config'), version_base=None):
        profile = compose(config_name='research_160').sensor
        full_circle = compose(config_name='research_360').sensor
    cfg.algo.actor.action_limit = 1.2
    fields = Composite(
        lidar=Unbounded(shape=(1, 1, 36, 4)),
        state=Unbounded(shape=(1, 8)),
        dynamic_obstacle=Unbounded(shape=(1, 1, 5, 10)),
        direction=Unbounded(shape=(1, 1, 3)), shape=(1,),
    )
    observations = Composite(agents=Composite(observation=fields, shape=(1,)), shape=(1,))
    actions = Composite(agents=Composite(action=Unbounded(shape=(1, 3)), shape=(1,)), shape=(1,))
    policy = PPO(cfg.algo, observations, actions, 'cpu')
    checkpoint = ROOT/'quick-demos/ckpts/navrl_checkpoint.pt'
    load_checkpoint(policy, checkpoint, 'cpu')
    td = observations.zero()
    td['agents','observation','direction'][0,0,0] = 1
    depth = torch.full((1,1,17,4), 4.)
    td['agents','observation','lidar'] = legacy_depth(depth, 4., profile)
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        action = policy(td)['agents','action']
    assert action.numel() == 3 and action.isfinite().all(), (action.shape, action)
    shared = _ppo(cfg, checkpoint, 'cpu')
    packet = dict(ego=torch.tensor([0., 0., 1.2, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]),
                  goal=torch.tensor([0., 0., 1.2]), depth=depth[0, 0],
                  dynamic=torch.zeros(5, 10), dynamic_valid=torch.zeros(5, dtype=torch.bool))
    with torch.no_grad(), set_exploration_type(ExplorationType.MEAN):
        shared_action = shared(ppo_inputs(packet, profile))['agents', 'action']
        full_depth = torch.full((36, 4), 4.)
        full_depth[0, 1] = 2.
        full_input = ppo_inputs(dict(packet, depth=full_depth), full_circle)
        assert full_input['agents','observation','lidar'][0, 0, 18, 1] == 2.
        full_action = shared(full_input)['agents', 'action']
    torch.testing.assert_close(action, shared_action)
    assert full_action.numel() == 3 and full_action.isfinite().all()
    with TemporaryDirectory() as directory:
        incompatible = Path(directory) / 'incompatible.pt'
        torch.save({'unknown_parameter': torch.zeros(1)}, incompatible)
        try:
            load_checkpoint(shared, incompatible, 'cpu')
        except ValueError as exc:
            assert 'incompatible with the reference policy' in str(exc)
        else:
            raise AssertionError('strict loading accepted incompatible checkpoint keys')
    print('PASS: strict PPO checkpoint load and 160- and 360-degree adapter inference (CPU)')


if __name__ == '__main__':
    main()
