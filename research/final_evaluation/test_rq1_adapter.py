"""CPU checks against the uploaded RQ1 S1 inference contract."""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'benchmark'))

from research.rq1_active_obs.isaac_train import mission_adapter
from research.rq1_active_obs.isaac_train.s1_obs import pack_observation, wrap
from .run_missions import navigation_method


class RQ1MissionAdapterTest(unittest.TestCase):
    def test_uploaded_checkpoints_and_independent_goal_state(self):
        paths = sorted((ROOT / 'research/rq1_active_obs/checkpoints/rq1_ckpt_20261221').glob('*.pt'))
        self.assertTrue(paths)
        observation = dict(
            ego=torch.tensor([-6.5, 0., 1.2, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]),
            goal=torch.tensor([6.5, 0., 1.2]), depth=torch.full((17, 4), 4.),
            dynamic=torch.zeros(5, 10), dynamic_valid=torch.zeros(5, dtype=torch.bool),
        )
        for path in paths:
            with self.subTest(checkpoint=path.name):
                self.assertEqual(navigation_method(path),
                                 'research.rq1_active_obs.isaac_train.mission_adapter:create')
                a = mission_adapter.create({'checkpoint': str(path), 'device': 'cpu'})
                b = mission_adapter.create({'checkpoint': str(path), 'device': 'cpu'})
                self.assertIs(a.policy, b.policy)
                packet = {key: observation[key][None] for key in
                          ('ego', 'depth', 'dynamic', 'dynamic_valid')}
                features = pack_observation(packet, observation['goal'], a.vmax, a.vzmax)
                with torch.no_grad():
                    mean, _, _ = a.policy.step(features, a.h, a.first)
                action = mean[0].clamp(-1, 1)
                result = a(observation)
                expected_velocity = torch.cat((action[:2] * a.vmax, action[2:3] * a.vzmax))
                torch.testing.assert_close(result['velocity'], expected_velocity)
                torch.testing.assert_close(result['target_yaw'], wrap(action[3] * a.wmax * a.dt))
                b(dict(observation, goal=torch.tensor([-6.5, 4.4, 1.2])))
                self.assertFalse(torch.equal(a.h, b.h))
                self.assertNotEqual(a.h.data_ptr(), b.h.data_ptr())
                a.reset(seed=10000, map_prior=None)
                self.assertEqual(a.tick, 0)
                self.assertFalse(bool(a.h.any()))
                self.assertEqual(float(a.target_yaw), 0.)


if __name__ == '__main__':
    unittest.main()
