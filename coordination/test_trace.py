"""The recorder must not change the shared runner's behavior (CPU, no Isaac).

  PYTHONPATH="$PWD/benchmark:$PWD" python -B -m unittest coordination.test_trace -v

Runs the shared mission_runner._episode on a small kinematic stand-in env
(real Mission scoring, fixed-yaw 160 deg / 4 m geometric peer slots) twice:
without and with coordination.trace installed. Not a performance result.
"""
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict

import mission_runner
from mission import Mission, Safety
from scenario import resolve

CONFIG = Path(__file__).resolve().parents[1] / 'benchmark/config'


def config(mode):
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        cfg = compose(config_name='coordination_open_multi',
                      overrides=[f'method.coordination.mode={mode}'])
    OmegaConf.resolve(cfg)
    return cfg


class KinematicEnv:
    def __init__(self, scenario, seconds):
        self.scenario, self.dt, self.device, self.batch_size = scenario, 1 / 62, 'cpu', (1,)
        self.pos = torch.tensor(scenario.bases, dtype=torch.float32)
        self.vel = torch.zeros_like(self.pos)
        self.previous_pose = self.pos.clone()
        self.path_m = torch.zeros(len(self.pos))
        self.safety = Safety()
        self.mission = Mission(scenario)
        self.mission.reset(self.pos.tolist())
        self.limit, self.ticks = int(seconds * 62), 0
        self._state()

    def _state(self):
        n = len(self.pos)
        self.root_state = torch.zeros(1, n, 13)
        self.root_state[0, :, :3] = self.pos
        self.root_state[0, :, 3] = 1
        self.root_state[0, :, 7:10] = self.vel

    def observation(self):
        n = len(self.pos)
        dynamic, valid = torch.zeros(1, n, 5, 10), torch.zeros(1, n, 5, dtype=torch.bool)
        for i in range(n):
            seen = []
            for j in range(n):
                rel = self.pos[j] - self.pos[i]
                d = float(rel.norm())
                if j != i and d <= 4 and abs(math.degrees(math.atan2(rel[1], rel[0]))) <= 80:
                    seen.append((d, j, rel))
            for s, (d, j, rel) in enumerate(sorted(seen)[:5]):
                dynamic[0, i, s] = torch.tensor([*rel, *self.vel[j], .5, .5, .1, d])
                valid[0, i, s] = True
        # Dynamic offsets above are measured from each UAV's world position in
        # this stand-in, so publish that same finite XYZ as the sensor origin.
        # Every valid dynamic slot is another controlled UAV in this fixture.
        sensor_origin_world = self.pos.unsqueeze(0).clone()
        object_type = valid.to(dtype=torch.int8)
        self._task3_sensor_origin_world = sensor_origin_world[0].clone()
        self._task3_object_type = object_type[0].clone()
        obs = dict(ego=self.root_state[:, :, :13].clone(), depth=torch.full((1, n, 17, 4), 4.),
                   hit=torch.zeros(1, n, 17, 4, dtype=torch.bool), dynamic=dynamic, dynamic_valid=valid,
                   object_type=object_type, sensor_origin_world=sensor_origin_world)
        return obs

    def td(self, done=False, truncated=False):
        return TensorDict({'agents': {'observation': self.observation()}, 'done': torch.tensor([[done]]),
                           'truncated': torch.tensor([[truncated]])}, (1,))

    def flight(self, ego, target_vel):
        self.vel = target_vel[0].clone()
        return torch.zeros(1, len(self.pos), 4)

    def step(self, action):
        previous = self.pos.clone()
        self.pos = self.pos + self.vel * self.dt
        self.path_m += (self.pos - previous).norm(dim=-1)
        self.ticks += 1
        self.mission.step(previous.tolist(), self.pos.tolist(), self.dt, self.ticks * self.dt, self.safety)
        self.previous_pose = self.pos.clone()
        self._state()
        truncated = self.mission.truncated or self.ticks >= self.limit
        return {'next': self.td(self.mission.terminated or truncated, truncated)}


def run(cfg, seconds=40.):
    scenario = resolve(cfg)
    env = KinematicEnv(scenario, seconds)
    args = SimpleNamespace(method='examples.benchmark_controller:create',
                           allocator='coordination.allocator:create', mode='eval')
    with torch.no_grad():
        return mission_runner._episode(args, cfg, env, env.flight, None, {'seed': 10000}, env.td()), env


class RecorderDoesNotChangeBehavior(unittest.TestCase):
    def test_same_outcome_and_complete_trace(self):
        from coordination.trace import install
        cfg = config('trajectory')
        plain, _ = run(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = install(Path(tmp) / 'traces')
            try:
                recorded, env = run(cfg)
            finally:
                recorder.uninstall()
            self.assertIs(mission_runner._step.__module__, 'mission_runner')
            self.assertEqual(plain, recorded)
            data = np.load(Path(tmp) / 'traces/seed10000.npz')
            meta = json.loads((Path(tmp) / 'traces/seed10000.json').read_text())
        steps = recorded['steps']
        self.assertGreater(recorded['completed_stations'], 0)
        self.assertEqual(len(data['t']), steps)
        self.assertEqual(data['truth'].shape, (steps, 4, 13))
        self.assertEqual(data['dynamic'].shape, (steps, 4, 5, 10))
        self.assertEqual(meta['unmatched_valid_slots'], 0)
        self.assertTrue(data['valid'].any())
        self.assertTrue(np.all((data['slot_uav'] >= 0) == data['valid']))
        sel = data['selection']
        self.assertTrue(np.all((sel >= -2) & (sel < 12)))
        self.assertTrue(np.all(sel[0] >= 0))          # every allocator chose at t=0
        self.assertTrue(np.array_equal(data['ego'][:, :, :3], data['truth'][:, :, :3]))
        self.assertEqual(meta['outcome'], recorded)
        self.assertEqual(len(meta['allocator_stats']), 4)
        self.assertIn('mission_runner.py', meta['shared_source_sha256'])


if __name__ == '__main__':
    unittest.main()
