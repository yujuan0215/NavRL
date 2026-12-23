"""CPU checks for coordination.perturb (no Isaac).

  PYTHONPATH="$PWD/benchmark:$PWD" python -B -m unittest coordination.test_perturb -v
"""
import unittest

import numpy as np

from coordination.perturb import DelayedStart, seed_durations, start_delays
from coordination.test_coordination import BASE_POSITIONS, HZ, MissionView, method, packet, stations


class Perturbations(unittest.TestCase):
    def test_durations_per_seed(self):
        a, b = seed_durations(10000), seed_durations(10001)
        self.assertEqual(a, seed_durations(10000))
        self.assertEqual(len(a), 12)
        self.assertTrue(set(a) <= {3.0, 5.0, 7.0})
        self.assertNotEqual(a, b)
        self.assertEqual(len({tuple(seed_durations(s)) for s in range(10000, 10012)}), 12)

    def test_delays(self):
        d = start_delays(10000, 4, 8.0)
        self.assertEqual(d, start_delays(10000, 4, 8.0))
        self.assertTrue(all(0 <= x <= 8 for x in d))
        one = start_delays(10000, 4, 8.0, 'one')
        self.assertEqual(sum(x > 0 for x in one), 1)
        with self.assertRaises(ValueError):
            start_delays(1, 4, 8.0, 'some')

    def test_wrapper_hovers_then_follows_inner(self):
        cfg = method('none', opening='partition', team_size=4)
        cfg['perturbation'] = dict(start_delay_max_s=8.0)
        for uav in range(1, 5):
            a = DelayedStart(cfg)
            a.reset(seed=10003)
            delay = start_delays(10003, 4, 8.0)[uav - 1]
            here = BASE_POSITIONS[uav - 1]
            out = [a(MissionView(uav, here, stations()), packet(here)) for _ in range(int(10 * HZ))]
            cut = int(np.ceil(delay * HZ - 1e-9))
            self.assertTrue(all(c is None for c in out[:cut]))
            self.assertTrue(all(c == a.stats()['route'][0] for c in out[cut:]), uav)
            self.assertEqual(a.inner.calls, len(out))          # inner clock never paused
            self.assertEqual(a.stats()['start_delay_s'], delay)
        with self.assertRaises(ValueError):
            DelayedStart({**cfg, 'perturbation': {'delay': 1}})


if __name__ == '__main__':
    unittest.main()
