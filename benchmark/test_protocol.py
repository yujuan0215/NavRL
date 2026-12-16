"""Isaac-free regression tests for sensor and controller contracts."""
import math
import unittest
from types import SimpleNamespace

import torch

from layout import episode_outcomes, motion_state, segment_box
from controllers import limit_velocity
from sensor import angle_axes, legacy_depth, pattern, rotate_yaw, sense
from examples.benchmark_controller import create

ANGLES = SimpleNamespace(horizontal=(-80, 80, 10), vertical=(-10, 0, 10, 20))


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        _, rays = pattern(ANGLES, 'cpu')
        self.rays = rays[None]
        self.origin = torch.zeros(1, 3)
        self.empty = torch.full((1, 68), torch.inf)

    def sample(self, centers, static=None, condition='opaque', width=0.44):
        centers = torch.as_tensor(centers, dtype=torch.float32)
        velocity = torch.ones_like(centers)
        return sense(self.origin, self.rays, self.empty if static is None else static,
                     centers, velocity, width, 4., condition)

    def test_ray_grid_and_rotation(self):
        self.assertEqual(self.rays.shape, (1, 68, 3))
        azimuth = torch.atan2(self.rays[0,:,1], self.rays[0,:,0]).rad2deg().view(17,4)
        self.assertTrue(torch.allclose(azimuth[:,0], torch.arange(-80,81,10).float(), atol=1e-5))
        elevation = self.rays[0,:,2].asin().rad2deg().view(17,4)
        self.assertTrue(torch.allclose(elevation[0], torch.tensor(ANGLES.vertical).float()))
        s = math.sqrt(.5)
        rotated = rotate_yaw(self.rays, torch.tensor([[s, 0., 0., s]]))
        self.assertTrue(torch.allclose(rotated[0,33], torch.tensor([0.,1.,0.]), atol=1e-6))

    def test_full_circle_rear_visibility_and_seam(self):
        profile = SimpleNamespace(horizontal=(-180, 180, 10), vertical=ANGLES.vertical)
        azimuth, elevation = angle_axes(profile, 'cpu')
        self.assertEqual(azimuth.tolist(), list(range(-180, 180, 10)))
        _, rays = pattern(profile, 'cpu')
        self.assertEqual(rays.unique(dim=0).shape, (144, 3))
        center = torch.tensor([[-2., 0., 0.]])
        self.assertFalse(self.sample(center)[3].any())
        static = torch.full((1, 144), torch.inf)
        depth, hit, rows, valid = sense(self.origin, rays[None], static, center, center, .44, 4., 'opaque')
        self.assertTrue(valid.item())
        self.assertEqual(rows[0, 0, :3].tolist(), [-2., 0., 0.])
        occluded = sense(self.origin, rays[None], torch.where(hit, 1., static),
                         center, center, .44, 4., 'opaque')
        self.assertFalse(occluded[3].any())
        packed = legacy_depth(depth.reshape(36, 4), 4., profile)
        self.assertGreater(packed[18, 1], 0.)
        self.assertEqual(packed[0, 1], 0.)

        # A non-centered fan and a changed elevation count invalidate the demo's old indices.
        grid = SimpleNamespace(horizontal=(-30, 90, 15), vertical=(0, 10))
        azimuth, elevation = angle_axes(grid, 'cpu')
        depth = torch.full((9, 2), 4.)
        depth[2, 0] = .5
        controller = create({})
        action = controller(dict(depth=depth, azimuth_deg=azimuth, elevation_deg=elevation,
                                 ego=torch.zeros(13), goal=torch.tensor([1., 0., 0.])))
        self.assertTrue((action == 0).all())

    def test_checkpoint_grid_mismatches(self):
        for horizontal, vertical, shape in (
            ((-180, 180, 5), ANGLES.vertical, (72, 4)),
            ((-80, 80, 10), (-15, 0, 10, 20), (17, 4)),
            ((-80, 80, 10), (0., 10.), (17, 2)),
        ):
            cfg = SimpleNamespace(horizontal=horizontal, vertical=vertical)
            with self.subTest(grid=cfg), self.assertRaisesRegex(ValueError, 'legacy PPO checkpoint'):
                legacy_depth(torch.ones(shape), 4., cfg)
        with self.assertRaisesRegex(ValueError, 'does not match sensor grid'):
            legacy_depth(torch.ones(36, 4), 4., ANGLES)

    def test_clear_partial_and_static_occlusion(self):
        center = [[2.,0.,0.]]
        depth, hit, rows, valid = self.sample(center)
        self.assertTrue(valid.item())
        self.assertTrue(hit.any())
        self.assertAlmostEqual(rows[0,0,-1].item(), 1.78, places=5)
        static = torch.where(hit, .8, torch.inf)
        opaque = self.sample(center, static)
        self.assertFalse(opaque[3].any())
        self.assertTrue((opaque[2] == 0).all())
        transparent = self.sample(center, static, 'transparent_dynamic')
        self.assertTrue(transparent[3].any())
        self.assertTrue(torch.equal(opaque[0], transparent[0]))
        static[0,33] = torch.inf
        self.assertTrue(self.sample(center, static)[3].any())

    def test_moving_occlusion(self):
        for condition in ('opaque', 'transparent_dynamic'):
            _, _, rows, valid = self.sample([[3.,0.,0.],[1.,0.,0.]], condition=condition)
            self.assertEqual(valid.tolist(), [[True, False]])
            self.assertEqual(rows[0,0,0].item(), 1.)
            self.assertTrue((rows[0,1] == 0).all())

    def test_boundary_and_discrete_miss(self):
        for ray in (0, 3, 64, 67):
            center = self.rays[0,ray]*3
            self.assertTrue(self.sample([center.tolist()], width=.05)[3].any())
        angle = math.radians(5)
        for center in ([3*math.cos(angle),3*math.sin(angle),0.], [4.3,0.,0.],
                       [1.,0.,1.], [-1.,0.,0.]):
            self.assertFalse(self.sample([center], width=.05)[3].any())
        self.assertTrue(self.sample([[4.125,0.,0.]], width=.25)[3].any())

    def test_command_limits(self):
        command = limit_velocity(torch.tensor([[3., 4., -2.], [0., 0., .1]]), 1.3, .45)
        self.assertTrue(torch.allclose(command, torch.tensor([[.78, 1.04, -.45], [0., 0., .1]])))

    def test_replay_and_terminal_precedence(self):
        center = torch.tensor([[0., 2., 1.2]])
        amplitude = torch.tensor([[0., 3., .1]])
        phase, frequency = torch.tensor([.5]), torch.tensor([.7])
        original = motion_state(center, amplitude, phase, frequency, 1.)
        replay = motion_state(center, amplitude, torch.tensor(phase.tolist()), torch.tensor(frequency.tolist()), 1.)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, replay)))
        self.assertTrue(segment_box(torch.tensor([-2.,0.,0.]), torch.tensor([2.,0.,0.]),
                                    torch.full((3,), -.2), torch.full((3,), .2)))
        collision = torch.tensor([[True], [False], [False]])
        success, timeout = episode_outcomes(collision, torch.tensor([[.1],[.1],[1.]]), .4,
                                            torch.tensor([1600,1600,1600]), 1600)
        self.assertEqual(success.flatten().tolist(), [False, True, False])
        self.assertEqual(timeout.flatten().tolist(), [False, False, True])

    def test_legacy_padding_and_example(self):
        depth, hit, rows, valid = self.sample([[2., 0., 0.]])
        depth, hit = depth.reshape(17,4), hit.reshape(17,4)
        legacy = legacy_depth(depth, 4., ANGLES)
        self.assertEqual(legacy.shape, (36,4))
        self.assertTrue(torch.equal(legacy[0], 4-depth[8]))
        self.assertTrue((legacy[9:28] == 0).all())
        controller = create({'speed': 0.7})
        controller.reset(seed=10000, map_prior=None)
        action = controller(dict(depth=depth, hit=hit, dynamic=rows[0],
                                 dynamic_valid=valid[0], ego=torch.zeros(13),
                                 goal=torch.tensor([1.,0.,0.])))
        self.assertTrue(torch.allclose(action, torch.tensor([.7,0.,0.])))


if __name__ == '__main__':
    unittest.main()
