"""Isaac-free coverage for the shared scenario, mission, and sensing contracts."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import torch
from tensordict import TensorDict

from contacts import PeerContacts, has_collider_contact
from mission import Mission, Safety, minimum_separation, time_limit_reached
from mission_runner import _episode
from navigation import WaypointFollower, ppo_inputs
from planner import GlobalPlanner, REFERENCE_ALTITUDE
from run import main
from scenario import PRESETS, apply_overrides, resolve
from sensor import box_distances, pattern, peer_surface_distances, visible_surfaces


def config(preset):
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / 'config'), version_base=None):
        return compose(config_name='benchmark', overrides=[f'scenario={preset}'])


class ProfileTest(unittest.TestCase):
    def validate(self, *args, error=None):
        output, stderr = StringIO(), StringIO()
        with patch('sys.argv', ['benchmark/run.py', 'validate', *args]), redirect_stdout(output), redirect_stderr(stderr):
            if error:
                with self.assertRaises(SystemExit) as raised:
                    main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(error, stderr.getvalue())
                return
            main()
        return json.loads(output.getvalue())

    def test_profile_selection_and_precedence(self):
        default = self.validate()
        self.assertEqual(default, self.validate('--config', 'benchmark'))
        self.assertEqual(default['evaluation_type'], 'canonical_benchmark')
        self.assertEqual(default['profile'], 'reference')
        self.assertEqual(self.validate('--config', 'research_360')['profile'], 'reference')
        profiles = (('research_160', (17, 4)), ('research_360', (36, 4)))
        for (name, shape), preset in product(profiles, PRESETS):
            with self.subTest(profile=name, scenario=preset):
                result = self.validate('--config', name, '--scenario', preset, '--method', 'ppo')
                self.assertEqual(result['profile'], preset)
                self.assertEqual(result['evaluation_type'], 'custom_experiment')
                self.assertEqual(result['sensor']['native_depth_shape'], list(shape))
                self.assertEqual(result['sensor']['total_rays'], shape[0] * shape[1])
        result = self.validate('--config', 'research_360', '--scenario', 'warehouse_single',
                               '--override', 'sensor.max_range=6', '--override', 'sensor.vertical=[-5.5,0,10]')
        self.assertEqual(result['sensor']['max_range_m'], 6)
        self.assertEqual(result['sensor']['native_depth_shape'], [36, 3])

    def test_profile_validation_errors_and_legacy_variants(self):
        self.validate('--config', '../benchmark', error='must be a profile name')
        self.validate('--config', 'missing', error='no profile')
        self.validate('--override', 'sensor.horizontal=[-180,180,10]', error='canonical LiDAR angles')
        self.validate('--scenario', 'warehouse_single', '--override', 'sensor.max_range=6',
                      error='canonical LiDAR range')
        for override, error in (
            ('sensor.horizontal=[-180,180,0]', 'positive interval'),
            ('sensor.horizontal=[-180,180,7]', 'divide the span'),
            ('sensor.vertical=[-90,0,20]', 'strictly between'),
            ('sensor.vertical=[0,0,20]', 'increasing elevations'),
            ('sensor.max_range=0', 'positive finite range'),
            ('sensor.slots=6', 'shared dynamic observation interface'),
            ('protocol=historical', 'opaque ray-based sensing protocol'),
        ):
            with self.subTest(override=override):
                self.validate('--config', 'research_360', '--override', override, error=error)
        self.validate('--config', 'research_360', '--method', 'ppo',
                      '--override', 'sensor.horizontal=[-180,180,5]', error='legacy PPO checkpoint')
        for override in ('sensor.max_range=6', 'sensor.condition=transparent_dynamic', 'protocol=historical'):
            self.assertEqual(self.validate('--override', override)['evaluation_type'], 'legacy_variant')


class ScenarioTest(unittest.TestCase):
    def test_presets_and_independent_axes(self):
        presets = [('open', 1, 0, 1), ('warehouse', 1, 5, 1),
                   ('open', 4, 0, 12), ('warehouse', 4, 0, 12)]
        for name, (layout, team, obstacles, stations) in zip(PRESETS, presets):
            given = resolve(config(name))
            self.assertEqual((given.layout, len(given.bases), given.num_scripted_obstacles,
                              len(given.stations)), (layout, team, obstacles, stations))
            self.assertEqual(given.max_episode_time_s, 120.0 if team == 4 else 1600 / 62)
            self.assertEqual(given.return_to_base, team == 4)
            self.assertEqual(given.station_service_durations_s, None if team == 4 else (0.,))
        base_cfg = config('open_single')
        expected = {}
        for layout, team, scripted, count in product(('open', 'warehouse'), (1, 4), (0, 5), (1, 4, 8, 12)):
            overrides = [f'scenario.layout={layout}', f'scenario.num_controlled_uavs={team}',
                         f'scenario.num_scripted_obstacles={scripted}', f'scenario.num_stations={count}']
            resolved = resolve(apply_overrides(base_cfg, overrides))
            self.assertEqual((resolved.layout, len(resolved.bases), resolved.num_scripted_obstacles,
                              len(resolved.stations)), (layout, team, scripted, count))
            self.assertFalse(resolved.return_to_base)
            self.assertEqual(resolved.stations, expected.setdefault(count, resolved.stations))
            self.assertEqual(resolved.bases[0], (-6.5, 0., 1.2))
            self.assertEqual(len(resolved.nominal_map.shelves), 12 if layout == 'warehouse' else 0)
        self.assertEqual(expected[1], ((6.5, 0., 1.2),))
        self.assertEqual(expected[4], expected[12][:4])

    def test_alias_invalid_values_and_station_durations(self):
        base_cfg = config('open_single')
        self.assertEqual(resolve(apply_overrides(base_cfg, ['scenario.num_scripted_uavs=5'])).num_scripted_obstacles, 5)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            apply_overrides(base_cfg, ['scenario.num_scripted_uavs=5', 'scenario.num_scripted_obstacles=0'])
        for invalid in ('num_stations=2', 'num_controlled_uavs=5', 'num_scripted_obstacles=4', 'layout=forest',
                        'max_episode_time_s=0', 'station_service_durations_s=[-1]', 'shelf_x=[0]'):
            with self.assertRaises(ValueError):
                resolve(apply_overrides(base_cfg, ['scenario.' + invalid]))
        shared = resolve(apply_overrides(base_cfg, [
            'scenario.num_stations=4', 'scenario.station_service_durations_s=[0,0.5,2,3]',
            'scenario.max_episode_time_s=60', 'scenario.return_to_base=true',
        ]))
        self.assertEqual(shared.station_service_durations_s, (0., .5, 2., 3.))
        self.assertEqual(shared.max_episode_time_s, 60.)
        self.assertTrue(shared.return_to_base)
        with self.assertRaisesRegex(ValueError, 'requires explicit'):
            Mission(resolve(config('warehouse_multi')))

    def test_paths_and_warehouse_geometry(self):
        warehouse = resolve(config('warehouse_multi'))
        self.assertEqual(warehouse.nominal_map.bounds, (7.8, 5.5, .35, 2.2))
        self.assertEqual(warehouse.nominal_map.shelves[0], ('R1C1', -4., -3.9, 2.4, 1., 2.6))
        self.assertEqual(warehouse.nominal_map.shelves[-1], ('R4C3', 4., 3.9, 2.4, 1., 2.6))
        planner = GlobalPlanner(warehouse.nominal_map)
        start, destination = warehouse.bases[1], warehouse.stations[-1]
        self.assertFalse(planner.clear_segment(start, destination))
        route = planner.plan(start, destination)
        self.assertGreater(len(route), 1)
        self.assertEqual(route[-1], destination)
        for a, b in zip([start, *route], route):
            self.assertTrue(planner.clear_segment(a, b))
            self.assertEqual(b[2], REFERENCE_ALTITUDE)
        self.assertEqual(WaypointFollower(planner).goal(start, destination), route[0])
        self.assertEqual(GlobalPlanner(resolve(config('open_multi')).nominal_map).plan(start, destination),
                         [destination])
        with self.assertRaisesRegex(ValueError, 'endpoints'):
            planner.plan(start, (0., 1.3, 1.2))

    def test_waypoint_reentry_preserves_flight_and_planner_bounds(self):
        cases = (
            ('open_single', (7.50, 0.0, 1.4), (1, 0)),
            ('open_single', (7.80, 5.50, 1.4), (1, 1)),
            ('warehouse_single', (0.0, 0.52, 1.4), (0, 1)),
        )
        for preset, position, directions in cases:
            with self.subTest(preset=preset, position=position):
                scenario = resolve(config(preset))
                planner = GlobalPlanner(scenario.nominal_map)
                follower = WaypointFollower(planner)
                destination = scenario.stations[0]
                follower.goal(scenario.bases[0], destination)
                self.assertFalse(planner.allows(position))
                recovery = follower.goal(position, destination)
                self.assertTrue(planner.allows(recovery))
                self.assertEqual(recovery[2], position[2])
                for i, direction in enumerate(directions):
                    if direction:
                        self.assertLess(recovery[i], position[i])
                    else:
                        self.assertEqual(recovery[i], position[i])
                self.assertEqual(follower.goal(recovery, destination), planner.plan(recovery, destination)[0])
                self.assertEqual(scenario.nominal_map.bounds, (7.8, 5.5, .35, 2.2))
                self.assertAlmostEqual(planner.x_limit, 7.43)
        with self.assertRaisesRegex(ValueError, 'flight bounds'):
            planner.reentry_waypoint((7.81, 0., 1.2))

    def test_mission_dwell_and_safety(self):
        base = resolve(config('open_single'))
        given = replace(base, bases=((-6.5, 0., 1.2), (-6.5, -4.4, 1.2)),
                        station_service_durations_s=(2.,), return_to_base=True, max_episode_time_s=12.)
        mission = Mission(given)
        mission.reset(given.bases)
        s = given.stations[0]
        near = (s[0] + .2, s[1], s[2])
        far = (s[0] + .5, s[1], s[2])
        mission.step((s, s), (near, near), 1., 1., Safety())
        self.assertFalse(mission.stations[0].completed)  # two visits cannot combine dwell
        mission.step((near, near), (far, near), .5, 1.5, Safety())
        mission.step((far, near), (s, s), .5, 2., Safety())
        self.assertTrue(mission.stations[0].completed)
        self.assertFalse(mission.terminated)
        mission.step((s, s), given.bases, 1., 3., Safety(scripted_dynamic_obstacle_collision=True))
        self.assertTrue(mission.terminated)
        self.assertFalse(mission.success)
        self.assertTrue(mission.stations[0].completed)
        mission.reset(given.bases)
        self.assertFalse(mission.stations[0].completed)
        mission.step((s, s), (s, s), 2., 2., Safety())
        mission.step((s, s), (given.bases[0], s), 1., 3., Safety())
        self.assertEqual(mission.count_at_base((given.bases[0], s)), 1)
        self.assertFalse(mission.success)
        mission.step((given.bases[0], s), given.bases, 1., 12., Safety())
        self.assertTrue(mission.success)
        self.assertFalse(mission.truncated)

    def test_arrival_only_and_precedence(self):
        base = resolve(config('open_single'))
        s = base.stations[0]
        outside = (s[0] - .9, s[1], s[2])
        mission = Mission(base)
        for failure in ('static_obstacle_collision', 'scripted_dynamic_obstacle_collision', 'uav_to_uav_collision',
                        'out_of_bounds'):
            mission.reset(base.bases)
            mission.step((outside,), (s,), 1., base.max_episode_time_s, Safety(**{failure: True}))
            self.assertTrue(mission.terminated)
            self.assertFalse(mission.success or mission.truncated or mission.stations[0].completed)
        mission.reset(base.bases)
        mission.step((outside,), (s,), 1., base.max_episode_time_s, Safety())
        self.assertTrue(mission.terminated and mission.success)
        self.assertFalse(mission.truncated)
        mission.reset(base.bases)
        mission.step(base.bases, base.bases, 1., base.max_episode_time_s, Safety())
        self.assertTrue(mission.truncated)
        self.assertFalse(time_limit_reached(1599 / 62, base.max_episode_time_s))
        self.assertTrue(time_limit_reached(1600 / 62, base.max_episode_time_s))
        self.assertIsNone(minimum_separation(base.bases))
        self.assertEqual(minimum_separation(((0, 0, 0), (0, 3, 4))), 5.)


class RunnerContractTest(unittest.TestCase):
    def test_four_uav_dispatch(self):
        cfg = config('open_multi')
        scenario = resolve(cfg)
        positions = torch.tensor(scenario.bases)
        ego = torch.zeros(1, 4, 13)
        ego[0, :, :3] = positions
        ego[..., 3] = 1.
        observations = dict(ego=ego, depth=torch.full((1, 4, 17, 4), 4.),
                            hit=torch.zeros(1, 4, 17, 4, dtype=torch.bool),
                            dynamic=torch.zeros(1, 4, 5, 10),
                            dynamic_valid=torch.zeros(1, 4, 5, dtype=torch.bool))
        initial = TensorDict({'agents': {'observation': observations}, 'done': torch.tensor([[False]])}, (1,))
        final = TensorDict({'done': torch.tensor([[True]]), 'truncated': torch.tensor([[False]])}, (1,))
        env = SimpleNamespace(scenario=scenario, mission=None, safety=Safety(uav_to_uav_collision=True),
                              previous_pose=positions, path_m=torch.zeros(4), batch_size=(1,), dt=1/62,
                              device='cpu', step=Mock(return_value={'next': final}))
        allocator = Mock(return_value='S01')
        local = Mock(return_value=torch.tensor([2., 0., .8]))
        flight = Mock(return_value=torch.zeros(1, 4, 4))
        args = SimpleNamespace(method='test:local', allocator='test:allocate', mode='smoke')
        with patch('mission_runner._factory', side_effect=[local] * 4 + [allocator] * 4):
            outcome = _episode(args, cfg, env, flight, None, {'seed': 10000}, initial)
        self.assertEqual(outcome['steps'], 1)
        self.assertEqual(outcome['uavs_at_base'], 4)
        self.assertTrue(outcome['uav_to_uav_collision'])
        self.assertIsNone(outcome['mission_success'])
        local.reset.assert_called_with(seed=10000, map_prior=None)
        allocator.reset.assert_called_with(seed=10000, map_prior=None)
        self.assertEqual(local.call_count, 4)
        for i, call in enumerate(allocator.call_args_list):
            view, observation = call.args
            self.assertEqual(view.base, scenario.bases[i])
            self.assertEqual(view.uav_id, i + 1)
            self.assertEqual(observation['ego'].shape, (13,))
            self.assertNotIn('goal', observation)
        self.assertEqual(local.call_args.args[0]['goal'].shape, (3,))
        velocity = flight.call_args.kwargs['target_vel']
        self.assertEqual(velocity.shape, (1, 4, 3))
        torch.testing.assert_close(velocity[..., 0], torch.full((1, 4), cfg.limits.horizontal))
        torch.testing.assert_close(velocity[..., 2], torch.full((1, 4), cfg.limits.vertical))
        self.assertEqual(env.step.call_args.args[0]['agents', 'action'].shape, (1, 4, 4))
        self.assertNotIn('target_yaw', flight.call_args.kwargs)

    def test_independent_yaw_dispatch(self):
        cfg = config('open_multi')
        scenario = resolve(cfg)
        positions = torch.tensor(scenario.bases)
        ego = torch.zeros(1, 4, 13)
        ego[0, :, :3] = positions
        initial_yaws = torch.tensor([0., 0., .5, -.4])
        ego[0, :, 3] = (initial_yaws / 2).cos()
        ego[0, :, 6] = (initial_yaws / 2).sin()
        initial = TensorDict({'agents': {'observation': {'ego': ego}},
                              'done': torch.tensor([[False]])}, (1,))
        final = TensorDict({'done': torch.tensor([[True]]), 'truncated': torch.tensor([[False]])}, (1,))
        env = SimpleNamespace(scenario=scenario, mission=None, safety=Safety(),
                              previous_pose=positions, path_m=torch.zeros(4), batch_size=(1,), dt=1/62,
                              device='cpu', step=Mock(return_value={'next': final}))
        controllers = [Mock(return_value={'velocity': torch.zeros(3), 'target_yaw': angle})
                       for angle in (.2, -.3)] + [Mock(return_value=torch.zeros(3)), Mock()]
        allocators = [Mock(return_value=station) for station in ('S01', 'S02', 'S03', None)]
        flight = Mock(return_value=torch.zeros(1, 4, 4))
        args = SimpleNamespace(method='test:local', allocator='test:allocate', mode='smoke')
        with patch('mission_runner._factory', side_effect=controllers + allocators):
            _episode(args, cfg, env, flight, None, {'seed': 10000}, initial)
        torch.testing.assert_close(flight.call_args.kwargs['target_yaw'],
                                   torch.tensor([[[.2], [-.3], [.5], [-.4]]]))
        controllers[3].assert_not_called()

    def test_return_and_reassign_with_map_prior(self):
        cfg = apply_overrides(config('warehouse_multi'), ['information.map_prior=true'])
        scenario = resolve(cfg)
        positions = torch.tensor(scenario.bases)
        positions[0, 0] += .5
        ego = torch.zeros(1, 4, 13)
        ego[0, :, :3] = positions
        initial = TensorDict({'agents': {'observation': {'ego': ego}},
                              'done': torch.tensor([[False]])}, (1,))
        final = TensorDict({'done': torch.tensor([[True]]), 'truncated': torch.tensor([[False]])}, (1,))
        env = SimpleNamespace(scenario=scenario, mission=None, safety=Safety(),
                              previous_pose=positions, path_m=torch.zeros(4), batch_size=(1,), dt=1/62,
                              device='cpu', step=Mock(side_effect=[{'next': initial}, {'next': final}]))
        rtb = {'action': 'return_to_base'}
        allocator = Mock(side_effect=[rtb, None, None, rtb, 'S01', None, None, None])
        local = Mock(return_value=torch.zeros(3))
        flight = Mock(return_value=torch.zeros(1, 4, 4))
        args = SimpleNamespace(method='test:local', allocator='test:allocate', mode='smoke')
        with patch('mission_runner._factory', side_effect=[local] * 4 + [allocator] * 4):
            outcome = _episode(args, cfg, env, flight, None, {'seed': 10000}, initial)
        self.assertEqual(outcome['steps'], 2)
        local.reset.assert_called_with(seed=10000, map_prior=scenario.nominal_map)
        allocator.reset.assert_called_with(seed=10000, map_prior=scenario.nominal_map)
        self.assertEqual(local.call_count, 3)
        goals = torch.stack([call.args[0]['goal'] for call in local.call_args_list])
        torch.testing.assert_close(goals, torch.tensor([scenario.bases[0], scenario.bases[3],
                                                        scenario.stations[0]]))


class SensorAndContactTest(unittest.TestCase):
    def test_peer_surfaces_and_occlusion(self):
        cfg = config('open_multi').sensor
        _, fan = pattern(cfg, 'cpu')
        origin = torch.tensor([[0., 0., 0.], [2., 0., 0.]])
        rays = fan.expand(2, -1, -1)
        offsets = torch.tensor([[0., 0., 0.], [.17, 0., .01], [0., .17, .01],
                                [-.17, 0., .01], [0., -.17, .01]])
        links = origin[:, None, :] + offsets
        rotations = torch.tensor([1., 0., 0., 0.]).expand(2, 5, 4)
        dimensions = torch.tensor([.54, .54, .12]).expand(2, 3)
        distances = peer_surface_distances(origin, rays, links, rotations, torch.tensor([.1, .1, .12]),
                                           torch.full((4,), .1), torch.full((4,), .0025))
        self.assertTrue(distances[0, :, 0].isinf().all())
        self.assertTrue(distances[1].isinf().all())  # facing away from its only peer
        self.assertAlmostEqual(distances[0, 33, 1].item(), 1.95, places=5)
        static = torch.full((2, 68), torch.inf)
        _, _, rows, valid = visible_surfaces(origin, static, distances, origin, origin,
                                             dimensions, 4., 'opaque', 5)
        self.assertEqual(valid.tolist(), [[True, False, False, False, False], [False] * 5])
        self.assertEqual(rows[0, 0, :3].tolist(), [2., 0., 0.])
        static[0] = 1.
        _, _, rows, valid = visible_surfaces(origin, static, distances, origin, origin,
                                             dimensions, 4., 'opaque', 5)
        self.assertFalse(valid.any())
        self.assertFalse(rows.any())
        _, _, rows, valid = visible_surfaces(origin, static, distances[:, :, :0], origin[:0],
                                             origin[:0], dimensions[:0], 4., 'opaque', 5)
        self.assertEqual(rows.shape, (2, 5, 10))
        self.assertFalse(valid.any())

        cfg.horizontal = [-180, 180, 10]
        _, fan = pattern(cfg, 'cpu')
        distances = peer_surface_distances(origin, fan.expand(2, -1, -1), links, rotations,
                                           torch.tensor([.1, .1, .12]), torch.full((4,), .1),
                                           torch.full((4,), .0025))
        self.assertTrue(distances[0, :, 0].isinf().all())
        self.assertTrue(distances[1, :, 1].isinf().all())
        _, _, rows, valid = visible_surfaces(origin, torch.full((2, 144), torch.inf), distances,
                                             origin, origin, dimensions, 4., 'opaque', 5)
        self.assertEqual(valid.tolist(), [[True, False, False, False, False]] * 2)
        self.assertEqual(rows[1, 0, :3].tolist(), [-2., 0., 0.])

    def test_scripted_surface_hides_peer_in_shared_slots(self):
        cfg = config('warehouse_multi').sensor
        _, fan = pattern(cfg, 'cpu')
        origin = torch.tensor([[0., 0., 0.], [2., 0., 0.]])
        rays = fan.expand(2, -1, -1)
        cube = torch.tensor([[.9, 0., 0.]])
        cube_hits = box_distances(origin, rays, cube, .44)
        # A forward ray also sees the second UAV's base box before fusion.
        peer_hits = torch.full((2, 68, 2), torch.inf)
        peer_hits[0, 33, 1] = 1.95
        centers = torch.cat((cube, origin))
        dims = torch.tensor([[.44, .44, .44], [.54, .54, .12], [.54, .54, .12]])
        depths, _, rows, valid = visible_surfaces(
            origin, torch.full((2, 68), torch.inf), torch.cat((cube_hits, peer_hits), -1),
            centers, torch.zeros_like(centers), dims, 4., 'opaque', 5,
        )
        self.assertEqual(valid.tolist(), [[True, False, False, False, False], [False] * 5])
        self.assertAlmostEqual(depths[0, 33].item(), .68, places=6)
        torch.testing.assert_close(rows[0, 0, 6:9], dims[0])

    def test_rank_slots_and_contact_buffers(self):
        seven = torch.arange(7, dtype=torch.float32)
        centers = torch.stack((seven, seven * 0, seven * 0), -1)
        distances = torch.full((1, 7, 7), torch.inf)
        distances[0].diagonal().fill_(2.)
        _, _, slots, valid = visible_surfaces(torch.zeros(1, 3), torch.full((1, 7), torch.inf),
                                             distances, centers, centers, centers, 4., 'opaque', 5)
        self.assertTrue(valid.all())
        self.assertEqual(slots[0, :, 0].tolist(), [0., 1., 2., 3., 4.])
        separations = torch.tensor([-.5, .02, 0., -.1])
        self.assertFalse(has_collider_contact(separations, torch.tensor([[1]]), torch.tensor([[1]])))
        self.assertTrue(has_collider_contact(separations, torch.tensor([[2]]), torch.tensor([[1]])))
        with self.assertRaisesRegex(RuntimeError, 'exceeded'):
            has_collider_contact(separations, torch.tensor([[2]]), torch.tensor([[3]]))
        groups = PeerContacts.body_groups(['/World/UAV0', '/World/UAV1'])
        self.assertEqual(len(groups[0]), 5)
        self.assertTrue(set(groups[0]).isdisjoint(groups[1]))

    def test_ppo_packet_at_goal(self):
        packet = dict(ego=torch.tensor([0., 0., 1.2, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.]),
                      goal=torch.tensor([0., 0., 1.2]), depth=torch.full((17, 4), 4.),
                      dynamic=torch.ones(5, 10), dynamic_valid=torch.zeros(5, dtype=torch.bool))
        packed = ppo_inputs(packet, config('open_single').sensor)['agents', 'observation']
        self.assertTrue(all(field.isfinite().all() for field in packed.values()))
        self.assertEqual(tuple(packed['lidar'].shape), (1, 1, 36, 4))
        self.assertEqual(tuple(packed['dynamic_obstacle'].shape), (1, 1, 5, 10))
        self.assertFalse(packed['dynamic_obstacle'].any())


if __name__ == '__main__':
    unittest.main()
