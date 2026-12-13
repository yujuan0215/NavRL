"""Opt-in shared missions over the reference Isaac Sim scene and Hummingbird."""
import torch
from tensordict import TensorDict
from torchrl.data import CompositeSpec, UnboundedContinuousTensorSpec

from contacts import PeerContacts
from layout import segment_box
from mission import Mission, Safety, time_limit_reached
from sensor import box_distances, peer_surface_distances, visible_surfaces
from warehouse_env import WarehouseEnv


class SharedEnv(WarehouseEnv):
    def __init__(self, cfg, scenario):
        self.scenario = scenario
        # The authored scene currently starts from the nominal blueprint.
        self.actual_shelves = scenario.nominal_map.shelves
        self.mission = Mission(scenario) if scenario.station_service_durations_s is not None else None
        super().__init__(cfg)
        self.peer_contacts = None
        if self.drone.n > 1:
            from isaacsim.core.simulation_manager import SimulationManager

            if list(self.drone.prim_paths) != self._drone_paths:
                raise RuntimeError('Hummingbird view order does not match the designated bases')
            self.peer_contacts = PeerContacts(self._drone_paths, SimulationManager.get_physics_sim_view())
            self._load_peer_sensing_geometry()

    def _scene_layout(self):
        return 'shelves' if self.scenario.layout == 'warehouse' else 'open'

    def _terrain_shelves(self):
        return self.actual_shelves

    def _scripted_count(self):
        return self.scenario.num_scripted_obstacles

    def _spawn_drone(self):
        prims = self.drone.spawn(translations=self.scenario.bases)
        self._drone_paths = [str(prim.GetPath()) for prim in prims]
        if len(prims) > 1:
            PeerContacts.enable(self._drone_paths, prims[0].GetStage())

    def _lidar_paths(self):
        return tuple(f'{path}/base_link' for path in self._drone_paths)

    def _load_peer_sensing_geometry(self):
        import omni.usd
        from pxr import UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        root = self._drone_paths[0]
        cache = UsdGeom.XformCache()
        rotor_radii, rotor_heights, rotor_offsets = [], [], []
        for i, name in enumerate(PeerContacts.BODY_NAMES):
            link = stage.GetPrimAtPath(f'{root}/{name}')
            shape = stage.GetPrimAtPath(f'{root}/{name}/collisions')
            transform, _ = cache.ComputeRelativeTransform(shape, link)
            if (not shape.HasAPI(UsdPhysics.CollisionAPI) or transform.ExtractTranslation().GetLength() > 1e-6
                    or not UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get()
                    or abs(transform.ExtractRotation().GetAngle()) > 1e-6):
                raise RuntimeError(f'unexpected authored Hummingbird collider transform at {shape.GetPath()}')
            if i == 0:
                cube = UsdGeom.Cube(shape)
                scale = transform.Factor()[2]
                self.base_size = torch.tensor(tuple(scale), device=self.device) * cube.GetSizeAttr().Get()
            else:
                cylinder = UsdGeom.Cylinder(shape)
                if cylinder.GetAxisAttr().Get() != 'Z' or any(abs(v - 1) > 1e-6 for v in transform.Factor()[2]):
                    raise RuntimeError(f'expected an authored local Z rotor cylinder at {shape.GetPath()}')
                rotor_radii.append(cylinder.GetRadiusAttr().Get())
                rotor_heights.append(cylinder.GetHeightAttr().Get() / 2)
                offset, _ = cache.ComputeRelativeTransform(link, stage.GetPrimAtPath(root))
                rotor_offsets.append(tuple(offset.ExtractTranslation()))
        # The four identical cylinders may be returned in any rotor order.
        if len(set(zip(rotor_radii, rotor_heights))) != 1:
            raise RuntimeError('expected identical authored rotor cylinder dimensions')
        self.rotor_radius = torch.tensor(rotor_radii, device=self.device)
        self.rotor_half_height = torch.tensor(rotor_heights, device=self.device)
        offsets = torch.tensor(rotor_offsets, device=self.device)
        radius = torch.stack((self.rotor_radius, self.rotor_radius, self.rotor_half_height), -1)
        low = torch.minimum((offsets - radius).amin(0), -self.base_size / 2)
        high = torch.maximum((offsets + radius).amax(0), self.base_size / 2)
        self.peer_dimensions = (high - low).expand(self.drone.n, 3)

    def _set_specs(self):
        super()._set_specs()
        count = self.drone.n

        def shape(*dims, dtype=torch.float32):
            return UnboundedContinuousTensorSpec((count, *dims), device=self.device, dtype=dtype)

        self.observation_spec['agents', 'observation'] = CompositeSpec({
            'ego': shape(13),
            'depth': shape(self.lidar_hbeams, self.lidar_vbeams),
            'hit': shape(self.lidar_hbeams, self.lidar_vbeams, dtype=torch.bool),
            'dynamic': shape(self.cfg.benchmark.sensor.slots, 10),
            'dynamic_valid': shape(self.cfg.benchmark.sensor.slots, dtype=torch.bool),
        }).expand(self.num_envs)
        self.action_spec = CompositeSpec({'agents': CompositeSpec({
            'action': self.drone.action_spec.expand(count, self.drone.num_rotors),
        })}).expand(self.num_envs).to(self.device)

    def _reset_idx(self, env_ids):
        self.drone._reset_idx(env_ids, self.training)
        positions = torch.tensor(self.scenario.bases, device=self.device)
        orientation = positions.new_zeros(1, self.drone.n, 4)
        orientation[..., 0] = 1
        self.drone.set_world_poses(positions[None], orientation, env_ids)
        self.drone.set_velocities(self.init_vels[env_ids], env_ids)
        for lidar in self.lidars:
            lidar.reset(env_ids)
        self.stats[env_ids] = 0.
        self.previous_pose = positions.clone()
        self.path_m = positions.new_zeros(self.drone.n)
        self.safety = Safety()
        if self.mission is not None:
            self.mission.reset(self.scenario.bases)

    def _pre_sim_step(self, td):
        self.drone.apply_action(td['agents', 'action'])

    def _post_sim_step(self, td):
        if self._scripted_count():
            self.move_dynamic_obstacle()
        for lidar in self.lidars:
            lidar.update(self.dt)

    def _compute_state_and_obs(self):
        self.root_state = self.drone.get_state(env_frame=False)
        ego = self.root_state[0, :, :13].clone()
        self.info['drone_state'][0] = ego
        origins = torch.cat([lidar.data.pos_w for lidar in self.lidars])
        rays = torch.cat([lidar._ray_directions_w for lidar in self.lidars])
        hits = torch.cat([lidar.data.ray_hits_w for lidar in self.lidars])
        static = (hits - origins[:, None]).norm(dim=-1)
        centers = self.dyn_obs_state[:, :3]
        velocity = self.dyn_obs_vel
        dimensions = self.dyn_obs_size
        distances = box_distances(origins, rays, centers, self.cfg.benchmark.scenario.box_width)
        if self.peer_contacts is not None:
            rotor_pos, rotor_quat = self.drone.rotors_view.get_world_poses()
            link_positions = torch.cat((ego[:, None, :3], rotor_pos[0]), dim=1)
            link_quaternions = torch.cat((ego[:, None, 3:7], rotor_quat[0]), dim=1)
            peers = peer_surface_distances(origins, rays, link_positions, link_quaternions,
                                           self.base_size, self.rotor_radius, self.rotor_half_height)
            centers = torch.cat((centers, ego[:, :3]))
            velocity = torch.cat((velocity, ego[:, 7:10]))
            dimensions = torch.cat((dimensions, self.peer_dimensions))
            distances = torch.cat((distances, peers), dim=-1)
        depth, hit, rows, valid = visible_surfaces(
            origins, static, distances, centers, velocity, dimensions, self.lidar_range, 'opaque',
            self.cfg.benchmark.sensor.slots,
        )
        observation = {'ego': ego, 'depth': depth.reshape(self.drone.n, *self.lidar_resolution),
                       'hit': hit.reshape(self.drone.n, *self.lidar_resolution),
                       'dynamic': rows, 'dynamic_valid': valid}
        return TensorDict({'agents': {'observation': {key: value[None] for key, value in observation.items()}},
                           'stats': self.stats.clone(), 'info': self.info}, self.batch_size)

    def _score_safety(self, previous, positions):
        scene = self.cfg.benchmark.scenario
        shelf_collision = segment_box(previous[:, None], positions[:, None],
                                      self._lows - scene.padding, self._highs + scene.padding).any()
        start = previous[:, None] - self.previous_obstacles[None]
        end = positions[:, None] - self.dyn_obs_state[None, :, :3]
        extent = scene.box_width / 2 + scene.padding
        scripted_collision = segment_box(start, end, torch.full_like(start, -extent),
                                         torch.full_like(start, extent)).any()
        x, y, z = positions.unbind(-1)
        bx, by, zmin, zmax = scene.bounds
        boundary = ((x.abs() > bx) | (y.abs() > by) | (z < zmin) | (z > zmax)).any()
        return Safety(bool(shelf_collision), bool(scripted_collision),
                      self.peer_contacts is not None and self.peer_contacts.collided(self.dt), bool(boundary))

    def _compute_reward_and_done(self):
        previous, positions = self.previous_pose, self.root_state[0, :, :3].clone()
        self.path_m += (positions - previous).norm(dim=-1)
        self.safety = self._score_safety(previous, positions)
        elapsed = int(self.progress_buf.item()) * self.dt
        if self.mission is not None:
            self.mission.step(previous.tolist(), positions.tolist(), self.dt, elapsed, self.safety)
            terminated, truncated = self.mission.terminated, self.mission.truncated
        else:
            terminated = self.safety.failed
            truncated = not terminated and time_limit_reached(elapsed, self.scenario.max_episode_time_s)
        self.previous_pose = positions
        return TensorDict({
            'agents': {'reward': torch.zeros(1, 1, device=self.device)},  # evaluation-only adapter
            'terminated': torch.tensor([[terminated]], device=self.device),
            'truncated': torch.tensor([[truncated]], device=self.device),
            'done': torch.tensor([[terminated or truncated]], device=self.device),
        }, self.batch_size)
