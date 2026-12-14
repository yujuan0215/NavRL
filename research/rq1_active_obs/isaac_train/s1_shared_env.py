"""SharedEnv (shared mission environment, 384d6bc) for the rq1_obsheight variants h100 / h240.

Only used for box heights other than the shared 0.44 m (h044 runs the unmodified SharedEnv). Differences from
SharedEnv / WarehouseEnv, all box geometry: the five global kinematic boxes are spawned as 0.44 x 0.44 x h cuboids,
move with the variant centre / amplitude (h240: z 1.2, no vertical motion), the depth fan intersects them with
their dims (s1_obs.box_hits, the shared slab test), the packet's dims field reports them, and the safety test
pads each box by scenario.padding on all axes (extent dims / 2 + padding instead of box_width / 2 + padding).
Single UAV only (S1).
"""
import torch
from tensordict import TensorDict

import reference_env
from layout import motion_state, segment_box
from sensor import visible_surfaces
from shared_env import SharedEnv
from s1_obs import box_hits


class RQ1S1SharedEnv(SharedEnv):
    def __init__(self, cfg, scenario):
        from s1_env import box_geometry
        self._geometry = box_geometry(cfg.benchmark)
        super().__init__(cfg, scenario)
        assert self.drone.n == 1, 'S1 variant environment is single-UAV'

    def _design_scene(self):
        import isaaclab.sim as sim
        from isaaclab.assets import RigidObject, RigidObjectCfg

        self.cfg.env.scene = self._scene_layout()
        self.cfg.env_dyn.num_obstacles = 0
        reference_env.NavigationEnv._design_scene(self)
        count = self._scripted_count()
        assert count == 5
        center, amplitude, dims = self._geometry
        self.cfg.env_dyn.num_obstacles = count
        self.dyn_obs_width_res = .25
        self.max_obs_3d_height = 1.
        self.max_obs_2d_height = 5.
        self.box_center = torch.tensor(center, device=self.device)
        self.box_amp = torch.tensor(amplitude, device=self.device)
        self.dyn_obs_size = torch.tensor(dims, device=self.device)
        self.dyn_obs_state = torch.zeros(count, 13, device=self.device)
        self.dyn_obs_state[:, 3] = 1.
        self.dyn_obs_vel = torch.zeros(count, 3, device=self.device)
        self.dyn_obs_list = []
        self.phase = torch.tensor([.3, 1.4, 2.1, 3.2, 4.3][:count], device=self.device)
        self.frequencies = torch.tensor(list(self.cfg.benchmark.scenario.frequency), device=self.device)
        self.motion_step = 0
        paths = ['/World/ground']
        for i in range(count):
            path = f'/World/WarehouseDynamic/Obstacle_{i}'
            cfg = RigidObjectCfg(prim_path=path,
                spawn=sim.CuboidCfg(size=tuple(dims[i]),
                    rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                    collision_props=sim.CollisionPropertiesCfg(collision_enabled=True),
                    mass_props=sim.MassPropertiesCfg(mass=1.),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.9, .25, .12))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(float(i - 2), 3., center[i][2])))
            self.dyn_obs_list.append(RigidObject(cfg=cfg))
            paths.append(path)
        return paths

    def update_motion_state(self):
        position, velocity = motion_state(self.box_center, self.box_amp, self.phase, self.frequencies,
                                          self.motion_step * self.dt)
        self.dyn_obs_state[:, :3] = position
        self.dyn_obs_vel[:] = velocity

    def _compute_state_and_obs(self):
        self.root_state = self.drone.get_state(env_frame=False)
        ego = self.root_state[0, :, :13].clone()
        self.info['drone_state'][0] = ego
        origins = torch.cat([lidar.data.pos_w for lidar in self.lidars])
        rays = torch.cat([lidar._ray_directions_w for lidar in self.lidars])
        hits = torch.cat([lidar.data.ray_hits_w for lidar in self.lidars])
        static = (hits - origins[:, None]).norm(dim=-1)
        centers = self.dyn_obs_state[:, :3]
        distances = box_hits(origins, rays, centers[None].expand(len(origins), -1, -1), self.dyn_obs_size)
        depth, hit, rows, valid = visible_surfaces(
            origins, static, distances, centers, self.dyn_obs_vel, self.dyn_obs_size, self.lidar_range, 'opaque',
            self.cfg.benchmark.sensor.slots,
        )
        observation = {'ego': ego, 'depth': depth.reshape(self.drone.n, *self.lidar_resolution),
                       'hit': hit.reshape(self.drone.n, *self.lidar_resolution),
                       'dynamic': rows, 'dynamic_valid': valid}
        return TensorDict({'agents': {'observation': {key: value[None] for key, value in observation.items()}},
                           'stats': self.stats.clone(), 'info': self.info}, self.batch_size)

    def _score_safety(self, previous, positions):
        from mission import Safety

        scene = self.cfg.benchmark.scenario
        shelf_collision = segment_box(previous[:, None], positions[:, None],
                                      self._lows - scene.padding, self._highs + scene.padding).any()
        start = previous[:, None] - self.previous_obstacles[None]
        end = positions[:, None] - self.dyn_obs_state[None, :, :3]
        extent = (self.dyn_obs_size / 2 + scene.padding)[None].expand_as(start)
        scripted_collision = segment_box(start, end, -extent, extent).any()
        x, y, z = positions.unbind(-1)
        bx, by, zmin, zmax = scene.bounds
        boundary = ((x.abs() > bx) | (y.abs() > by) | (z < zmin) | (z > zmax)).any()
        return Safety(bool(shelf_collision), bool(scripted_collision), False, bool(boundary))
