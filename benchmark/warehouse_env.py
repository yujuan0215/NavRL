"""Warehouse task over NavRL/OmniDrones/Isaac Sim actual quadrotor dynamics."""
import math
import torch
import reference_env as navrl
from reference_env import NavigationEnv
from layout import SHELVES,START,GOAL,DRONE_RADIUS,OBSTACLE_WIDTH,segment_box,motion_state,episode_outcomes
from sensor import sense, legacy_depth
from utils import vec_to_new_frame
from navrl_visibility import filter_actor_observations

navrl.SHELF_LAYOUT=SHELVES
navrl.SHELF_WAYPOINTS=[START,GOAL]


class WarehouseEnv(NavigationEnv):
    def _spawn_reference_shelves(self):
        # The terrain already contains the exact shelf surfaces. Do not draw
        # a second coplanar cuboid at each shelf (it produces z-fighting).
        self.shelf_objects=[]
        self.shelf_mesh_paths=[]

    def __init__(self,cfg):
        self.training_task=bool(cfg.get('warehouse_training',False))
        self.sensing='opaque'
        self.motion_step=0
        super().__init__(cfg)
        self.lidar.cfg.attach_yaw_only=None
        if cfg.benchmark.protocol == 'historical':
            self.lidar.cfg.ray_alignment='yaw'
        self.enable_render(not cfg.headless)
        shelves = self._terrain_shelves()
        self._lows=torch.tensor([[x-sx/2,y-sy/2,0.] for _,x,y,sx,sy,h in shelves],device=self.device).reshape(-1, 3)
        self._highs=torch.tensor([[x+sx/2,y+sy/2,h] for _,x,y,sx,sy,h in shelves],device=self.device).reshape(-1, 3)
        self.prev_position=torch.zeros(self.num_envs,3,device=self.device)
        self.prev_distance=torch.zeros(self.num_envs,1,device=self.device)
        self.path_length=torch.zeros(self.num_envs,1,device=self.device)
        self.hidden_steps=torch.zeros_like(self.path_length)
        self.visible_reveals=torch.zeros_like(self.path_length)
        self.last_visible=torch.zeros(self.num_envs,5,dtype=torch.bool,device=self.device)

    def _scene_layout(self):
        return 'shelves'

    def _scripted_count(self):
        return 5

    def _scripted_values(self, values):
        return values if self._scripted_count() else values[:0]

    def _design_scene(self):
        import isaaclab.sim as sim
        from isaaclab.assets import RigidObject,RigidObjectCfg
        self.cfg.env.scene = self._scene_layout()
        self.cfg.env_dyn.num_obstacles=0
        super()._design_scene()
        count = self._scripted_count()
        self.cfg.env_dyn.num_obstacles = count
        self.dyn_obs_width_res=.25
        self.max_obs_3d_height=1.
        self.max_obs_2d_height=5.
        self.dyn_obs_size=torch.full((count,3),OBSTACLE_WIDTH,device=self.device)
        self.dyn_obs_state=torch.zeros(count,13,device=self.device)
        self.dyn_obs_state[:,3]=1.
        self.dyn_obs_vel=torch.zeros(count,3,device=self.device)
        self.dyn_obs_list=[]
        self.phase=torch.tensor([.3,1.4,2.1,3.2,4.3][:count],device=self.device)
        self.frequencies=torch.tensor(self._scripted_values(list(self.cfg.benchmark.scenario.frequency)),device=self.device)
        self.motion_step=0
        paths=['/World/ground']
        for i in range(count):
            path=f'/World/WarehouseDynamic/Obstacle_{i}'
            cfg=RigidObjectCfg(prim_path=path,
                spawn=sim.CuboidCfg(size=(OBSTACLE_WIDTH,)*3,
                    rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True,kinematic_enabled=True),
                    collision_props=sim.CollisionPropertiesCfg(collision_enabled=True),
                    mass_props=sim.MassPropertiesCfg(mass=1.),
                    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.9,.25,.12))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(float(i-2),3.,1.2)))
            self.dyn_obs_list.append(RigidObject(cfg=cfg));paths.append(path)
        return paths

    def update_motion_state(self):
        scenario = self.cfg.benchmark.scenario
        center = torch.tensor([list(row) for row in scenario.center], device=self.device)
        center = self._scripted_values(center)
        amplitude = torch.tensor([list(row) for row in scenario.amplitude], device=self.device)
        amplitude = self._scripted_values(amplitude)
        position, velocity = motion_state(center, amplitude, self.phase, self.frequencies, self.motion_step*self.dt)
        self.dyn_obs_state[:, :3] = position
        self.dyn_obs_vel[:] = velocity

    def write_motion(self):
        for i,obj in enumerate(self.dyn_obs_list):
            state=self.dyn_obs_state[i:i+1].clone()
            # Kinematic targets are teleported each step, with measured velocity
            # supplied separately. No contact-response dynamics for the targets.
            state[:,7:13]=0.
            obj.write_root_state_to_sim(state);obj.write_data_to_sim();obj.update(self.dt)

    def move_dynamic_obstacle(self):
        self.previous_obstacles=self.dyn_obs_state[:,:3].clone()
        self.motion_step+=1
        self.update_motion_state();self.write_motion()

    def set_scenario(self,seed):
        gen=torch.Generator(device=self.device).manual_seed(seed)
        self.phase=torch.rand(self._scripted_count(),generator=gen,device=self.device)*2*math.pi
        self.frequencies=torch.tensor(self._scripted_values(list(self.cfg.benchmark.scenario.frequency)),device=self.device)*( .8+.4*torch.rand(self._scripted_count(),generator=gen,device=self.device))
        self.motion_step=0
        self.update_motion_state();self.write_motion()
        self.previous_obstacles=self.dyn_obs_state[:,:3].clone()

    def replay_motion(self, phase, frequencies):
        self.phase = torch.as_tensor(phase, device=self.device)
        self.frequencies = torch.as_tensor(frequencies, device=self.device)
        self.motion_step = 0
        self.update_motion_state()
        self.write_motion()
        self.previous_obstacles = self.dyn_obs_state[:, :3].clone()

    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        pos=torch.tensor(START,device=self.device).expand(len(env_ids),1,3).clone()
        if self.training_task:
            # Start-distance curriculum: short and long episodes, fixed goal.
            pos[:,0,0]=-6.5+11.5*torch.rand(len(env_ids),device=self.device)
            pos[:,0,1]=.2*(torch.rand(len(env_ids),device=self.device)-.5)
            # Do not spawn inside a moving body (reset-only use of simulator GT).
            near=(pos[:,0,None,:]-self.dyn_obs_state[None,:,:3]).norm(dim=-1).amin(-1)<.8
            pos[near,0,0]=-6.5
        quat=torch.zeros(len(env_ids),1,4,device=self.device);quat[...,0]=1.
        self.drone.set_world_poses(pos,quat,env_ids)
        self.drone.set_velocities(self.init_vels[env_ids],env_ids)
        self.target_pos[env_ids]=torch.tensor(GOAL,device=self.device)
        self.target_dir[env_ids]=self.target_pos[env_ids]-pos
        self.height_range[env_ids]=1.2
        self.lidar.reset(env_ids)
        self.prev_position[env_ids]=pos[:,0]
        self.prev_distance[env_ids]=(self.target_pos[env_ids,0]-pos[:,0]).norm(dim=-1,keepdim=True)
        self.path_length[env_ids]=0.;self.hidden_steps[env_ids]=0.;self.visible_reveals[env_ids]=0.
        self.last_visible[env_ids]=False

    def _pre_sim_step(self,td):
        self.prev_position=self.drone.get_state(env_frame=False)[:,0,:3].clone()
        self.drone.apply_action(td['agents','action'])

    def _compute_state_and_obs(self):
        prior_return=self.stats['return'].clone()
        td=super()._compute_state_and_obs()
        if self.cfg.benchmark.protocol == 'historical':
            obs = filter_actor_observations(self, td['agents','observation'])
        else:
            obs = dict(td['agents','observation'])
            sensor = self.cfg.benchmark.sensor
            origin = self.lidar.data.pos_w
            static = (self.lidar.data.ray_hits_w - origin[:, None]).norm(dim=-1)
            depth, hit, rows, valid = sense(
                origin, self.lidar._ray_directions_w, static, self.dyn_obs_state[:, :3],
                self.dyn_obs_vel, OBSTACLE_WIDTH, sensor.max_range, sensor.condition
            )
            depth = depth.reshape(self.num_envs, *self.lidar_resolution)
            self.readings = (depth, hit.reshape_as(depth), rows, valid)
            self.active_probe_visibility = {'visible': valid}
            obs['lidar'] = self.lidar_range - depth[:, None]
            rg = vec_to_new_frame(rows[..., :3], self.target_dir)
            velocity = vec_to_new_frame(rows[..., 3:6], self.target_dir)
            value = torch.cat((rg / rg.norm(dim=-1, keepdim=True).clamp_min(1e-6),
                rg[..., :2].norm(dim=-1, keepdim=True), rg[..., 2:3], velocity,
                rows[..., 6:7]/self.dyn_obs_width_res-1, rows[..., 8:9]), -1)
            obs['dynamic_obstacle'] = torch.where(valid[..., None], value, 0.)[:, None]
        td['agents','observation']=obs
        pos=self.root_state[:,0,:3]
        shelf_hit=segment_box(self.prev_position[:,None],pos[:,None],
                              self._lows[None]-DRONE_RADIUS,self._highs[None]+DRONE_RADIUS).any(-1,keepdim=True)
        previous=getattr(self,'previous_obstacles',self.dyn_obs_state[:,:3])
        start=self.prev_position[:,None]-previous[None]
        end=pos[:,None]-self.dyn_obs_state[None,:,:3]
        extent=OBSTACLE_WIDTH/2+DRONE_RADIUS
        moving_hit=segment_box(start,end,torch.full_like(start,-extent),torch.full_like(start,extent)).any(-1,keepdim=True)
        bx, by, zmin, zmax = self.cfg.benchmark.scenario.bounds
        bounds=((pos[:,0].abs()>bx)|(pos[:,1].abs()>by)|(pos[:,2]<zmin)|(pos[:,2]>zmax))[:,None]
        q = pos[:, None]
        static_clearance = torch.maximum(self._lows-q, q-self._highs).clamp_min(0).norm(dim=-1).amin(-1)
        dynamic_clearance = ((q-self.dyn_obs_state[None,:,:3]).abs()-OBSTACLE_WIDTH/2).clamp_min(0).norm(dim=-1).amin(-1)
        collision=shelf_hit|moving_hit|bounds
        distance=(self.target_pos[:,0]-pos).norm(dim=-1,keepdim=True)
        success, timeout = episode_outcomes(collision, distance, self.cfg.benchmark.evaluation.tolerance,
                                            self.progress_buf, self.max_episode_length)
        self.reward=4.*(self.prev_distance-distance)-.005-.01*(pos[:,2:3]-1.2).square()
        self.reward+=20.*success.float()-20.*collision.float()-2.*timeout.float()
        self.terminated=success|collision
        self.truncated=timeout
        self.path_length+=(pos-self.prev_position).norm(dim=-1,keepdim=True)
        self.prev_distance=distance.detach().clone()
        visible=self.active_probe_visibility['visible']
        self.hidden_steps+=(~visible).any(-1,keepdim=True).float()
        self.visible_reveals+=(visible&~self.last_visible).sum(-1,keepdim=True)
        self.last_visible=visible
        self.stats['return']=prior_return+self.reward
        self.stats['reach_goal']=success.float();self.stats['collision']=collision.float()
        self.stats['truncated']=timeout.float()
        td['stats']=self.stats.clone()
        self.warehouse_metrics=dict(success=success,collision=collision,timeout=timeout,
            shelf_collision=shelf_hit,moving_collision=moving_hit,boundary_failure=bounds,
            static_clearance=static_clearance, dynamic_clearance=dynamic_clearance,
            path_length=self.path_length.clone(),reveals=self.visible_reveals.clone(),
            goal_distance=distance,visible=visible)
        return td
