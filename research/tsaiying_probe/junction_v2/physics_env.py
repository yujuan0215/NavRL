"""Isolated four-shelf/one-obstacle Isaac scene over frozen WarehouseEnv."""
import torch
import warehouse_env as warehouse
import env as navrl
from warehouse_env import WarehouseEnv
from env import NavigationEnv
from geometry import DEFAULT_LAYOUT,load_layout


SHARED=load_layout(DEFAULT_LAYOUT)
SELECTED=[s for s in SHARED.SHELVES if s[1] in (-4.,0.) and abs(s[2])==1.3]
assert len(SELECTED)==4
# Set the source module's geometry before WarehouseEnv construction. These
# changes affect this isolated Python process only; no shared file is edited.
warehouse.SHELVES=SELECTED
warehouse.START=(-4.4,0.,1.2)
warehouse.GOAL=(-.5,0.,1.2)
warehouse.DRONE_RADIUS=.35  # USD bbox half diagonal .330 + .020 m margin
navrl.SHELF_LAYOUT=SELECTED
navrl.SHELF_WAYPOINTS=[warehouse.START,warehouse.GOAL]


class PhysicalJunctionEnv(WarehouseEnv):
    def __init__(self,cfg):
        self.cross_speed=1.
        self.cross_time=3.4
        self.cross_side=1.
        self.present=True
        super().__init__(cfg)
        self.last_visible=torch.zeros(self.num_envs,1,dtype=torch.bool,device=self.device)

    def _design_scene(self):
        import isaaclab.sim as sim
        from isaaclab.assets import RigidObject,RigidObjectCfg
        self.cfg.env.scene='shelves'
        self.cfg.env_dyn.num_obstacles=0
        NavigationEnv._design_scene(self)
        self.cfg.env_dyn.num_obstacles=1
        self.dyn_obs_width_res=.25
        self.max_obs_3d_height=1.;self.max_obs_2d_height=5.
        self.dyn_obs_size=torch.full((1,3),warehouse.OBSTACLE_WIDTH,device=self.device)
        self.dyn_obs_state=torch.zeros(1,13,device=self.device)
        self.dyn_obs_state[:,3]=1.
        self.dyn_obs_vel=torch.zeros(1,3,device=self.device)
        path='/World/JunctionDynamic/Obstacle_0'
        cfg=RigidObjectCfg(prim_path=path,
            spawn=sim.CuboidCfg(size=(warehouse.OBSTACLE_WIDTH,)*3,
                rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=True,kinematic_enabled=True),
                collision_props=sim.CollisionPropertiesCfg(collision_enabled=True),
                mass_props=sim.MassPropertiesCfg(mass=1.),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.9,.25,.12))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-2.,3.,1.2)))
        self.dyn_obs_list=[RigidObject(cfg=cfg)]
        self.motion_step=0
        return ['/World/ground',path]

    def set_case(self,speed,cross_time,direction,present):
        self.cross_speed=float(speed);self.cross_time=float(cross_time)
        self.cross_side=float(direction);self.present=bool(present)
        self.motion_step=0
        self.update_motion_state();self.write_motion()
        self.previous_obstacles=self.dyn_obs_state[:,:3].clone()

    def update_motion_state(self):
        t=self.motion_step*self.dt
        self.dyn_obs_state[:,0]=-2.
        self.dyn_obs_state[:,1]=self.cross_side*self.cross_speed*(self.cross_time-t) if self.present else 100.
        self.dyn_obs_state[:,2]=1.2
        self.dyn_obs_vel[:,0]=0.
        self.dyn_obs_vel[:,1]=-self.cross_side*self.cross_speed if self.present else 0.
        self.dyn_obs_vel[:,2]=0.
