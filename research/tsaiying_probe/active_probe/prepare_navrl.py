"""Create an isolated snapshot; never edit the shared NavRL source tree."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='/workspace/NavRL/isaac-training')
    p.add_argument('--target',default='navrl_snapshot/isaac-training')
    p.add_argument('--minimal',action='store_true')
    a=p.parse_args()
    source,target=Path(a.source),Path(a.target)
    if target.exists():
        raise SystemExit('Snapshot already exists; use another target to preserve results.')
    scripts=target/'training/scripts';scripts.mkdir(parents=True)
    for f in (source/'training/scripts').glob('*.py'):
        shutil.copy2(f,scripts/f.name)
    shutil.copytree(source/'training/cfg',target/'training/cfg')
    (target/'third_party').symlink_to(source/'third_party',target_is_directory=True)
    helper=Path(__file__).with_name('navrl_visibility.py')
    shutil.copy2(helper,scripts/helper.name)
    env=scripts/'env.py';text=env.read_text()
    original=hashlib.sha256(text.encode()).hexdigest()
    marker='        return TensorDict({\n            "agents": TensorDict('
    assert text.count(marker)==1,'Unexpected environment layout; inspect before patching'
    text=text.replace(marker,'        from navrl_visibility import filter_actor_observations\n'
                      '        obs = filter_actor_observations(self, obs)\n\n'+marker)
    if a.minimal:
        text=minimal_scene(text)
    env.write_text(text)
    manifest=dict(source=str(source),source_env_sha256=original,
                  patched_env_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  minimal_scene=a.minimal,
                  limitation=('Minimal deterministic single-drone/shelf/obstacle scene. Original drone dynamics, '
                              'reward and controller are retained; obstacle trajectory and spawn/goal change. '
                              if a.minimal else 'Visibility adapter only; original dynamics, collision, reward, controller remain unchanged. ')
                  +'Actor shape remains compatible; explicit validity mask is audit metadata, not an added network input.')
    (target.parent/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


def minimal_scene(text):
    # Fixed shelf written into the terrain mesh, so the existing LiDAR/Warp
    # raycaster sees the actual same occluder as PhysX collision geometry.
    marker='    obs_width_min = int(cfg.obstacle_width_range[0] / cfg.horizontal_scale)'
    replacement='''    hf = np.zeros((width_pixels, length_pixels), dtype=np.int16)
    # NavRL TerrainGenerator centers this 40 x 40 m mesh at the world origin.
    x0 = int((cfg.size[0] / 2 - .35) / cfg.horizontal_scale)
    x1 = int((cfg.size[0] / 2 + .35) / cfg.horizontal_scale)
    y0 = int((cfg.size[1] / 2 + .4) / cfg.horizontal_scale)
    y1 = int((cfg.size[1] / 2 + 2.6) / cfg.horizontal_scale)
    hf[x0:x1, y0:y1] = round(2.5 / cfg.vertical_scale)
    return hf

'''+marker
    assert text.count(marker)==1
    text=text.replace(marker,replacement)
    start=text.index('        # Dynamic Obstacles\n')
    end=text.index('    def _set_specs(self):',start)
    custom='''        # Single fixed-height moving obstacle; one shared world, one UAV.
        assert self.num_envs == 1, "Minimal physical scene requires env.num_envs=1"
        assert self.cfg.algo.feature_extractor.dyn_obs_num == 1
        self.cfg.env_dyn.num_obstacles = 1
        self.dyn_obs_num_of_each_category = 1
        self.dyn_obs_width_res = 1.0
        self.max_obs_3d_height, self.max_obs_2d_height = 1.0, 5.0
        self.dyn_obs_state = torch.zeros(1, 13, device=self.device)
        self.dyn_obs_state[:, 3] = 1.
        self.dyn_obs_state[0, :3] = torch.tensor([1., 1.5, 1.], device=self.device)
        self.dyn_obs_vel = torch.zeros(1, 3, device=self.device)
        self.dyn_obs_size = torch.tensor([[.44, .44, .44]], device=self.device)
        self.dyn_obs_step_count = 0
        prim_utils.create_prim('/World/ProbeObstacle', 'Xform')
        obj_cfg = RigidObjectCfg(
            prim_path='/World/ProbeObstacle/Cuboid',
            spawn=sim_utils.CuboidCfg(size=(.44,.44,.44),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.),
                collision_props=sim_utils.CollisionPropertiesCfg()),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(1.,1.5,1.)))
        self.dyn_obs_list = [RigidObject(cfg=obj_cfg)]

    def move_dynamic_obstacle(self):
        theta = self.dyn_obs_step_count * self.cfg.sim.dt + .6
        self.dyn_obs_state[0, :3] = torch.tensor([1., .55 + 1.6*np.sin(theta), 1.], device=self.device)
        self.dyn_obs_vel[0, 1] = 1.6*np.cos(theta)
        obj = self.dyn_obs_list[0]
        obj.write_root_state_to_sim(self.dyn_obs_state)
        obj.write_data_to_sim()
        obj.update(self.cfg.sim.dt)
        self.dyn_obs_step_count += 1

'''
    text=text[:start]+custom+text[end:]
    marker='    def reset_target(self, env_ids: torch.Tensor):\n'
    assert text.count(marker)==1
    text=text.replace(marker,marker+'''        self.target_pos[env_ids] = torch.tensor([2.6, 0., 1.], device=self.device)
        return
''')
    start=text.index('        if (self.training):',text.index('    def _reset_idx'))
    end=text.index('        # Coordinate change: after reset',start)
    text=text[:start]+'''        pos = torch.zeros(len(env_ids), 1, 3, device=self.device)
        pos[:, 0, 0] = -2.2
        pos[:, 0, 2] = 1.
        self.dyn_obs_step_count = 0
'''+text[end:]
    return text


if __name__=='__main__': main()
