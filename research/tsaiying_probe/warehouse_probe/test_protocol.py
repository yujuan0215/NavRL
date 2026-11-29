"""Task geometry and controller observation contracts, without Isaac startup."""
import torch
from layout import SHELVES,START,GOAL,DRONE_RADIUS,segment_box
from controllers import RuleController


def test_visibility_contract():
    import sys
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    from navrl_visibility import visible_dynamic_input
    env=NS(num_envs=1,device='cpu',sensing='opaque',lidar_range=4.,lidar_vfov=(-89.,89.),
           dyn_obs_width_res=.25,max_obs_3d_height=1.,
           cfg=NS(algo=NS(feature_extractor=NS(dyn_obs_num=1))),
           root_state=torch.tensor([[[0.,0.,1.2,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]]),
           dyn_obs_state=torch.tensor([[1.,0.,1.2],[2.,0.,1.2],[-1.,0.,1.2]]),
           dyn_obs_vel=torch.zeros(3,3),dyn_obs_size=torch.ones(3,3)*.44,
           target_dir=torch.tensor([[[1.,0.,0.]]]),lidar=NS(cfg=NS(mesh_prim_paths=['mesh'])))
    distances=torch.tensor([[.2,float('inf'),float('inf')]])
    modules={'isaaclab.sensors':NS(RayCaster=NS(meshes={'mesh':None})),
             'isaaclab.utils.warp':NS(raycast_mesh=lambda *a,**kw:(None,distances,None,None)),
             'utils':NS(vec_to_new_frame=lambda value,frame:value)}
    with patch.dict(sys.modules,modules):
        obs,valid=visible_dynamic_input(env)
        assert valid.item() and obs[0,0,0,3].item()==2.
        env.dyn_obs_state[0,0]=1.5;env.dyn_obs_vel[0]=9.
        changed,_=visible_dynamic_input(env)
        assert torch.equal(obs,changed),'Hidden state leaked into actor input'
        env.sensing='transparent'
        transparent,_=visible_dynamic_input(env)
        assert transparent[0,0,0,3].item()==1.5


def main():
    test_visibility_contract()
    low=torch.tensor([[x-sx/2,y-sy/2,0.] for _,x,y,sx,sy,h in SHELVES])
    high=torch.tensor([[x+sx/2,y+sy/2,h] for _,x,y,sx,sy,h in SHELVES])
    assert len(SHELVES)==12
    # The nominal aisle is traversable in the absence of dynamic obstacles.
    assert not segment_box(torch.tensor(START)[None],torch.tensor(GOAL)[None],
                           low-DRONE_RADIUS,high+DRONE_RADIUS).any()
    # Both cross aisles genuinely connect all four shelf rows.
    for x in [-2.,2.]:
        assert not segment_box(torch.tensor([x,-5.,1.2])[None],torch.tensor([x,5.,1.2])[None],
                               low-.22,high+.22).any()
    ego=torch.zeros(1,1,13);ego[0,0,:3]=torch.tensor(START);ego[0,0,3]=1.
    td={('info','drone_state'):ego,
        ('agents','observation','lidar'):torch.zeros(1,1,36,4),
        ('agents','observation','dynamic_obstacle'):torch.zeros(1,1,5,10),
        ('agents','observation','direction'):torch.tensor([[[13.,0.,0.]]])}
    rays=torch.zeros(1,144,3);rays[:,:,0]=1.
    for name in ['direct','reactive_dwa','slow_dwa','peek_dwa']:
        command=RuleController(name,'cpu')(td,rays)
        assert command.shape==(1,3) and torch.isfinite(command).all()
        assert command.abs().max()<=1.2
    print('PASS: hidden-state counterfactual, visible-before-nearest selection, sensor transparency, 12 shelves, clear aisles, observation-only controllers')


if __name__=='__main__':main()
