"""Scientific validity checks: visibility, hidden-state leakage, pairing, collision."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from env import ProbeEnv, segment_box


def test_slab_parallel():
    start=torch.tensor([[-2.,0.],[-2.,2.],[0.,0.]])
    end=torch.tensor([[2.,0.],[2.,2.],[0.,2.]])
    hit,_=segment_box(start,end,torch.tensor([-.5,-.5]),torch.tensor([.5,.5]))
    assert hit.tolist()==[True,False,True]


def test_hidden_counterfactual_and_sideways_visibility():
    env=ProbeEnv(1)
    env.pos[:]=torch.tensor([[-1.,0.]])
    env.obstacle[:]=torch.tensor([[1.,1.5]])
    assert not env.visibility().item()
    obs=env.observe().clone()
    env.obstacle[:]=torch.tensor([[1.,1.8]])
    env.obstacle_vel[:]=torch.tensor([[.4,-.9]])
    assert not env.visibility().item()
    assert torch.equal(obs,env.observe()),'Hidden state leaked into actor observation'
    env.obstacle[:]=torch.tensor([[1.,1.5]])
    env.pos[:]=torch.tensor([[-1.,-2.]])
    assert env.visibility().item(),'Viewing movement must reveal the target'


def test_transparent_preserves_geometry_and_pairing():
    a,b=ProbeEnv(8,seed=77),ProbeEnv(8,seed=77,sensing='transparent')
    assert torch.equal(a.phase,b.phase)
    assert torch.equal(a.obstacle,b.obstacle)
    for env in [a,b]:
        env.pos[:]=torch.tensor([[-1.,1.]])
    for _ in range(15):
        _,ra,da,ia=a.step(torch.tensor([[1.,0.]]).expand(8,-1))
        _,rb,db,ib=b.step(torch.tensor([[1.,0.]]).expand(8,-1))
        assert torch.equal(a.pos,b.pos)
        assert torch.equal(ia['collision'],ib['collision'])
        assert torch.equal(ra,rb),'Sensor ablation changed the task reward'
    assert ia['static_collision'].any() or a.pos[0,0]>-.5


def test_hidden_obstacle_still_collides():
    env=ProbeEnv(1,sensing='unhelpful')
    env.pos[:]=torch.tensor([[.1,0.]])
    env.cross_x[:]=.2
    env.phase[:]=torch.asin(torch.tensor(-.55)/env.amplitude)
    env.omega[:]=0
    env.update_obstacle()
    assert not env.visibility().item()
    _,_,done,info=env.step(torch.zeros(1,2))
    assert done.item() and info['moving_collision'].item()


def test_navrl_visible_selection_before_topk():
    # Unit-test real adapter with controlled ray distances. PhysX geometry is
    # independently verified by isaac_scene_check.py in the actual container.
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    from navrl_visibility import visible_dynamic_input
    env=NS(num_envs=1,device='cpu',lidar_range=5.,lidar_vfov=(-89.,89.),
           dyn_obs_width_res=.25,max_obs_3d_height=1.,
           cfg=NS(algo=NS(feature_extractor=NS(dyn_obs_num=1))),
           root_state=torch.tensor([[[0.,0.,1.,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]]]),
           dyn_obs_state=torch.tensor([[1.,0.,1.],[2.,0.,1.],[-1.,0.,1.]]),
           dyn_obs_vel=torch.zeros(3,3),dyn_obs_size=torch.ones(3,3)*.5,
           target_dir=torch.tensor([[[1.,0.,0.]]]),
           lidar=NS(cfg=NS(mesh_prim_paths=['mesh'])))
    distances=torch.tensor([[.5,float('inf'),float('inf')]])
    modules={'isaaclab.sensors':NS(RayCaster=NS(meshes={'mesh':None})),
             'isaaclab.utils.warp':NS(raycast_mesh=lambda *a,**kw:(None,distances,None,None)),
             'utils':NS(vec_to_new_frame=lambda value,frame:value)}
    with patch.dict(sys.modules,modules):
        obs,valid=visible_dynamic_input(env)
        assert valid.item() and obs[0,0,0,3].item()==2.,'Hidden nearest target displaced visible target'
        env.dyn_obs_state[0,0]=1.5;env.dyn_obs_vel[0]=9.
        changed,_=visible_dynamic_input(env)
        assert torch.equal(obs,changed),'Hidden state changed NavRL actor input'
        distances[:]=.1
        empty,valid=visible_dynamic_input(env)
        assert not valid.any() and torch.equal(empty,torch.zeros_like(empty))


if __name__=='__main__':
    for fn in [test_slab_parallel,test_hidden_counterfactual_and_sideways_visibility,
               test_transparent_preserves_geometry_and_pairing,test_hidden_obstacle_still_collides,
               test_navrl_visible_selection_before_topk]:
        fn();print('PASS',fn.__name__)
