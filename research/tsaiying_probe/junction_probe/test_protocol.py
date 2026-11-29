import torch
from env import JunctionEnv, DEFAULT_LAYOUT
from train import advantages


def main():
    env=JunctionEnv(4,DEFAULT_LAYOUT,'cpu',0,fixed_scenarios=True)
    assert set(env.shelf_names)=={'R2C1','R2C2','R3C1','R3C2'}
    assert env.radius==env.layout.DRONE_RADIUS
    assert env.obs_radius==env.layout.OBSTACLE_WIDTH/2
    env.x[:]=-3.3;env.oy[:]=1.5;env.yaw[:]=0
    front=env.visibility()
    env.yaw[:]=1.0
    side=env.visibility()
    assert (~front & side).any(),(front,side)
    hidden=env.observe()[~side]
    assert (hidden[:,6:8]==0).all()
    reward=torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
    done=torch.tensor([[False,True],[True,False],[False,False]])
    a,_=advantages(reward,done,torch.zeros_like(reward),torch.zeros(2),'gr2po',gamma=.5)
    G=torch.tensor([[2.5,2.],[3.,7.],[5.,6.]])
    expected=((G-G.mean(1,keepdim=True))/(G.std(1,keepdim=True,unbiased=True)+1e-6)).clamp(-5,5)
    assert torch.allclose(a,expected)
    p,_=advantages(reward,done,torch.zeros_like(reward),torch.zeros(2),'grpo')
    assert torch.allclose(p,((reward-reward.mean(1,keepdim=True))/(reward.std(1,keepdim=True)+1e-6)).clamp(-5,5))
    print('PASS: shared layout, FOV visibility, hidden fields, GR2PO return boundaries/group normalization')


if __name__=='__main__':main()
