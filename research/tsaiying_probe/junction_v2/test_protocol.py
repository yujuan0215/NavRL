import torch
from env import JunctionV2,make_bank,DEFAULT_LAYOUT
from train import advantages


def main():
    b=make_bank(128,20000,'test')
    e=JunctionV2(128,DEFAULT_LAYOUT,'cpu',20000,b)
    assert set(e.shelf_names)=={'R2C1','R2C2','R3C1','R3C2'}
    assert e.r_ego==e.layout.DRONE_RADIUS and e.r_dyn==e.layout.OBSTACLE_WIDTH/2
    assert e.observe().shape==(128,12)
    hidden=~e.visibility()
    assert torch.all(e.observe()[hidden,6:8]==0)
    # A yaw turn changes the view while leaving the obstacle state unchanged.
    e.x[:]=e.X_CROSS-1.2;e.oy[:]=1.5;e.present[:]=1
    e.yaw[:]=0;front=e.visibility()
    e.yaw[:]=1.;side=e.visibility()
    assert (~front&side).any()
    # Public risk prior is correlated with presence, not a presence flag.
    assert set(b['prior'])=={.7,.02} or len(set(b['prior']))==2
    high=(b['prior']>.5);low=~high
    assert 0<b['present'][high].mean()<1 and 0<=b['present'][low].mean()<1
    train_gap=make_bank(128,20000,'test')['gap_shift']
    held_gap=make_bank(128,20000,'geometry_holdout')['gap_shift']
    assert abs(train_gap).max()<=.1 and abs(held_gap).min()>=.15
    r=torch.tensor([[1.,2.],[3.,4.]])
    d=torch.tensor([[False,True],[True,False]])
    a,_=advantages(r,d,torch.zeros_like(r),torch.zeros(2),'gr2po',gamma=.5)
    g=torch.tensor([[2.5,2.],[3.,4.]])
    expected=(g-g.mean(1,keepdim=True))/(g.std(1,keepdim=True,unbiased=True)+1e-6)
    assert torch.allclose(a,expected)
    print('PASS: shared geometry, masked observation, public prior, disjoint geometry holdout, GR2PO')


if __name__=='__main__':main()
