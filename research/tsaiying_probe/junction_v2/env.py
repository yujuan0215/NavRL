"""Broader one-junction 2D task; geometry comes from shared warehouse layout.

The evaluation scenario bank is generated on CPU so every method and sensing
intervention receives exactly the same starts on CPU and CUDA.
"""
import math
import json
from pathlib import Path
import numpy as np
import torch

from geometry import DEFAULT_LAYOUT, load_layout, ray_box


def make_bank(n, seed, split='test'):
    """Frozen distributions. Test and geometry holdout are not training resets."""
    assert split in ('test','timing_holdout','geometry_holdout')
    rng=np.random.default_rng(seed)
    prior=np.where(np.arange(n)%2==0,.7,.02).astype('float32')
    direction=np.where((np.arange(n)//2)%2==0,1.,-1.).astype('float32')
    present=(rng.random(n)<prior).astype('float32')
    if split=='timing_holdout':
        speed=rng.uniform(.6,1.5,n).astype('float32')
        cross_time=rng.uniform(3.25,3.75,n).astype('float32')
    else:
        speed=rng.uniform(.7,1.3,n).astype('float32')
        cross_time=rng.uniform(2.7,3.8,n).astype('float32')
    if split=='geometry_holdout':
        side=rng.choice([-1.,1.],size=n)
        gap_shift=(side*rng.uniform(.15,.35,n)).astype('float32')
        lane_shift=rng.uniform(-.15,.15,n).astype('float32')
    else:
        gap_shift=rng.uniform(-.1,.1,n).astype('float32')
        lane_shift=rng.uniform(-.05,.05,n).astype('float32')
    return dict(prior=prior,direction=direction,present=present,
                speed=speed,cross_time=cross_time,gap_shift=gap_shift,lane_shift=lane_shift)


class JunctionV2:
    DT=.1;MAX_STEPS=90;SPEED=1.2;ACCEL=.5;YAW_RATE=2.
    X_CROSS=-2.;X_START=-4.4;X_GOAL=-.5

    def __init__(self,n,layout_path=DEFAULT_LAYOUT,device='cpu',seed=0,bank=None,sensing='opaque',
                 calibration_path=None):
        self.layout=load_layout(layout_path)
        self.device=torch.device(device);self.n=n;self.sensing=sensing
        self.rng=torch.Generator(device=self.device).manual_seed(seed)
        self.bank=bank
        s=[q for q in self.layout.SHELVES if q[1] in (-4.,0.) and abs(q[2])==1.3]
        assert len(s)==4
        self.base_boxes=torch.tensor([[x-w/2,y-d/2,x+w/2,y+d/2]
                                      for _,x,y,w,d,_ in s],dtype=torch.float32,device=self.device)
        self.shelf_names=[q[0] for q in s]
        self.r_ego=self.layout.DRONE_RADIUS;self.r_dyn=self.layout.OBSTACLE_WIDTH/2
        if calibration_path is not None:
            calibration=json.loads(Path(calibration_path).read_text())
            run=max(calibration['measured_runs'],key=lambda z:z['command_speed'])
            self.SPEED=round(run['actual_speed_at_zero_command'],3)
            self.ACCEL=self.SPEED**2/(2*run['stop_distance_m'])
            self.YAW_RATE=math.radians(65)/calibration['yaw_90pct_time_s']
            self.r_ego=max(self.r_ego,calibration['planar_envelope_radius_m']+.02)
        self.boxes=torch.empty(n,4,4,device=self.device)
        for name in ('x','v','yaw','oy','ov','prior','direction','present','speed','cross_time','gap_shift','lane_shift'):
            setattr(self,name,torch.empty(n,device=self.device))
        self.step_no=torch.empty(n,dtype=torch.long,device=self.device)
        self.first_visible=torch.empty(n,dtype=torch.long,device=self.device)
        self.done=torch.empty(n,dtype=torch.bool,device=self.device)
        self.obs_dim=12
        self.reset()

    def _draw(self):
        if self.bank is not None:
            return {k:torch.as_tensor(v,device=self.device) for k,v in self.bank.items()}
        R=lambda:torch.rand(self.n,generator=self.rng,device=self.device)
        prior=torch.where(R()<.5,.7,.02)
        return dict(prior=prior,direction=torch.where(R()<.5,1.,-1.),
                    present=(R()<prior).float(),speed=.7+.6*R(),cross_time=2.7+1.1*R(),
                    gap_shift=(R()-.5)*.2,lane_shift=(R()-.5)*.1)

    def reset(self,mask=None):
        if mask is None:mask=torch.ones(self.n,dtype=torch.bool,device=self.device)
        if not mask.any():return self.observe()
        spec=self._draw()
        for k,v in spec.items():
            old=getattr(self,k);old[mask]=v[mask]
        self.x[mask]=self.X_START;self.v[mask]=0;self.yaw[mask]=0
        self.step_no[mask]=0;self.first_visible[mask]=-1;self.done[mask]=False
        self.oy[mask]=torch.where(self.present[mask]>0,
                                  self.direction[mask]*self.speed[mask]*self.cross_time[mask],
                                  torch.full_like(self.speed[mask],100.))
        self.ov[mask]=torch.where(self.present[mask]>0,-self.direction[mask]*self.speed[mask],0.)
        box=self.base_boxes[None].expand(self.n,-1,-1).clone()
        # Move shelf columns apart/together and slightly move the transverse lane.
        left=box[:,:,0]<self.X_CROSS
        shift=torch.where(left,-self.gap_shift[:,None]/2,self.gap_shift[:,None]/2)
        box[:,:,0]+=shift;box[:,:,2]+=shift
        box[:,:,1]+=self.lane_shift[:,None];box[:,:,3]+=self.lane_shift[:,None]
        self.boxes[mask]=box[mask]
        return self.observe()

    def visibility(self):
        dx=self.X_CROSS-self.x
        rel=torch.stack([dx,self.oy],-1)
        dist=rel.norm(dim=-1)
        angle=torch.atan2(self.oy,dx)
        delta=torch.atan2(torch.sin(angle-self.yaw),torch.cos(angle-self.yaw))
        blocked=ray_box(torch.stack([self.x,torch.zeros_like(self.x)],-1),
                        torch.stack([torch.full_like(self.x,self.X_CROSS),self.oy],-1),self.boxes)
        if self.sensing in ('transparent','panoramic'):blocked=torch.zeros_like(blocked)
        in_fov=torch.ones_like(delta,dtype=torch.bool) if self.sensing=='panoramic' else delta.abs()<=math.pi/4
        vis=(self.present>0)&(dist<=4)&in_fov&~blocked
        if self.sensing=='no_early':vis &= self.x>=self.X_CROSS-.55
        if self.sensing=='no_side':vis &= self.yaw.abs()<=.25
        return vis

    def observe(self):
        vis=self.visibility()
        return torch.stack([(self.x-self.X_START)/4,self.v/self.SPEED,self.yaw.cos(),self.yaw.sin(),
                            (self.X_GOAL-self.x)/4,vis.float(),
                            torch.where(vis,self.oy,0.)/4,torch.where(vis,self.ov,0.)/2,
                            self.step_no.float()/self.MAX_STEPS,self.prior,self.direction,
                            self.gap_shift/.35],-1)

    def step(self,action):
        a=action.clamp(-1,1)
        oldx=self.x.clone();oldoy=self.oy.clone()
        desired=(a[:,0]+1)*(.5*self.SPEED)
        self.v+=(desired-self.v).clamp(-self.ACCEL*self.DT,self.ACCEL*self.DT)
        self.x+=self.v*self.DT
        self.yaw=torch.atan2(torch.sin(self.yaw+a[:,1]*self.YAW_RATE*self.DT),
                             torch.cos(self.yaw+a[:,1]*self.YAW_RATE*self.DT))
        self.oy+=self.ov*self.DT
        self.step_no+=1
        rx0,ry0=oldx-self.X_CROSS,-oldoy
        drx,dry=self.x-oldx,-(self.oy-oldoy)
        tau=(-(rx0*drx+ry0*dry)/(drx.square()+dry.square()).clamp_min(1e-8)).clamp(0,1)
        collision=(self.present>0)&((rx0+tau*drx).square()+(ry0+tau*dry).square()<(self.r_ego+self.r_dyn)**2)
        success=(self.x>=self.X_GOAL)&~collision
        timeout=(self.step_no>=self.MAX_STEPS)&~success&~collision
        self.done=success|collision|timeout
        # Higher observation cost makes low-risk decisions meaningful. There is
        # no reward for seeing; terminal safety and time remain the objective.
        reward=2*(self.x-oldx)-.04-.03*a[:,1].square()+12*success.float()-16*collision.float()-3*timeout.float()
        vis=self.visibility()
        self.first_visible=torch.where(vis&(self.first_visible<0),self.step_no,self.first_visible)
        return self.observe(),reward,self.done.clone(),dict(success=success,collision=collision,timeout=timeout,
                     visible=vis,first_visible=self.first_visible.clone())
