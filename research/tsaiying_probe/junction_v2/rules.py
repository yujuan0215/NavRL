import math
import torch
from env import JunctionV2, make_bank, DEFAULT_LAYOUT


class Rule:
    def __init__(self,n,kind,device):
        assert kind in ('forward','scan','sham','conditional_scan','conditional_sham','blind_wait','slow','gated_scan')
        self.kind=kind
        self.left=torch.zeros(n,dtype=torch.long,device=device)
        self.scanned=torch.zeros(n,dtype=torch.bool,device=device)
        self.known=torch.zeros(n,dtype=torch.bool,device=device)
        self.yielding=torch.zeros(n,dtype=torch.bool,device=device)
        self.gate=torch.zeros(n,dtype=torch.bool,device=device)
        self.last_y=torch.zeros(n,device=device);self.last_v=self.last_y.clone();self.last_t=self.last_y.clone()

    def act(self,e,obs):
        t=e.step_no.float()*e.DT
        vis=obs[:,5]>.5
        if self.kind in ('sham','conditional_sham'):vis &= self.left==0
        self.known|=vis
        self.last_y=torch.where(vis,e.oy,self.last_y)
        self.last_v=torch.where(vis,e.ov,self.last_v)
        self.last_t=torch.where(vis,t,self.last_t)
        scanning_type=self.kind in ('scan','sham','conditional_scan','conditional_sham','gated_scan')
        high=(e.prior>.5) if self.kind.startswith('conditional') else (self.gate if self.kind=='gated_scan' else torch.ones_like(self.scanned))
        if scanning_type:
            trigger=(e.x>=e.X_CROSS-1.55)&~self.scanned&high
            self.left=torch.where(trigger,torch.full_like(self.left,12),self.left)
            self.scanned|=trigger
        desired_yaw=torch.where(self.left>4,e.direction*math.radians(65),torch.zeros_like(e.x))
        yaw_cmd=(torch.atan2(torch.sin(desired_yaw-e.yaw),torch.cos(desired_yaw-e.yaw))/(e.YAW_RATE*e.DT)).clamp(-1,1)
        self.left=(self.left-1).clamp_min(0)
        gap=(e.X_CROSS-e.x).clamp_min(0)
        accelerate=(e.SPEED**2-e.v.square()).clamp_min(0)/(2*e.ACCEL)
        t_cap=(e.SPEED-e.v).clamp_min(0)/e.ACCEL
        eta=torch.where(gap<=accelerate,((e.v.square()+2*e.ACCEL*gap).sqrt()-e.v)/e.ACCEL,
                        t_cap+(gap-accelerate)/e.SPEED)
        current=self.last_y+self.last_v*(t-self.last_t)
        predicted=current+self.last_v*eta
        threat=self.known&(predicted.abs()<.85)&(e.x<e.X_CROSS-.45)&(current*e.direction>-.65)
        self.yielding=(self.yielding|threat)&(current*e.direction>-.7)
        target=torch.where(self.yielding,0.,e.SPEED)
        if self.kind=='blind_wait':target=torch.where(t<2.,0.,target)
        if self.kind=='slow':target=target*.55
        return torch.stack([2*target/e.SPEED-1,yaw_cmd],-1)


def evaluate(kind,n=1024,seed=20000,split='test',sensing='opaque',device='cpu',calibration_path=None):
    bank=make_bank(n,seed,split)
    e=JunctionV2(n,DEFAULT_LAYOUT,device,seed,bank,sensing,calibration_path)
    r=Rule(n,kind,e.device)
    obs=e.observe();terminal=torch.zeros(n,dtype=torch.bool,device=e.device)
    first_y=e.oy.clone();look_sum=torch.zeros(n,device=e.device);look_steps=torch.zeros(n,device=e.device)
    total_return=torch.zeros(n,device=e.device)
    rows=[]
    for _ in range(e.MAX_STEPS):
        pre=(e.x<e.X_CROSS-.8)&~terminal
        look_sum+=torch.where(pre,e.yaw.abs(),0.)
        look_steps+=pre.float()
        a=r.act(e,obs)
        obs,reward,done,info=e.step(a)
        total_return+=torch.where(~terminal,reward,0.)
        new=done&~terminal
        for i in torch.where(new)[0].tolist():
            rows.append(dict(rule=kind,split=split,episode=i,prior=float(e.prior[i]),
                             direction=float(e.direction[i]),present=int(e.present[i]),
                             speed=float(e.speed[i]),cross_time=float(e.cross_time[i]),
                             gap_shift=float(e.gap_shift[i]),lane_shift=float(e.lane_shift[i]),
                             initial_obstacle_y=float(first_y[i]),success=int(info['success'][i]),
                             collision=int(info['collision'][i]),timeout=int(info['timeout'][i]),
                             duration_s=float(e.step_no[i]*e.DT),task_return=float(total_return[i]),
                             first_visible_s=float(info['first_visible'][i]*e.DT) if info['first_visible'][i]>=0 else None,
                             mean_pre_yaw_abs=float(look_sum[i]/look_steps[i].clamp_min(1))))
        terminal|=done
        if terminal.all():break
        e.reset(done);obs=e.observe()
    assert len(rows)==n,(kind,split,len(rows))
    return sorted(rows,key=lambda z:z['episode'])
