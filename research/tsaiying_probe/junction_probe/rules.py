"""Paired control rules. Scan and sham have identical motion/gaze schedules."""
import math
import torch
from env import JunctionEnv


class Rule:
    def __init__(self, n, kind, device):
        assert kind in ('forward','scan','sham','slow','blind_wait')
        self.n,self.kind,self.device=n,kind,device
        self.scan_left=torch.zeros(n,dtype=torch.long,device=device)
        self.scanned=torch.zeros(n,dtype=torch.bool,device=device)
        self.last_y=torch.zeros(n,device=device)
        self.last_v=torch.zeros(n,device=device)
        self.last_t=torch.zeros(n,device=device)
        self.known=torch.zeros(n,dtype=torch.bool,device=device)

    def act(self,env,obs):
        x,v,t=env.x,env.v,env.step_no.float()*env.DT
        vis=obs[:,5]>0.5
        # Sham receives the same ordinary forward observations, but the
        # extra data acquired during the deliberately scheduled scan is hidden.
        if self.kind=='sham': vis &= self.scan_left==0
        self.known |= vis
        self.last_y=torch.where(vis,env.oy,self.last_y)
        self.last_v=torch.where(vis,env.ov,self.last_v)
        self.last_t=torch.where(vis,t,self.last_t)
        if self.kind in ('scan','sham'):
            trigger=(x>=-3.55)&~self.scanned
            self.scan_left=torch.where(trigger,torch.full_like(self.scan_left,12),self.scan_left)
            self.scanned |= trigger
        scanning=self.scan_left>0
        # Target yaw +65° during first 8 scan steps, then forward.
        desired_yaw=torch.where(self.scan_left>4,torch.full_like(x,math.radians(65)),torch.zeros_like(x))
        dyaw=torch.atan2(torch.sin(desired_yaw-env.yaw),torch.cos(desired_yaw-env.yaw))
        yawcmd=(dyaw/(env.YAW_RATE*env.DT)).clamp(-1,1)
        if self.kind in ('forward','slow'): yawcmd=-env.yaw/(env.YAW_RATE*env.DT)
        self.scan_left=(self.scan_left-1).clamp_min(0)
        # Predict whether the target will overlap the crossing at arrival.
        projected_y=self.last_y+self.last_v*(t-self.last_t)
        gap=(env.X_CROSS-x).clamp_min(0)
        accelerate=(env.SPEED**2-v.square()).clamp_min(0)/(2*env.ACCEL)
        t_cap=(env.SPEED-v).clamp_min(0)/env.ACCEL
        eta=torch.where(gap<=accelerate,
                        ((v.square()+2*env.ACCEL*gap).sqrt()-v)/env.ACCEL,
                        t_cap+(gap-accelerate)/env.SPEED)
        cross_y=projected_y+self.last_v*eta
        threat=self.known & (cross_y.abs()<.75) & (x<env.X_CROSS-.45)
        # If target has passed, do not keep waiting on stale memory.
        threat &= projected_y>-.65
        target=torch.where(threat,torch.zeros_like(x),torch.full_like(x,env.SPEED))
        if self.kind=='slow': target*=.55
        if self.kind=='blind_wait': target=torch.where(t<2.0,torch.zeros_like(target),target)
        speed_action=2*target/env.SPEED-1
        return torch.stack([speed_action,yawcmd],-1)


def evaluate_rules(layout_path,episodes=256,seed=10000,device='cpu',jitter_span=.5):
    rows=[]
    for kind in ('forward','scan','sham','slow','blind_wait'):
        env=JunctionEnv(episodes,layout_path,device,seed,fixed_scenarios=True,jitter_span=jitter_span)
        rule=Rule(episodes,kind,env.device)
        obs=env.observe()
        initial_oy=env.oy.clone()
        terminal=torch.zeros(episodes,dtype=torch.bool,device=device)
        records=[]
        for _ in range(env.MAX_STEPS):
            action=rule.act(env,obs)
            obs,_,done,info=env.step(action)
            new=done&~terminal
            for i in torch.where(new)[0].tolist():
                records.append(dict(rule=kind,episode=i,scenario=int(info['scenario'][i]),
                                    initial_obstacle_y=float(initial_oy[i]),
                                    success=int(info['success'][i]),collision=int(info['collision'][i]),
                                    timeout=int(info['timeout'][i]),duration_s=float(env.step_no[i]*env.DT),
                                    first_visible_s=float(info['first_visible'][i]*env.DT) if info['first_visible'][i]>=0 else None))
            terminal|=done
            if terminal.all():break
            env.reset(done)
        assert len(records)==episodes,(kind,len(records))
        rows.extend(records)
    return sorted(rows,key=lambda r:(r['rule'],r['episode']))
