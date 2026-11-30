"""Matched feedforward PPO, immediate-reward GRPO, and GR2PO screen.

GR2PO follows Wang et al. (arXiv:2609.19850v1) Eqs. 3-8: zero-tail
discounted return, same-time parallel-env normalization, advantage clipping,
and PPO-style ratio clipping. This is an independent implementation.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import torch
from torch import nn
from env import JunctionV2, make_bank, DEFAULT_LAYOUT


class Actor(nn.Module):
    def __init__(self, obs_dim=12):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(obs_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,2))
        self.logstd=nn.Parameter(torch.full((2,),-.5))
        nn.init.orthogonal_(self.net[-1].weight,.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,obs):return self.net(obs)
    def dist(self,obs):return torch.distributions.Normal(self(obs),self.logstd.clamp(-3,0).exp())


class Critic(nn.Module):
    def __init__(self,obs_dim=12):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(obs_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
    def forward(self,obs):return self.net(obs).squeeze(-1)


def advantages(reward,done,old_value,last_value,method,gamma=.99,lam=.95):
    T,B=reward.shape
    if method=='ppo':
        adv=torch.zeros_like(reward);gae=torch.zeros(B,device=reward.device)
        for t in range(T-1,-1,-1):
            next_v=last_value if t==T-1 else old_value[t+1]
            live=(~done[t]).float()
            delta=reward[t]+gamma*next_v*live-old_value[t]
            gae=delta+gamma*lam*live*gae
            adv[t]=gae
        return adv,(adv+old_value)
    if method=='grpo':
        signal=reward
    elif method=='gr2po':
        signal=torch.zeros_like(reward);carry=torch.zeros(B,device=reward.device)
        for t in range(T-1,-1,-1):
            carry=reward[t]+gamma*(~done[t]).float()*carry
            signal[t]=carry
    else:raise ValueError(method)
    # The paper groups independent environments at each rollout time index.
    mean=signal.mean(dim=1,keepdim=True)
    std=signal.std(dim=1,keepdim=True,unbiased=True)
    return ((signal-mean)/(std+1e-6)).clamp(-5,5),None


def train(method,seed,layout,device,iters=180,n=256,horizon=90,out='results'):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    dev=torch.device(device)
    env=JunctionV2(n,layout,dev,seed)
    actor=Actor().to(dev)
    critic=Critic().to(dev) if method=='ppo' else None
    opt=torch.optim.Adam(list(actor.parameters())+(list(critic.parameters()) if critic else []),lr=3e-4)
    path=Path(out)/f'{method}_s{seed}';path.mkdir(parents=True,exist_ok=True)
    history=[];t0=time.time()
    obs=env.observe()
    for it in range(iters):
        bo=[];ba=[];bl=[];bv=[];br=[];bd=[]
        finished=success=collision=0
        with torch.no_grad():
            for _ in range(horizon):
                dist=actor.dist(obs);action=dist.sample()
                bo.append(obs);ba.append(action);bl.append(dist.log_prob(action).sum(-1))
                if critic: bv.append(critic(obs))
                obs,reward,done,info=env.step(action)
                br.append(reward);bd.append(done)
                finished+=int(done.sum());success+=int(info['success'].sum());collision+=int(info['collision'].sum())
                env.reset(done)
                obs=env.observe()
            old_v=torch.stack(bv) if critic else torch.zeros(horizon,n,device=dev)
            adv,ret=advantages(torch.stack(br),torch.stack(bd),old_v,
                               critic(obs) if critic else torch.zeros(n,device=dev),method)
            if method=='ppo':adv=(adv-adv.mean())/(adv.std()+1e-6)
        BO=torch.stack(bo).reshape(-1,12);BA=torch.stack(ba).reshape(-1,2)
        BL=torch.stack(bl).reshape(-1);A=adv.reshape(-1)
        R=ret.reshape(-1) if ret is not None else None
        losses=[]
        for _ in range(4):
            perm=torch.randperm(BO.shape[0],device=dev)
            for idx in perm.split(2048):
                dist=actor.dist(BO[idx])
                logp=dist.log_prob(BA[idx]).sum(-1)
                ratio=(logp-BL[idx]).exp()
                pg=-torch.minimum(ratio*A[idx],ratio.clamp(.8,1.2)*A[idx]).mean()
                ent=dist.entropy().sum(-1).mean()
                bound=(actor(BO[idx]).abs()-1).clamp_min(0).square().mean()
                vloss=.5*(critic(BO[idx])-R[idx]).square().mean() if critic else torch.zeros((),device=dev)
                loss=pg+.5*vloss-.002*ent+.1*bound
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters())+(list(critic.parameters()) if critic else []),.5)
                opt.step()
                losses.append(float(loss.detach()))
        record=dict(iteration=it+1,transitions=(it+1)*horizon*n,episodes=finished,
                    success_rate=success/max(finished,1),collision_rate=collision/max(finished,1),
                    loss=sum(losses)/len(losses),wall_s=time.time()-t0)
        history.append(record)
        if it%10==0 or it==iters-1:
            print(method,seed,record,flush=True)
    with (path/'train.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    torch.save({'actor':actor.state_dict(),'critic':critic.state_dict() if critic else None,
                'method':method,'seed':seed,'iters':iters,'n':n,'horizon':horizon,
                'layout_sha256':hashlib.sha256(Path(layout).read_bytes()).hexdigest()},path/'policy.pt')


def evaluate(method,seed,layout,device,episodes=1024,out='results'):
    dev=torch.device(device)
    ckpt=torch.load(Path(out)/f'{method}_s{seed}'/'policy.pt',map_location=dev,weights_only=False)
    assert ckpt['layout_sha256']==hashlib.sha256(Path(layout).read_bytes()).hexdigest()
    actor=Actor().to(dev);actor.load_state_dict(ckpt['actor']);actor.eval()
    rows=[]
    conditions=('opaque','transparent','panoramic','no_early','no_side','fixed_yaw',
                'timing_holdout','geometry_holdout')
    for sensing in conditions:
        split=sensing if sensing in ('timing_holdout','geometry_holdout') else 'test'
        sensor='opaque' if sensing in ('fixed_yaw','timing_holdout','geometry_holdout') else sensing
        bank=make_bank(episodes,20000,split)
        env=JunctionV2(episodes,layout,dev,20000,bank,sensor)
        obs=env.observe();terminal=torch.zeros(episodes,dtype=torch.bool,device=dev)
        initial_oy=env.oy.clone()
        yaw_sum=torch.zeros(episodes,device=dev);pre_steps=torch.zeros(episodes,device=dev)
        scan_steps=torch.zeros(episodes,device=dev)
        brake_distance=torch.full((episodes,),float('nan'),device=dev)
        brake_ttc=torch.full((episodes,),float('nan'),device=dev)
        with torch.no_grad():
            for _ in range(env.MAX_STEPS):
                action=actor(obs)
                if sensing=='fixed_yaw': action[:,1]=0
                pre=(env.x<env.X_CROSS-.8)&~terminal
                yaw_sum+=torch.where(pre,env.yaw.abs(),torch.zeros_like(env.yaw))
                pre_steps+=pre.float()
                scan_steps+=(pre&(env.yaw.abs()>.4)).float()
                braking=(action[:,0]<-.5)&(env.v>.5)&(env.x<env.X_CROSS)&~terminal&torch.isnan(brake_distance)
                brake_distance=torch.where(braking,env.X_CROSS-env.x,brake_distance)
                brake_ttc=torch.where(braking,env.oy.abs()/env.speed.clamp_min(.01),brake_ttc)
                obs,_,done,info=env.step(action)
                new=done&~terminal
                for i in torch.where(new)[0].tolist():
                    bd=float(brake_distance[i]);bt=float(brake_ttc[i])
                    rows.append(dict(method=method,seed=seed,sensing=sensing,episode=i,
                                     initial_obstacle_y=float(initial_oy[i]),
                                     prior=float(env.prior[i]),direction=float(env.direction[i]),
                                     present=int(env.present[i]),speed=float(env.speed[i]),
                                     cross_time=float(env.cross_time[i]),gap_shift=float(env.gap_shift[i]),
                                     lane_shift=float(env.lane_shift[i]),success=int(info['success'][i]),
                                     collision=int(info['collision'][i]),timeout=int(info['timeout'][i]),
                                     duration_s=float(env.step_no[i]*env.DT),
                                     first_visible_s=float(info['first_visible'][i]*env.DT) if info['first_visible'][i]>=0 else None,
                                     mean_pre_yaw_abs=float(yaw_sum[i]/pre_steps[i].clamp_min(1)),
                                     scan_steps=int(scan_steps[i]),brake_distance_m=bd if bd==bd else None,
                                     brake_ttc_s=bt if bt==bt else None))
                terminal|=done
                if terminal.all():break
                env.reset(done);obs=env.observe()
        assert len([r for r in rows if r['sensing']==sensing])==episodes
    path=Path(out)/f'{method}_s{seed}'
    with (path/'eval.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('EVAL',method,seed,{s:sum(r['success'] for r in rows if r['sensing']==s)/episodes for s in conditions},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','eval'])
    p.add_argument('--method',choices=['ppo','grpo','gr2po'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--layout',type=Path,default=DEFAULT_LAYOUT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--iters',type=int,default=180)
    p.add_argument('--envs',type=int,default=256)
    p.add_argument('--episodes',type=int,default=1024)
    p.add_argument('--out',default='results')
    a=p.parse_args()
    if a.mode=='train':train(a.method,a.seed,a.layout,a.device,a.iters,a.envs,out=a.out)
    else:evaluate(a.method,a.seed,a.layout,a.device,a.episodes,a.out)
