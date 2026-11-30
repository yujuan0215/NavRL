"""High-level PPO learns whether a scheduled side scan is worth its cost.

The low-level go/wait rule is frozen. The one binary action is chosen before
the episode from public risk/direction/map cues, without target presence/GT.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import torch
from torch import nn
from env import JunctionV2,make_bank,DEFAULT_LAYOUT
from rules import Rule


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,1))
        self.critic=nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x):return self.actor(x).squeeze(-1),self.critic(x).squeeze(-1)


def features(env):
    return torch.stack([env.prior,env.direction,env.gap_shift/.35,env.lane_shift/.15],-1)


def rollout(env,gate):
    rule=Rule(env.n,'gated_scan',env.device);rule.gate=gate.bool()
    obs=env.observe();active=torch.ones(env.n,dtype=torch.bool,device=env.device)
    returns=torch.zeros(env.n,device=env.device)
    duration=torch.zeros(env.n,device=env.device)
    success=torch.zeros(env.n,dtype=torch.bool,device=env.device)
    collision=success.clone();timeout=success.clone()
    yaw_sum=torch.zeros(env.n,device=env.device);pre_steps=yaw_sum.clone()
    for _ in range(env.MAX_STEPS):
        pre=(env.x<env.X_CROSS-.8)&active
        yaw_sum+=torch.where(pre,env.yaw.abs(),0.)
        pre_steps+=pre.float()
        a=rule.act(env,obs)
        obs,r,done,info=env.step(a)
        returns+=torch.where(active,r,0.)
        duration+=active.float()*env.DT
        success|=info['success']&active
        collision|=info['collision']&active
        timeout|=info['timeout']&active
        active &= ~done
        if not active.any():break
    assert not active.any()
    return dict(returns=returns,duration=duration,success=success,collision=collision,
                timeout=timeout,yaw_deg=yaw_sum/pre_steps.clamp_min(1)*180/math.pi)


def train(seed=0,iters=200,n=512,device='cpu'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    dev=torch.device(device);net=Gate().to(dev)
    opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    path=Path('results')/f'gate_ppo_s{seed}';path.mkdir(parents=True,exist_ok=True)
    history=[]
    for it in range(iters):
        env=JunctionV2(n,DEFAULT_LAYOUT,dev,seed=seed*100000+it)
        x=features(env)
        with torch.no_grad():
            logits,old_v=net(x)
            d=torch.distributions.Bernoulli(logits=logits)
            gate=d.sample();old_lp=d.log_prob(gate)
            res=rollout(env,gate)
            returns=res['returns']
            adv=(returns-old_v)
            adv=(adv-adv.mean())/(adv.std()+1e-6)
        for _ in range(4):
            logits,v=net(x)
            dist=torch.distributions.Bernoulli(logits=logits)
            ratio=(dist.log_prob(gate)-old_lp).exp()
            loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            loss+=.5*(v-returns).square().mean()-.002*dist.entropy().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
        high=env.prior>.5
        row=dict(iteration=it+1,episodes=(it+1)*n,success=float(res['success'].float().mean()),
                 duration_s=float(res['duration'].mean()),
                 high_scan=float(gate[high].mean()),low_scan=float(gate[~high].mean()),
                 high_success=float(res['success'][high].float().mean()),
                 low_success=float(res['success'][~high].float().mean()))
        history.append(row)
        if it%20==0 or it==iters-1:print('GATE',seed,row,flush=True)
    with (path/'train.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    torch.save(dict(net=net.state_dict(),seed=seed,iters=iters,
                    layout_sha256=hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()),path/'policy.pt')


def evaluate(seed=0,n=1024,device='cpu',kind='gate_ppo'):
    dev=torch.device(device);path=Path('results')/f'{kind}_s{seed}'
    ck=torch.load(path/'policy.pt',map_location=dev,weights_only=False)
    assert ck['layout_sha256']==hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()
    net=Gate().to(dev);net.load_state_dict(ck['net']);net.eval()
    rows=[]
    for split in ('test','timing_holdout','geometry_holdout'):
        env=JunctionV2(n,DEFAULT_LAYOUT,dev,20000,make_bank(n,20000,split))
        with torch.no_grad():
            logits,_=net(features(env))
            gate=(logits>=0).float()
            res=rollout(env,gate)
        for i in range(n):
            rows.append(dict(seed=seed,split=split,episode=i,prior=float(env.prior[i]),
                             direction=float(env.direction[i]),present=int(env.present[i]),
                             speed=float(env.speed[i]),cross_time=float(env.cross_time[i]),
                             gap_shift=float(env.gap_shift[i]),lane_shift=float(env.lane_shift[i]),
                             scan=int(gate[i]),success=int(res['success'][i]),
                             collision=int(res['collision'][i]),timeout=int(res['timeout'][i]),
                             duration_s=float(res['duration'][i]),yaw_deg=float(res['yaw_deg'][i])))
        high=env.prior>.5
        print('GATE_EVAL',seed,split,'success',float(res['success'].float().mean()),
              'high_scan',float(gate[high].mean()),'low_scan',float(gate[~high].mean()),flush=True)
    with (path/'eval.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','eval'))
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--iters',type=int,default=200)
    p.add_argument('--envs',type=int,default=512)
    p.add_argument('--episodes',type=int,default=1024)
    p.add_argument('--device',default='cpu')
    p.add_argument('--kind',choices=('gate_ppo','gate_paired'),default='gate_ppo')
    a=p.parse_args()
    train(a.seed,a.iters,a.envs,a.device) if a.mode=='train' else evaluate(a.seed,a.episodes,a.device,a.kind)
