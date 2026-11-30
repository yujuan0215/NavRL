"""Two-context policy gradient: learn a scan probability for each public prior.

Counterfactual paired returns are training supervision. No hidden obstacle
state is fed to the deployed gate. This isolates the question of *when* to
observe from continuous flight-control learning.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import torch
from torch import nn
from env import JunctionV2,make_bank,DEFAULT_LAYOUT
from train_gate import rollout


class ContextGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits=nn.Parameter(torch.zeros(2)) # index 0=low, 1=high public risk

    def forward(self,prior):return self.logits[(prior>.5).long()]


def train(seed,iters=120,n=512):
    torch.set_num_threads(1);torch.manual_seed(seed)
    net=ContextGate();opt=torch.optim.Adam(net.parameters(),lr=.05)
    path=Path('results')/f'gate_context_s{seed}';path.mkdir(parents=True,exist_ok=True)
    rows=[]
    for it in range(iters):
        bank=make_bank(n,seed*100000+it,'test')
        e0=JunctionV2(n,DEFAULT_LAYOUT,'cpu',0,bank)
        e1=JunctionV2(n,DEFAULT_LAYOUT,'cpu',0,bank)
        with torch.no_grad():
            no=rollout(e0,torch.zeros(n));yes=rollout(e1,torch.ones(n))
            delta=yes['returns']-no['returns']
        p=torch.sigmoid(net(e0.prior))
        loss=-(p*delta).mean()-.001*torch.distributions.Bernoulli(probs=p).entropy().mean()
        opt.zero_grad();loss.backward();opt.step()
        high=e0.prior>.5
        row=dict(iteration=it+1,paired_scenarios=(it+1)*n,
                 high_scan_probability=float(torch.sigmoid(net.logits[1]).detach()),
                 low_scan_probability=float(torch.sigmoid(net.logits[0]).detach()),
                 high_return_delta=float(delta[high].mean()),low_return_delta=float(delta[~high].mean()))
        rows.append(row)
        if it%20==0 or it==iters-1:print('CONTEXT',seed,row,flush=True)
    with (path/'train.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    torch.save(dict(net=net.state_dict(),seed=seed,iters=iters,method='paired_context_policy_gradient',
                    layout_sha256=hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()),path/'policy.pt')


def evaluate(seed,n=1024):
    path=Path('results')/f'gate_context_s{seed}'
    ck=torch.load(path/'policy.pt',map_location='cpu',weights_only=False)
    assert ck['layout_sha256']==hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()
    net=ContextGate();net.load_state_dict(ck['net'])
    rows=[]
    for split in ('test','timing_holdout','geometry_holdout'):
        env=JunctionV2(n,DEFAULT_LAYOUT,'cpu',20000,make_bank(n,20000,split))
        with torch.no_grad():
            prob=torch.sigmoid(net(env.prior));gate=(prob>=.5).float()
            result=rollout(env,gate)
        for i in range(n):
            rows.append(dict(seed=seed,split=split,episode=i,prior=float(env.prior[i]),
                             direction=float(env.direction[i]),present=int(env.present[i]),
                             speed=float(env.speed[i]),cross_time=float(env.cross_time[i]),
                             gap_shift=float(env.gap_shift[i]),lane_shift=float(env.lane_shift[i]),
                             scan=int(gate[i]),scan_probability=float(prob[i]),
                             success=int(result['success'][i]),collision=int(result['collision'][i]),
                             timeout=int(result['timeout'][i]),duration_s=float(result['duration'][i]),
                             yaw_deg=float(result['yaw_deg'][i])))
        high=env.prior>.5
        print('CONTEXT_EVAL',seed,split,'success',float(result['success'].float().mean()),
              'high_scan',float(gate[high].mean()),'low_scan',float(gate[~high].mean()),flush=True)
    with (path/'eval.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','eval'))
    p.add_argument('--seed',type=int,default=0);p.add_argument('--iters',type=int,default=120)
    p.add_argument('--envs',type=int,default=512);p.add_argument('--episodes',type=int,default=1024)
    a=p.parse_args()
    train(a.seed,a.iters,a.envs) if a.mode=='train' else evaluate(a.seed,a.episodes)
