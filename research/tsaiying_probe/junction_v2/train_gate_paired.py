"""Train scan/no-scan policy from paired task-return rollouts, no sight bonus.

Both actions are simulated from each *training* initial state. The actor sees
only public cues; paired outcomes reduce variance for the rare low-risk event.
This is a binary contextual policy-gradient screen, not PPO or GR2PO.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import torch
from env import JunctionV2,make_bank,DEFAULT_LAYOUT
from train_gate import Gate,features,rollout,evaluate


def train(seed=0,iters=120,n=512,device='cpu'):
    torch.set_num_threads(1);torch.manual_seed(seed)
    dev=torch.device(device);net=Gate().to(dev)
    # Only the actor is optimized; the critic module is not used here.
    opt=torch.optim.Adam(net.actor.parameters(),lr=2e-3)
    path=Path('results')/f'gate_paired_s{seed}';path.mkdir(parents=True,exist_ok=True)
    history=[]
    for it in range(iters):
        bank=make_bank(n,seed*100000+it,'test')
        e0=JunctionV2(n,DEFAULT_LAYOUT,dev,0,bank)
        e1=JunctionV2(n,DEFAULT_LAYOUT,dev,0,bank)
        x=features(e0).detach()
        with torch.no_grad():
            no=rollout(e0,torch.zeros(n,device=dev))
            yes=rollout(e1,torch.ones(n,device=dev))
            delta=yes['returns']-no['returns']
        logits,_=net(x);prob=torch.sigmoid(logits)
        # Expected task return under a Bernoulli gate, centered by the paired
        # no-scan rollout. There is no ground truth in the actor observation.
        loss=-(prob*delta).mean()-.001*torch.distributions.Bernoulli(probs=prob).entropy().mean()
        opt.zero_grad();loss.backward();opt.step()
        h=e0.prior>.5
        row=dict(iteration=it+1,paired_scenarios=(it+1)*n,
                 high_scan_probability=float(prob[h].mean().detach()),
                 low_scan_probability=float(prob[~h].mean().detach()),
                 high_return_delta=float(delta[h].mean()),low_return_delta=float(delta[~h].mean()),
                 high_success_gain=float((yes['success'][h].float()-no['success'][h].float()).mean()),
                 low_success_gain=float((yes['success'][~h].float()-no['success'][~h].float()).mean()))
        history.append(row)
        if it%20==0 or it==iters-1:print('PAIRED_GATE',seed,row,flush=True)
    with (path/'train.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    torch.save(dict(net=net.state_dict(),seed=seed,iters=iters,method='paired_task_return',
                    layout_sha256=hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()),path/'policy.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','eval'))
    p.add_argument('--seed',type=int,default=0);p.add_argument('--iters',type=int,default=120)
    p.add_argument('--envs',type=int,default=512);p.add_argument('--episodes',type=int,default=1024)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    train(a.seed,a.iters,a.envs,a.device) if a.mode=='train' else evaluate(a.seed,a.episodes,a.device,'gate_paired')
