"""Paired seeds across controllers and sensing-only counterfactuals."""
import argparse
import csv
import json
from pathlib import Path
import torch
from env import ProbeEnv, MAX_STEPS
from ppo import Policy


def heuristic(env, name, state):
    target = env.goal.expand_as(env.pos).clone()
    if name in ['fixed_peek','blind_waypoint']:
        # Visit a viewing waypoint; this baseline receives ego pose only.
        waypoint = torch.tensor([-.7, -1.8], device=env.device)
        state |= (env.pos-waypoint).norm(dim=-1) < .2
        target = torch.where(state[:,None], target, waypoint)
    if name == 'blind_detour':
        # Same geometry, no sensing: tests whether avoiding the entire crossing
        # is sufficient, which would weaken the need for active perception.
        state |= env.pos[:,0] > 1.65
        target = torch.where(state[:,None], target,
                             torch.tensor([1.9,-2.2],device=env.device))
    delta = target-env.pos
    action = delta/delta.norm(dim=-1,keepdim=True).clamp_min(.01)
    if name in ['fixed_peek','sensor_reactive']:
        # All obstacle quantities come from actor-visible measurements.
        obs=env.observe()
        visible=obs[:,19]>.5
        relative,velocity=obs[:,20:22]*5,obs[:,22:24]*3
        times=torch.linspace(0,2,21,device=env.device)
        prediction=relative[:,None]+(velocity-action*1.2)[:,None]*times[None,:,None]
        danger=prediction.norm(dim=-1).amin(-1)<.65
        can_wait=state if name=='fixed_peek' else torch.ones_like(state)
        action=torch.where((visible & danger & can_wait)[:,None],0.,action)
    return action.clamp(-1,1), state


@torch.no_grad()
def evaluate(name, checkpoint=None, n=128, seed=10000, sensing='opaque', device='cpu'):
    env=ProbeEnv(n, device, seed, sensing=sensing)
    net=None
    if checkpoint:
        ck=torch.load(checkpoint, map_location=device, weights_only=False)
        net=Policy(ck['recurrent']).to(device)
        net.load_state_dict(ck['model']); net.eval()
    h=torch.zeros(n,64,device=device)
    reset=torch.ones(n,dtype=torch.bool,device=device)
    done_all=torch.zeros_like(reset)
    heuristic_state=torch.zeros_like(reset)
    rows=[]
    # Save all paired episode traces so any selection can be audited.
    traces=[dict(pos=[], obstacle=[], visible=[], action=[]) for _ in range(n)]
    for t in range(MAX_STEPS):
        if net:
            mu, _, h=net(env.observe(), h, reset)
            action=mu.tanh()
        else:
            action, heuristic_state=heuristic(env,name,heuristic_state)
        reset.zero_()
        positions=env.pos.cpu().tolist(); obstacles=env.obstacle.cpu().tolist()
        visible=env.visibility().cpu().tolist(); actions=action.cpu().tolist()
        active=(~done_all).cpu().tolist()
        for i in range(n):
            if active[i]:
                for key,value in [('pos',positions),('obstacle',obstacles),('visible',visible),('action',actions)]:
                    traces[i][key].append(value[i])
        _,_,done,info=env.step(action)
        newly_done=done & ~done_all
        for i in newly_done.nonzero().flatten().tolist():
            row=dict(controller=name,sensing=sensing,eval_seed=seed,episode=i)
            for key in ['success','collision','timeout','moving_collision','static_collision',
                        'first_sight_s','reacquisitions','path_length','lateral_travel',
                        'peek_steps','episode_return','duration_s']:
                row[key]=float(info[key][i])
            rows.append(row)
            traces[i]['pos'].append(env.pos[i].cpu().tolist())
            traces[i]['obstacle'].append(env.obstacle[i].cpu().tolist())
            traces[i]['outcome']='success' if row['success'] else ('collision' if row['collision'] else 'timeout')
        done_all |= done
        if done_all.all(): break
    assert len(rows)==n
    return rows,traces


def main(args):
    torch.set_num_threads(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    controllers=[('direct',None),('sensor_reactive',None),('fixed_peek',None),
                 ('blind_waypoint',None),('blind_detour',None)]
    for path in args.checkpoint:
        p=Path(path)
        controllers.append((p.parent.name,str(p)))
    all_rows=[]
    for name,ck in controllers:
        for sensing in ['opaque','transparent','unhelpful']:
            rows,traces=evaluate(name,ck,args.episodes,args.seed,sensing,args.device)
            all_rows+=rows
            (out/f'{name}_{sensing}_traces.json').write_text(json.dumps(traces))
            print(name,sensing,'success',sum(x['success'] for x in rows)/len(rows),flush=True)
    with (out/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
    summary=[]
    for name,_ in controllers:
        for sensing in ['opaque','transparent','unhelpful']:
            rows=[r for r in all_rows if r['controller']==name and r['sensing']==sensing]
            row=dict(controller=name,sensing=sensing,episodes=len(rows))
            for key in ['success','collision','timeout','first_sight_s','reacquisitions','path_length','lateral_travel','peek_steps']:
                row[key]=sum(r[key] for r in rows)/len(rows)
            successes=[r['duration_s'] for r in rows if r['success']]
            row['success_duration_s']=sum(successes)/len(successes) if successes else None
            summary.append(row)
    with (out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',nargs='*',default=[])
    p.add_argument('--episodes',type=int,default=128)
    p.add_argument('--seed',type=int,default=10000)
    p.add_argument('--device',default='cpu')
    p.add_argument('--out',required=True)
    main(p.parse_args())
