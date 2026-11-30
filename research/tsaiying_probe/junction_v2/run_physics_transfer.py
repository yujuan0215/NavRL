"""Matched small Isaac Sim transfer with real Hummingbird/Lee dynamics.

The actor controller sees filtered TensorDict dynamic slots, never hidden GT.
This is a short rule-transfer test, not physical PPO training.
"""
import csv
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WAREHOUSE=Path('/workspace/warehouse-probe-20261129')
sys.path.insert(0,str(WAREHOUSE/'snapshot/scripts'))
sys.path.insert(0,str(WAREHOUSE/'snapshot/third_party/OmniDrones'))
sys.path.insert(0,str(WAREHOUSE))
sys.path.insert(0,str(ROOT))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'anti_aliasing':1})


class Rule:
    def __init__(self,kind,side,prior,learned_scan=False):
        self.kind=kind;self.side=side;self.prior=prior;self.learned_scan=learned_scan
        self.known=False;self.last_y=0.;self.last_v=0.;self.last_t=0.;self.yielding=False

    def command(self,td,t,dt):
        import torch
        state=td['info','drone_state'][0,0]
        x=float(state[0]);y=float(state[1]);z=float(state[2]);vx=float(state[7])
        slot=td['agents','observation','dynamic_obstacle'][0,0,0]
        visible=bool(slot.abs().sum()>1e-8)
        scan=self.kind in ('scan','sham','conditional_scan','learned_gate') and (
            self.kind not in ('conditional_scan','learned_gate') or
            (self.prior>.5 if self.kind=='conditional_scan' else self.learned_scan))
        # Yaw step starts before the opening to account for measured 1.66 s
        # time to 90% of a 65-degree Lee yaw target.
        scheduled=scan and x>=-4.15 and x<-2.8
        if self.kind=='sham' and scheduled:visible=False
        if visible:
            distance=float(torch.sqrt(slot[3].square()+slot[4].square()))
            self.last_y=y+float(slot[1])*distance
            self.last_v=float(slot[6])
            self.last_t=t;self.known=True
        current=self.last_y+self.last_v*(t-self.last_t)
        gap=max(-1.3-x,0.)
        # Predict through the entire swept intersection, including the drone tail.
        eta=gap/1.1+max(1.1-vx,0.)/1.35*.5
        predicted=current+self.last_v*eta
        threat=self.known and abs(predicted)<.85 and x<-2.6 and current*self.side>-.7
        self.yielding=(self.yielding or threat) and current*self.side>-.75
        v=0. if self.yielding or (self.kind=='blind_wait' and t<2.) else 1.1
        vz=max(-.45,min(.45,1.2-z))
        yaw=self.side*65/180 if scheduled else 0.
        a=torch.tensor([[v,0.,vz,yaw]],device=state.device)
        return a,dict(visible=visible,scheduled_scan=scheduled,command_v=v,command_yaw_deg=yaw*180,
                      sensed_target_y=self.last_y if self.known else None)


def main():
    args=argparse.ArgumentParser()
    args.add_argument('--only',choices=('learned_gate',))
    args=args.parse_args()
    import torch
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.envs.transforms import TransformedEnv,Compose
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    from geometry import DEFAULT_LAYOUT
    spec=importlib.util.spec_from_file_location('utils',WAREHOUSE/'snapshot/scripts/utils.py')
    module=importlib.util.module_from_spec(spec);sys.modules['utils']=module;spec.loader.exec_module(module)
    spec=importlib.util.spec_from_file_location('env',WAREHOUSE/'snapshot/scripts/env.py')
    module=importlib.util.module_from_spec(spec);sys.modules['env']=module;spec.loader.exec_module(module)
    # Import after utils binding. Local 90-degree navrl_visibility overrides
    # the frozen warehouse adapter only in this isolated process.
    from physics_env import PhysicalJunctionEnv
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(WAREHOUSE/'snapshot/cfg'),version_base=None):cfg=compose(config_name='train')
    OmegaConf.set_struct(cfg,False)
    cfg.headless=True;cfg.env.scene='shelves';cfg.env.num_envs=1;cfg.env.num_obstacles=0
    cfg.env_dyn.num_obstacles=1;cfg.algo.feature_extractor.dyn_obs_num=1
    cfg.env.max_episode_length=620;cfg.warehouse_training=False
    env=PhysicalJunctionEnv(cfg);env.sensing='opaque'
    lee=LeePositionController(9.81,env.drone.params).to(cfg.device)
    wrapped=TransformedEnv(env,Compose(VelController(lee,yaw_control=True)))
    wrapped.eval();env.eval()
    # First physical screen: 12 paired cases. Four directions/timing classes,
    # with no-obstacle low-prior cases. Same cases for every controller.
    cases=[
        dict(prior=.7,direction=1.,present=True,speed=.9,cross_time=3.2),
        dict(prior=.7,direction=-1.,present=True,speed=1.1,cross_time=3.4),
        dict(prior=.7,direction=1.,present=True,speed=1.2,cross_time=3.6),
        dict(prior=.7,direction=-1.,present=True,speed=.8,cross_time=3.8),
        dict(prior=.7,direction=1.,present=True,speed=1.0,cross_time=4.0),
        dict(prior=.7,direction=-1.,present=True,speed=1.3,cross_time=3.5),
        dict(prior=.7,direction=1.,present=False,speed=1.,cross_time=3.4),
        dict(prior=.7,direction=-1.,present=False,speed=1.,cross_time=3.4),
        dict(prior=.02,direction=1.,present=False,speed=1.,cross_time=3.4),
        dict(prior=.02,direction=-1.,present=False,speed=1.,cross_time=3.4),
        dict(prior=.02,direction=1.,present=True,speed=1.,cross_time=3.5),
        dict(prior=.02,direction=-1.,present=False,speed=1.,cross_time=3.4),
    ]
    out=ROOT/'physical_results';out.mkdir(exist_ok=True)
    rows=[]
    gate_ck=torch.load(ROOT/'results/gate_context_s0/policy.pt',map_location='cpu',weights_only=False)
    assert gate_ck['layout_sha256']==__import__('hashlib').sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()
    low_high=torch.sigmoid(gate_ck['net']['logits']).tolist()
    assert low_high[0]<.5<low_high[1],low_high
    if args.only:
        with (out/'episodes.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['kind']!=args.only]
    for kind in ((args.only,) if args.only else ('forward','scan','sham','conditional_scan','learned_gate','blind_wait')):
        for i,case in enumerate(cases):
            env.set_case(case['speed'],case['cross_time'],case['direction'],case['present'])
            td=wrapped.reset()
            start=env.root_state[0,0,:3].detach().cpu().tolist()
            assert abs(start[0]+4.4)<2e-4 and abs(start[1])<2e-4,start
            learned_scan=low_high[int(case['prior']>.5)]>=.5
            rule=Rule(kind,case['direction'],case['prior'],learned_scan)
            trace=[]
            with torch.no_grad():
                for step in range(620):
                    a,meta=rule.command(td,step*env.dt,env.dt)
                    if step%4==0:
                        st=env.drone.get_state(env_frame=False)[0,0]
                        trace.append(dict(step=step,t=step*env.dt,pos=st[:3].cpu().tolist(),
                                          vx=float(st[7]),target=env.dyn_obs_state[0,:3].cpu().tolist(),**meta))
                    td['agents','action']=a
                    td=wrapped.step(td)['next']
                    if td['done'].any():break
            metrics=env.warehouse_metrics
            first_visible=next((r['t'] for r in trace if r['visible']),None)
            first_brake=next((r['t'] for r in trace if r['command_v']<.1),None)
            scan_started=next((r['t'] for r in trace if r['scheduled_scan']),None)
            row=dict(kind=kind,episode=i,**case,
                     success=int(metrics['success'].item()),collision=int(metrics['collision'].item()),
                     timeout=int(metrics['timeout'].item()),
                     moving_collision=int(metrics['moving_collision'].item()),
                     shelf_collision=int(metrics['shelf_collision'].item()),
                     boundary_failure=int(metrics['boundary_failure'].item()),
                     duration_s=(step+1)*env.dt,initial_x=start[0],initial_y=start[1],
                     first_visible_s=first_visible,first_brake_s=first_brake,
                     scan_started_s=scan_started,
                     stop_radius_m=.35,fov_deg=90,physics_dt_s=env.dt)
            assert row['success']+row['collision']+row['timeout']==1,row
            rows.append(row)
            (out/f'{kind}_{i:02d}.json').write_text(json.dumps(dict(result=row,trace=trace)))
            print('PHYSICAL',json.dumps(row),flush=True)
    with (out/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={name:dict(success=sum(int(r['success']) for r in rows if r['kind']==name),
                       collision=sum(int(r['collision']) for r in rows if r['kind']==name),
                       timeout=sum(int(r['timeout']) for r in rows if r['kind']==name))
             for name in ('forward','scan','sham','conditional_scan','learned_gate','blind_wait')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('PHYSICAL_COMPLETE',json.dumps(summary),flush=True)
    # Stage save last; Isaac USD context may invalidate live scene afterward.
    import omni.usd
    omni.usd.get_context().save_as_stage(str(out/'junction.usda'))


try:main()
except Exception:
    import traceback
    print(traceback.format_exc(),file=sys.stderr,flush=True)
    sys.stdout.flush();sys.stderr.flush();os._exit(1)
else:app.close()
