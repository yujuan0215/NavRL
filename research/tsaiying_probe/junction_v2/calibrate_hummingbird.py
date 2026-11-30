"""Read Hummingbird USD envelope and measure Lee velocity/yaw step response.

Runs in the existing frozen warehouse physics environment without editing it.
"""
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WAREHOUSE=Path('/workspace/warehouse-probe-20261129')
sys.path.insert(0,str(WAREHOUSE))
sys.path.insert(0,str(WAREHOUSE/'snapshot/scripts'))
sys.path.insert(0,str(WAREHOUSE/'snapshot/third_party/OmniDrones'))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'anti_aliasing':1})


def main():
    import torch
    from pxr import Usd,UsdGeom
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.envs.transforms import TransformedEnv,Compose
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    spec=importlib.util.spec_from_file_location('utils',WAREHOUSE/'snapshot/scripts/utils.py')
    module=importlib.util.module_from_spec(spec);sys.modules['utils']=module;spec.loader.exec_module(module)
    from warehouse_env import WarehouseEnv
    torch.set_num_threads(1)
    with initialize_config_dir(config_dir=str(WAREHOUSE/'snapshot/cfg'),version_base=None):cfg=compose(config_name='train')
    OmegaConf.set_struct(cfg,False)
    cfg.headless=True;cfg.env.scene='shelves';cfg.env.num_envs=1;cfg.env.num_obstacles=0
    cfg.env_dyn.num_obstacles=5;cfg.algo.feature_extractor.dyn_obs_num=5
    cfg.env.max_episode_length=1600;cfg.warehouse_training=False
    env=WarehouseEnv(cfg)
    controller=LeePositionController(9.81,env.drone.params).to(cfg.device)
    wrapped=TransformedEnv(env,Compose(VelController(controller,yaw_control=True)))
    wrapped.eval();env.eval()
    asset=WAREHOUSE/'snapshot/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.usd'
    stage=Usd.Stage.Open(str(asset))
    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy])
    size=[float(v) for v in box.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedBox().GetSize()]
    mpu=float(UsdGeom.GetStageMetersPerUnit(stage))
    size=[x*mpu for x in size]
    envelope_radius=math.hypot(size[0],size[1])/2
    runs=[]
    for speed in (.4,.8,1.2):
        env.set_scenario(10000);td=wrapped.reset()
        trace=[]
        # Command forward for 2 s then zero for 3 s, relative to same reset.
        with torch.no_grad():
            for step in range(310):
                target=speed if step<124 else 0.
                a=torch.tensor([[target,0.,0.,0.]],device=cfg.device)
                td['agents','action']=a
                state=env.drone.get_state(env_frame=False)[0,0]
                trace.append(dict(t=step*env.dt,x=float(state[0]),vx=float(state[7]),
                                  y=float(state[1]),z=float(state[2])))
                td=wrapped.step(td)['next']
                if td['done'].any():break
        stop_start=trace[min(124,len(trace)-1)]
        after=trace[min(125,len(trace)-1):]
        stopped=next((r for r in after if abs(r['vx'])<.05),None)
        runs.append(dict(command_speed=speed,actual_speed_at_zero_command=stop_start['vx'],
                         stop_time_s=(stopped['t']-stop_start['t']) if stopped else None,
                         stop_distance_m=(stopped['x']-stop_start['x']) if stopped else None,
                         final_x=trace[-1]['x'],ended_early=len(trace)<310,trace=trace))
    # Separate yaw step at hover; target_yaw is an absolute angle in VelController.
    env.set_scenario(10000);td=wrapped.reset()
    yaw_trace=[]
    with torch.no_grad():
        for step in range(186):
            target=65/180 if step>=30 else 0.
            td['agents','action']=torch.tensor([[0.,0.,0.,target]],device=cfg.device)
            q=env.drone.get_state(env_frame=False)[0,0,3:7]
            # Quaternion is wxyz in OmniDrones state.
            yaw=math.atan2(2*(float(q[0])*float(q[3])+float(q[1])*float(q[2])),
                           1-2*(float(q[2])**2+float(q[3])**2))
            yaw_trace.append(dict(t=step*env.dt,yaw_deg=math.degrees(yaw)))
            td=wrapped.step(td)['next']
            if td['done'].any():break
    first=next((r for r in yaw_trace if r['t']>=30*env.dt and r['yaw_deg']>=.9*65),None)
    output=dict(asset=str(asset),usd_size_m=size,stage_meters_per_unit=mpu,
                planar_envelope_radius_m=envelope_radius,physics_dt_s=env.dt,
                measured_runs=runs,yaw_90pct_time_s=(first['t']-30*env.dt) if first else None,
                yaw_trace=yaw_trace,
                note='USD bbox includes default/render/proxy purposes; verify actual propeller sweep before treating this as collision radius.')
    (ROOT/'calibration.json').write_text(json.dumps(output,indent=2))
    print('CALIBRATION',json.dumps({k:v for k,v in output.items() if k not in ('measured_runs','yaw_trace')}),flush=True)
    print('STOPS',json.dumps([{k:v for k,v in r.items() if k!='trace'} for r in runs]),flush=True)


try:main()
except Exception:
    import traceback
    print(traceback.format_exc(),file=sys.stderr,flush=True)
    sys.stdout.flush();sys.stderr.flush();os._exit(1)
else:app.close()
