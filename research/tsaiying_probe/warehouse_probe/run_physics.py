"""Train and compare actual NavRL PPO/heuristics in one warehouse physics task."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('mode',choices=['smoke','train','eval'])
p.add_argument('--seed',type=int,default=0)
p.add_argument('--frames',type=int,default=65536)
p.add_argument('--envs',type=int,default=8)
p.add_argument('--episodes',type=int,default=12)
p.add_argument('--controllers',nargs='*',default=['direct','reactive_dwa','slow_dwa','peek_dwa','ppo_pretrained','ppo_finetuned'])
p.add_argument('--sensing',choices=['opaque','transparent'],default='opaque')
p.add_argument('--checkpoint',default='results/finetuned/policy.pt')
args=p.parse_args()
sys.path.insert(0,str(ROOT/'snapshot/scripts'))
sys.path.insert(0,str(ROOT/'snapshot/third_party/OmniDrones'))
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'anti_aliasing':1,'width':960,'height':720})


def main():
    import torch
    import importlib.util
    # Kit/OpenCV loads another top-level "utils" during startup. Bind the
    # frozen NavRL helper explicitly, as NavRL's original entry point does.
    sys.path.insert(0,str(ROOT/'snapshot/scripts'))
    spec=importlib.util.spec_from_file_location('utils',ROOT/'snapshot/scripts/utils.py')
    module=importlib.util.module_from_spec(spec);sys.modules['utils']=module;spec.loader.exec_module(module)
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from torchrl.envs.transforms import TransformedEnv,Compose
    from omni_drones.controllers import LeePositionController
    from omni_drones.utils.torchrl.transforms import VelController
    from torchrl.envs.utils import set_exploration_type,ExplorationType
    from ppo import PPO
    from warehouse_env import WarehouseEnv
    from controllers import RuleController
    from layout import DT,MAX_STEPS,SHELVES,START,GOAL
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with initialize_config_dir(config_dir=str(ROOT/'snapshot/cfg'),version_base=None):
        cfg=compose(config_name='train')
    OmegaConf.set_struct(cfg,False)
    cfg.headless=True;cfg.env.scene='shelves';cfg.env.num_obstacles=0
    cfg.warehouse_training=args.mode=='train'
    cfg.env.num_envs=args.envs if args.mode=='train' else 1
    cfg.env.max_episode_length=MAX_STEPS;cfg.env_dyn.num_obstacles=5
    cfg.algo.feature_extractor.dyn_obs_num=5
    cfg.algo.actor.action_limit=1.2
    cfg.algo.training_frame_num=64;cfg.algo.training_epoch_num=4;cfg.algo.num_minibatches=4
    # A conservative fine-tuning LR for pretrained features and Beta actor.
    cfg.algo.feature_extractor.learning_rate=1e-4
    cfg.algo.actor.learning_rate=1e-4;cfg.algo.critic.learning_rate=1e-4
    cfg.viewer.eye=[-11.,-12.,12.];cfg.viewer.lookat=[0.,0.,0.]
    cfg.viewer.resolution=[960,720]
    env=WarehouseEnv(cfg)
    env.sensing=args.sensing
    controller=LeePositionController(9.81,env.drone.params).to(cfg.device)
    wrapped=TransformedEnv(env,Compose(VelController(controller,yaw_control=False)))
    wrapped.set_seed(args.seed)
    env.set_scenario(args.seed)
    policy=PPO(cfg.algo,wrapped.observation_spec,wrapped.action_spec,cfg.device)
    pretrained=torch.load(ROOT/'pretrained.pt',map_location=cfg.device,weights_only=False)
    policy.load_state_dict(pretrained,strict=True)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'task_config.yaml').write_text(OmegaConf.to_yaml(cfg))
    if args.mode=='train':
        from omni_drones.utils.torchrl import SyncDataCollector
        wrapped.train()
        collector=SyncDataCollector(wrapped,policy=policy,
            frames_per_batch=cfg.env.num_envs*cfg.algo.training_frame_num,total_frames=args.frames,
            device=cfg.device,return_same_td=True,exploration_type=ExplorationType.RANDOM)
        folder=out/f'finetuned_s{args.seed}';folder.mkdir(exist_ok=True)
        logs=[];start=time.time()
        for i,data in enumerate(collector):
            losses=policy.train(data)
            assert all(torch.isfinite(torch.tensor(v)) for v in losses.values()),losses
            row=dict(update=i,frames=int(collector._frames),seconds=time.time()-start,**losses)
            if i%8==0 or collector._frames>=args.frames:
                print('TRAIN '+json.dumps(row),flush=True)
                logs.append(row)
                with (folder/'train.csv').open('w') as f:
                    w=csv.DictWriter(f,fieldnames=logs[0]);w.writeheader();w.writerows(logs)
                torch.save(policy.state_dict(),folder/'policy.pt')
        summary=dict(seed=args.seed,frames=int(collector._frames),updates=i+1,
            pretrained_initialization=True,seconds=time.time()-start,
            note='Eight independent drone collision groups share one exogenous obstacle process; fixed shelf map.')
        (folder/'training.json').write_text(json.dumps(summary,indent=2))
        print('TRAIN_COMPLETE '+json.dumps(summary),flush=True)
        return
    wrapped.eval()
    env.eval()
    if args.mode=='smoke':
        env.set_scenario(10000);td=wrapped.reset()
        rule=RuleController('direct',cfg.device)
        for _ in range(64):
            a=rule(td,env.lidar._ray_directions_w)
            td['agents','action']=a
            td=wrapped.step(td)['next']
        audit=dict(position=env.root_state[0,0,:3].cpu().tolist(),
                   visible=env.active_probe_visibility['visible'].cpu().tolist(),
                   shelves=len(SHELVES),dynamic_count=5,physics_dt=env.dt,
                   actor_dynamic=td['agents','observation','dynamic_obstacle'].cpu().tolist())
        (out/'smoke.json').write_text(json.dumps(audit,indent=2));print('SMOKE '+json.dumps(audit),flush=True)
        capture_scene(env,out)
        return
    rows=[]
    for name in args.controllers:
        if name=='ppo_finetuned':
            policy.load_state_dict(torch.load(ROOT/args.checkpoint,map_location=cfg.device,weights_only=False))
        elif name=='ppo_pretrained':policy.load_state_dict(pretrained)
        for episode in range(args.episodes):
            seed=10000+episode
            env.set_scenario(seed)
            td=wrapped.reset()
            expected=torch.tensor(START,device=cfg.device)
            assert not env.training_task
            assert torch.allclose(env.root_state[0,0,:3],expected,atol=2e-4),env.root_state[0,0,:3]
            rule=RuleController(name,cfg.device)
            trace=dict(controller=name,seed=seed,dt=env.dt,sensing=args.sensing,
                       position=[],obstacles=[],visible=[],command=[])
            total_reward=0.;start=time.time()
            with torch.no_grad(),set_exploration_type(ExplorationType.MEAN):
                for step in range(MAX_STEPS):
                    if name.startswith('ppo_'):
                        td=policy(td)
                        a=td['agents','action'].clone()
                    else:
                        a=rule(td,env.lidar._ray_directions_w)
                        td['agents','action']=a
                    if step%4==0:
                        trace['position'].append(env.root_state[0,0,:3].cpu().tolist())
                        trace['obstacles'].append(env.dyn_obs_state[:,:3].cpu().tolist())
                        trace['visible'].append(env.active_probe_visibility['visible'][0].cpu().tolist())
                        trace['command'].append(a[0].cpu().tolist())
                    td=wrapped.step(td)['next']
                    total_reward+=td['agents','reward'].item()
                    if td['done'].any():break
            m=env.warehouse_metrics
            row=dict(controller=name,sensing=args.sensing,episode=episode,scenario_seed=seed,
                success=int(m['success'].item()),collision=int(m['collision'].item()),timeout=int(m['timeout'].item()),
                shelf_collision=int(m['shelf_collision'].item()),moving_collision=int(m['moving_collision'].item()),
                boundary_failure=int(m['boundary_failure'].item()),duration_s=(step+1)*env.dt,
                path_length=m['path_length'].item(),reveals=m['reveals'].item(),
                final_goal_distance=m['goal_distance'].item(),task_return=total_reward,
                wall_seconds=time.time()-start)
            assert row['success']+row['collision']+row['timeout']==1,row
            rows.append(row);trace['result']=row
            trace['final_position']=env.root_state[0,0,:3].cpu().tolist()
            folder=out/f'eval_{args.sensing}';folder.mkdir(exist_ok=True)
            (folder/f'{name}_{episode:03d}.json').write_text(json.dumps(trace))
            with (folder/'episodes.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            print('EVAL '+json.dumps(row),flush=True)
    print('EVAL_COMPLETE',len(rows),flush=True)


def capture_scene(env,out):
    import omni.usd
    import imageio.v2 as imageio
    from omni.isaac.core.utils.viewports import set_camera_view
    set_camera_view(eye=(-11.,-12.,12.),target=(0.,0.,0.))
    for _ in range(12):env.sim.render()
    rgb=env.render('rgb_array')
    if rgb is not None:imageio.imwrite(out/'isaac_warehouse.png',rgb)
    omni.usd.get_context().save_as_stage(str(out/'warehouse.usda'))


try:
    main()
except Exception:
    import os,traceback
    message=traceback.format_exc()
    (ROOT/'last_error.txt').write_text(message)
    print(message,file=sys.stderr,flush=True)
    # SimulationApp.close may terminate with code 0 and mask an exception.
    # Preserve a failing process status; the OS reclaims this process's GPU state.
    sys.stdout.flush();sys.stderr.flush();os._exit(1)
else:
    app.close()
