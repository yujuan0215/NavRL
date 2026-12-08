"""Actual Isaac/PhysX mission calibration. No learned controller in P0.
One world at a time: failed episode stops immediately before reset, no runaway
terminated bodies remain active next to other evaluation worlds.
"""
import argparse,json,math,os,sys,time,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PKG=ROOT.parent
REPO=PKG.parents[1]  # NavRL root when living under research/commfree_multiuav
_omni_candidates=[
  Path(os.environ['NAVRL_OMNIDRONE']) if os.environ.get('NAVRL_OMNIDRONE') else None,
  REPO/'isaac-training'/'third_party'/'OmniDrones',
  Path('/workspace/warehouse-probe-20261129/snapshot/third_party/OmniDrones'),
]
for _omni in _omni_candidates:
  if _omni is not None and _omni.exists():
    sys.path.insert(0,str(_omni)); break
_ckpt_default=str(PKG/'checkpoints'/'world_model.pt')
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=8100)
p.add_argument('--methods',nargs='+',default=['nearest','position','trajectory','world_model']);p.add_argument('--conditions',nargs='+',default=['normal','dynamic'])
p.add_argument('--scene',choices=['open','warehouse'],default='open');p.add_argument('--agents',type=int,choices=[2,4],default=4);p.add_argument('--deadline',type=float,default=120);p.add_argument('--checkpoint',default=_ckpt_default);p.add_argument('--render',action='store_true');args=p.parse_args()
out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=960,height=720,anti_aliasing=0))
def main():
 import numpy as np,torch
 import omni.usd,omni.physx
 from pxr import UsdGeom,UsdPhysics,Gf,UsdLux
 from omni.isaac.core.simulation_context import SimulationContext
 from omni_drones.robots.drone import Hummingbird
 from omni_drones.controllers import LeePositionController
 from allocation import Allocator,scene
 from cpu_sim import count_aba
 from wm_policy import WorldModelAllocator
 from world_model import load_checkpoint
 torch.set_num_threads(1);torch.manual_seed(args.seed)
 N=args.agents
 wm_device=torch.device('cuda:0');wm_model=None
 if 'world_model' in args.methods:
  wm_model,_meta=load_checkpoint(Path(args.checkpoint),wm_device)
 free,rects,BASES,jobs=scene(args.scene,N,args.seed,False);stations=np.asarray([j['position'] for j in jobs]);markers=np.c_[stations+[0,.6],np.full(len(jobs),1.2)]
 sim=SimulationContext(stage_units_in_meters=1.,physics_dt=.016,rendering_dt=.016,backend='torch',device='cuda:0',physics_prim_path='/physicsScene',sim_params={'use_gpu_pipeline':True,'use_gpu':True,'enable_scene_query_support':True,'gravity':[0.,0.,-9.81],'enable_stabilization':True})
 stage=omni.usd.get_context().get_stage()
 def box(path,center,size,color,collision=True):
  c=UsdGeom.Cube.Define(stage,path);c.GetSizeAttr().Set(1.);x=UsdGeom.Xformable(c)
  x.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));x.AddScaleOp().Set(Gf.Vec3d(*map(float,size)))
  c.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
  if collision:UsdPhysics.CollisionAPI.Apply(c.GetPrim())
 box('/World/Floor',[0,0,-.1],[17,12,.2],[.5,.53,.57])
 for k,(x,y,w,h) in enumerate(rects):box(f'/World/Shelf{k}',[x,y,1.3],[w,h,2.6],[.22,.35,.48])
 for k,(x,y,w,h) in enumerate([(-8,0,.25,12),(8,0,.25,12),(0,-5.75,16,.25),(0,5.75,16,.25)]):box(f'/World/Wall{k}',[x,y,1.5],[w,h,3],[.6,.62,.65])
 for k,m in enumerate(markers):box(f'/World/InspectionMarker{k}',m,[.13,.04,.13],[1.,.65,.05],False)
 for i,b in enumerate(BASES):box(f'/World/Base{i}',[*b,.015],[.5,.5,.03],[.1,.75,.4],False)
 light=UsdLux.DomeLight.Define(stage,'/World/Light');light.GetIntensityAttr().Set(2000.)
 drone=Hummingbird();starts=np.c_[BASES,np.full(N,1.2)];drone.spawn(translations=starts,prim_paths=[f'/World/envs/env_0/Hummingbird_{i}' for i in range(N)])
 sim.reset();drone.initialize(track_contact_forces=True);joint=drone.get_joint_positions(clone=True).clone()
 lee=LeePositionController(9.81,drone.params).to('cuda:0');ids=torch.tensor([0],device='cuda:0');dt=sim.get_physics_dt()
 query=omni.physx.get_physx_scene_query_interface()
 def los(a,b,peer=False):
  rel=b-a;dist=float(np.linalg.norm(rel))
  if dist<.23:return True
  dr=rel/dist;hit=query.raycast_closest(tuple(map(float,a+dr*.22)),tuple(map(float,dr)),dist-.22)
  body=str(hit.get('rigidBody','') or hit.get('collision',''))
  return not hit.get('hit') or float(hit['distance'])>=dist-.24 or (peer and 'Hummingbird' in body and dist-(float(hit['distance'])+.22)<.4)
 rgb=None;video=[]
 if args.render:
  import omni.replicator.core as rep
  camera=rep.create.camera(position=(0,-4,25),look_at=(0,0,0),clipping_range=(.1,1000))
  product=rep.create.render_product(camera,(960,720));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
 manifest=dict(config=vars(args),physics_dt=dt,known_static_map=True,actor_inputs=['own pose/clock','optically visible peer positions with stable track labels','optically visible task completion LEDs','shared initial task locations/service durations/release times'],peer_sensor='ideal associated positions, 360deg,20m,PhysX LOS; open field near-complete visibility; no peer goals/actions/records',source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob('*.py')},learned=False)
 (out/'run_config.json').write_text(json.dumps(manifest,indent=2))
 rows=[]
 for method in args.methods:
  for condition in args.conditions:
   _,_,_,jobs=scene(args.scene,N,args.seed,condition=='dynamic');K=len(jobs)
   for k in range(K):stage.GetPrimAtPath(f'/World/InspectionMarker{k}').GetAttribute('primvars:displayColor').Set([Gf.Vec3f(1.,.65,.05)])
   drone._reset_idx(ids,train=False);drone.set_joint_positions(joint);drone.set_joint_velocities(torch.zeros_like(joint))
   pos=torch.tensor(starts[None],device='cuda:0',dtype=torch.float32);quat=torch.zeros(1,N,4,device='cuda:0');quat[...,0]=1
   drone.set_world_poses(pos,quat);drone.set_velocities(torch.zeros(1,N,6,device='cuda:0'))
   yawtarget=torch.zeros((1,N,1),device='cuda:0');goals=pos.clone()
   for _ in range(100):
    state=drone.get_state(env_frame=False);drone.apply_action(lee(state[...,:13],target_pos=pos,target_yaw=yawtarget));sim.step(render=False)
   if method=='world_model':
    assert wm_model is not None
    actors=[WorldModelAllocator(i,free,jobs,BASES[i],args.seed,model=wm_model,device=wm_device,mode='gru') for i in range(N)]
   else:
    actors=[Allocator(i,free,jobs,BASES[i],method,args.seed) for i in range(N)]
   dwell=np.zeros((N,K));done=np.zeros(K,bool);owners=np.full(K,-1);finished=np.full(K,np.nan)
   trace=[];safety=None;frames=0;decision_dt=.25;episode_video=[];min_gap=100.;duplicate_seconds=0.;distance=np.zeros(N);prev=starts.copy();prediction=[]
   for tick in range(int(args.deadline/decision_dt)):
    t=tick*decision_dt;state=drone.get_state(env_frame=False);ss=state[0,:,:13].cpu().numpy();positions=ss[:,:3]
    rot=ss[:,3:7];yaws=np.arctan2(2*(rot[:,0]*rot[:,3]+rot[:,1]*rot[:,2]),1-2*(rot[:,2]**2+rot[:,3]**2))
    packets=[];observations=[]
    for i in range(N):
     # Sensor alone reads global simulator positions. Actor receives filtered packets.
     peers=[dict(track=j,position=positions[j].tolist()) for j in range(N) if j!=i and np.linalg.norm(positions[j]-positions[i])<=20 and los(positions[i],positions[j],True)]
     taskobs={k:bool(done[k]) for k in range(K) if t>=jobs[k]['release'] and np.linalg.norm(markers[k]-positions[i])<=20 and los(positions[i],markers[k])}
     packets.append(peers);observations.append(taskobs)
    for i,a in enumerate(actors):
     a.choose(t,positions[i],packets[i],observations[i],args.deadline)
     goal,heading=a.navigate(t,positions[i],packets[i]);goals[0,i,:2]=torch.tensor(goal,device='cuda:0')
     old=float(yawtarget[0,i,0]);err=(heading-old+math.pi)%(2*math.pi)-math.pi
     yawtarget[0,i,0]=old+np.clip(err,-math.pi/2*decision_dt,math.pi/2*decision_dt)
    # Global ownership and true targets below are scoring only, never actor inputs.
    targets=[a.target if not a.returning else None for a in actors]
    counts={k:targets.count(k) for k in set(targets) if k is not None and not done[k]}
    duplicate_seconds+=decision_dt*sum(max(0,v-1) for v in counts.values())
    for i,a in enumerate(actors):
     for label,probs in a.lastprob.items():
      actual=targets[label]
      if actual is not None and not done[actual]:prediction.append((int(np.argmax(probs)==actual),float(probs[actual])))
     for k,j in enumerate(jobs):
      facing=abs((float(yaws[i])-math.pi/2+math.pi)%(2*math.pi)-math.pi)<math.pi/6
      good=targets[i]==k and t>=j['release'] and not done[k] and np.linalg.norm(positions[i,:2]-j['position'])<.3 and facing and los(positions[i],markers[k])
      dwell[i,k]=dwell[i,k]+decision_dt if good else 0.
      if dwell[i,k]>=j['duration']:
       done[k]=True;owners[k]=i;finished[k]=t
       # LED changes are environment progress feedback, explicitly part of task.
       stage.GetPrimAtPath(f'/World/InspectionMarker{k}').GetAttribute('primvars:displayColor').Set([Gf.Vec3f(.1,.8,.2)])
    trace.append(dict(t=t,positions=positions.tolist(),yaw=yaws.tolist(),targets=targets,visible=[[p['track'] for p in q] for q in packets],observed_done=[dict(o) for o in observations],done=done.tolist(),returning=[a.returning for a in actors],switches=[a.switches for a in actors]))
    if all(a.done for a in actors):break
    for _ in range(round((tick+1)*decision_dt/dt)-frames):
     state=drone.get_state(env_frame=False);hold=state[...,:3].clone();hold[...,2]=1.2
     vel=torch.zeros(1,N,3,device='cuda:0');current=state[0,:,:3].cpu().numpy()
     for i in range(N):
      v=2*(goals[0,i,:2].cpu().numpy()-current[i,:2]);speed=np.linalg.norm(v)
      if speed>.8:v*=.8/speed
      # Same local-sensor collision controller for every allocator. No plan reads.
      for peer in packets[i]:
       delta=np.asarray(peer['position'])[:2]-current[i,:2];gap=np.linalg.norm(delta)
       if gap<1.3 and gap>1e-5:
        unit=delta/gap;closing=float(np.dot(v,unit));allowed=max(0.,(gap-.75)*.65)
        if closing>allowed:v-=(closing-allowed)*unit
        if gap<.85:v-=(.85-gap)*1.5*unit
      norm=np.linalg.norm(v)
      if norm>.8:v*=.8/norm
      vel[0,i,:2]=torch.tensor(v,device='cuda:0')
     drone.apply_action(lee(state[...,:13],target_pos=hold,target_vel=vel,target_yaw=yawtarget));sim.step(render=False);frames+=1
     actual=drone.get_state(env_frame=False)[0,:,:3].cpu().numpy();distance+=np.linalg.norm(actual-prev,axis=-1);prev=actual.copy()
     gaps=[float(np.linalg.norm(actual[i]-actual[j])) for i in range(N) for j in range(i)];gap=min(gaps);min_gap=min(min_gap,gap)
     if not np.isfinite(actual).all():safety='nonfinite'
     elif gap<.4:safety='peer_distance'
     elif (np.abs(actual[:,0])>7.8).any() or (np.abs(actual[:,1])>5.5).any() or (actual[:,2]<.35).any() or (actual[:,2]>2.2).any():safety='bounds'
     for x,y,w,h in rects:
      if ((np.abs(actual[:,:2]-[x,y])<[w/2+.2,h/2+.2]).all(-1)&(actual[:,2]<2.8)).any():safety='shelf_clearance'
     if safety:break
    if rgb is not None and tick%8==0:
     for _ in range(2):sim.render()
     im=np.asarray(rgb.get_data())
     if im.size and im.ndim==3:episode_video.append(im[:,:,:3].copy())
    if safety:break
   returned=[a.done for a in actors]
   aba=int(sum(count_aba(getattr(a,'selections',[])) for a in actors))
   result=dict(seed=args.seed,scene=args.scene,agents=N,method=method,condition=condition,jobs=K,completed=int(done.sum()),completion_fraction=float(done.mean()),returned=returned,safety_failure=safety,success=bool(done.all() and all(returned) and safety is None),seconds=t,makespan=float(np.max(finished)) if done.all() else None,duplicate_assignment_seconds=duplicate_seconds,switches=int(sum(a.switches for a in actors)),aba_cycles_6s=aba,travel_distance=float(distance.sum()),min_center_distance=min_gap,intent_top1=float(np.mean([v[0] for v in prediction])) if prediction else None,intent_true_goal_probability=float(np.mean([v[1] for v in prediction])) if prediction else None,physics='isaac')
   rows.append(result);(out/f'trace_{method}_{condition}.json').write_text(json.dumps(dict(result=result,trace=trace,jobs=jobs,rects=rects,bases=BASES.tolist())))
   (out/'episodes.json').write_text(json.dumps(rows,indent=2));print('EPISODE '+json.dumps(result),flush=True)
   if episode_video:
    from PIL import Image
    imgs=[Image.fromarray(x) for x in episode_video];imgs[0].save(out/f'isaac_{method}_{condition}.gif',save_all=True,append_images=imgs[1:],duration=150,loop=0)
 (out/'complete.json').write_text(json.dumps(dict(episodes=len(rows),physics=True,learned=False)))
 print('COMPLETE',flush=True)
try:main()
except Exception:
 (out/'error.txt').write_text(traceback.format_exc());raise
finally:app.close()
