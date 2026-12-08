"""Decentralized goal selection: actors never receive peer targets/actions/status.
Task completion LEDs are sensed, not broadcast. Shared static map/task list only.
"""
import math,collections
import numpy as np
from explore import cell,xy,bfs,path_to,layout,inflate,W,H,X0,Y0,CELL
METHODS=['nearest','position','velocity','trajectory','position_commit','trajectory_commit']

def scene(kind,n,seed,dynamic=False):
 rng=np.random.default_rng(seed)
 if kind=='warehouse':
  _,_,free,rects=layout('warehouse',seed)
  points=np.array([[x,y] for y in (-2.625,.125,2.625) for x in (-6.,-2.,2.,6.)])
  bases=np.array([[-7.,-4.875],[-7.,4.875],[7.,-4.875],[7.,4.875]])[:n]
 else:
  occ=np.zeros((W,H),bool);occ[[0,-1]]=True;occ[:,[0,-1]]=True;free=~inflate(occ);rects=[]
  points=np.array([[x,y] for y in (-3.,0.,3.) for x in (-3.,-.5,2.,4.5)])
  points+=rng.uniform(-.35,.35,points.shape)
  bases=np.array([[-6.,-2.25],[-6.,2.25],[-6.,-.75],[-6.,.75]])[:n]
 points=np.array([xy(cell(p)) for p in points]);bases=np.array([xy(cell(p)) for p in bases])
 count=6 if n==2 else 12
 # Known initial task list. Jobs beyond available stations are released later.
 indices=rng.choice(len(points),count,replace=False)
 durations=rng.choice([3.,5.,7.],count);releases=rng.uniform(35,45,count)
 jobs=[dict(position=points[k].tolist(),duration=float(durations[j]),release=(float(releases[j]) if dynamic and j>=count//2 else 0.)) for j,k in enumerate(indices)]
 for j in range(len(jobs)):
  for k in range(j):
   if jobs[k]['position']==jobs[j]['position']:jobs[j]['release']=max(jobs[j]['release'],60.)
 for b in bases:assert free[cell(b)]
 d,_=bfs(free,cell(bases[0]));assert all(d[cell(j['position'])]>=0 for j in jobs)
 return free,rects,bases,jobs

class Allocator:
 def __init__(self,identity,free,jobs,base,method,seed):
  parts=method.split('@');method=parts[0]
  self.hold=float(parts[1]) if len(parts)>1 else 4.
  self.margin=float(parts[2]) if len(parts)>2 else 3.
  self.identity=identity;self.free=free;self.jobs=jobs;self.base=base;self.method=method
  self.known_done=np.zeros(len(jobs),bool);self.target=None;self.last_select=-100.;self.selected_at=0.;self.switches=0;self.selections=[]
  self.history={};self.lastprob={};self.path=[];self.dest=None;self.path_at=-100.;self.returning=False;self.done=False
  self.bias=np.random.default_rng(seed+identity*100003).uniform(0,.015,len(jobs))
  self.home_field=bfs(free,cell(base))[0]
  self.fields=[bfs(free,cell(j['position']))[0] for j in jobs]
 def distance(self,k,p):
  v=int(self.fields[k][cell(p[:2])]);return v*.25 if v>=0 else 1e4
 def choose(self,t,position,peers,task_observations,deadline):
  # Packet contains only optically observed completion LEDs, never ownership.
  for k,value in task_observations.items():self.known_done[int(k)]=bool(value)
  for peer in peers:
   label=peer['track'];q=np.asarray(peer['position'])[:2]
   history=self.history.setdefault(label,collections.deque(maxlen=12));history.append((t,q.copy()))
  self.history={k:v for k,v in self.history.items() if t-v[-1][0]<=3.}
  available=[k for k,j in enumerate(self.jobs) if t>=j['release'] and not self.known_done[k]]
  # Return uses only own clock/known tasks; no global completion termination signal.
  home_path=self.home_field[cell(position[:2])]*.25
  if t+home_path/.45+10>=deadline or (self.known_done.all()):self.returning=True
  if self.returning:return None
  if self.method=='central':return self.target
  if self.target is not None and self.known_done[self.target]:self.target=None
  if not available:return self.target
  if self.target is not None and self.method=='nearest':return self.target
  if self.method.endswith('_service') and self.target in available and self.distance(self.target,position)<.3:return self.target
  if t-self.last_select<1:return self.target
  self.last_select=t
  own=np.array([self.distance(k,position) for k in range(len(self.jobs))]);cost=own/.8+np.array([j['duration'] for j in self.jobs])+self.bias
  probs={}
  mode=self.method.replace('_commit','').replace('_service','')
  for label,hist in self.history.items():
   latest=hist[-1][1];pd=np.array([self.distance(k,latest) for k in range(len(self.jobs))])
   logits=-.08*pd
   if mode in ('velocity','trajectory') and len(hist)>=2:
    old=hist[-2] if mode=='velocity' else hist[0];elapsed=max(.25,t-old[0])
    progress=np.array([self.distance(k,old[1])-pd[k] for k in range(len(self.jobs))])/elapsed
    logits=5*progress-.08*pd
   logits[[k for k in range(len(self.jobs)) if k not in available]]=-1e6
   if mode=='position':
    # Position-only soft reservation, rather than using any peer goal.
    reserve=(pd<own-.25).astype(float)
    cost+=8*reserve
   elif mode in ('velocity','trajectory','position_prob','shared_targets'):
    if mode=='shared_targets':
     announced=next((p.get('announced_target') for p in peers if p['track']==label),None)
     if announced not in available:continue
     logits=np.full(len(self.jobs),-1e6);logits[announced]=0.
    weights=np.exp(logits-np.max(logits));weights/=max(1e-9,weights.sum());probs[label]=weights.tolist()
    priority=np.where(pd<own-.25,1.,.25);cost+=12*weights*priority
  self.lastprob=probs
  best=min(available,key=lambda k:cost[k])
  if self.target in available and self.method.endswith('_commit'):
   if t-self.selected_at<self.hold or cost[best]+self.margin>=cost[self.target]:best=self.target
  if best!=self.target:
   if self.target is not None:self.switches+=1
   self.target=best;self.selected_at=t;self.selections.append((t,best));self.path=[]
  return self.target
 def navigate(self,t,position,peers):
  target=self.base if self.returning else (np.asarray(self.jobs[self.target]['position']) if self.target is not None else np.asarray(position)[:2])
  here=cell(position[:2]);dest=cell(target)
  if np.linalg.norm(np.asarray(position)[:2]-target)<.15:
   if self.returning:self.done=True
   return target,math.pi/2
  nav=self.free.copy()
  for p in peers:
   q=np.asarray(p['position'])[:2];c=cell(q)
   for dx in range(-3,4):
    for dy in range(-3,4):
     z=(c[0]+dx,c[1]+dy)
     if 0<=z[0]<W and 0<=z[1]<H and np.linalg.norm(xy(z)-q)<.65:nav[z]=False
  nav[here]=True
  if self.dest!=dest or not self.path or t-self.path_at>=1. or any(not nav[q] for q in self.path):
   _,parent=bfs(nav,here);self.path=path_to(parent,here,dest);self.dest=dest;self.path_at=t
  if not self.path:return np.asarray(position)[:2],math.pi/2
  dd=[np.linalg.norm(np.asarray(position)[:2]-xy(q)) for q in self.path];nearest=int(np.argmin(dd))
  if dd[nearest]<.18:self.path=self.path[nearest+1:]
  if not self.path:return target,math.pi/2
  wp=xy(self.path[0]);delta=wp-np.asarray(position)[:2]
  return wp,(math.pi/2 if np.linalg.norm(np.asarray(position)[:2]-target)<.8 else math.atan2(delta[1],delta[0]))

def validate():
 for kind in ['open','warehouse']:
  for n in [2,4]:
   for s in [8200,8201,9200]:scene(kind,n,s)
 f,_,b,j=scene('open',2,8200)
 a=Allocator(0,f,j,b[0],'trajectory',1)
 # Legal packet has no peer plan, teammate records or allocator ID as task cue.
 peer=dict(track=0,position=[-4,0,1.2]);q=a.choose(0,[*b[0],1.2],[peer],{},180)
 assert q is not None and all(not x for x in a.known_done)
 a.choose(1,[*b[0],1.2],[dict(track=0,position=[-3.5,0,1.2])],{},180)
 assert all(np.isfinite(v).all() and abs(sum(v)-1)<1e-6 for v in a.lastprob.values())
 print('VALIDATED layouts, reachable jobs, normalized intent, no hidden-plan packet')
if __name__=='__main__':validate()
