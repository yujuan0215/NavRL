"""Private-map fixed-altitude exploration pilot; no Isaac physics or learned policy.

Only Sensor reads the world. Controller receives its own map, pose, distance
budget and visible teammate detections. Simulator truth is for sensing/scoring.
"""
from __future__ import annotations
import argparse, collections, dataclasses, hashlib, json, math, time
from pathlib import Path
import numpy as np
from shared_layout import SHELVES, DRONE_RADIUS

CELL=.25
X0,Y0=-8.,-5.75
W,H=64,46
DT=.25
RANGE=4.
FOV=160.
RAYS=17
MAX_STEPS=640
BUDGET=100.
EXIT_STEP=160
DIRS=((1,0),(0,1),(-1,0),(0,-1))
METHODS=('nearest','info_cost','teammate_aware')
SCENES=('fork','warehouse','deadends')

def wrap(x): return (x+math.pi)%(2*math.pi)-math.pi
def xy(p): return np.asarray([X0+(p[0]+.5)*CELL,Y0+(p[1]+.5)*CELL])
def cell(p): return tuple(map(int,np.floor((np.asarray(p)-[X0,Y0])/CELL)))
def neighbors(p):
    for dx,dy in DIRS:
        q=(p[0]+dx,p[1]+dy)
        if 0<=q[0]<W and 0<=q[1]<H: yield q

def inflate(occ):
    # Conservatively reserve one whole cell in every direction (.25 m),
    # including diagonals, to bound the .20 m circular footprint.
    out=occ.copy()
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            a=np.roll(occ,(dx,dy),(0,1));out|=a
    out[[0,-1],:]=True;out[:,[0,-1]]=True
    return out

def bfs(free,start):
    dist=np.full((W,H),-1,np.int16);parent={};queue=collections.deque([start]);dist[start]=0
    while queue:
        p=queue.popleft()
        for q in neighbors(p):
            if free[q] and dist[q]<0:
                dist[q]=dist[p]+1;parent[q]=p;queue.append(q)
    return dist,parent

def path_to(parent,start,end):
    if end==start:return []
    if end not in parent:return []
    p=end;path=[]
    while p!=start:path.append(p);p=parent[p]
    return path[::-1]

def layout(scene,seed):
    rng=np.random.default_rng(seed)
    rects=[]
    if scene=='warehouse' or scene=='deadends':
        # Canonical shelf dimensions/count. Per-seed common horizontal jitter
        # preserves aisle widths; the original canonical layout is seed zero.
        jitter=0. if seed==0 else float(rng.uniform(-.15,.15))
        rects=[(x+jitter,y,sx,sy) for _,x,y,sx,sy,h in SHELVES]
        if scene=='deadends':
            # Close selected end passages, leaving the other end connected.
            for y in (-2.6,2.6):rects.append((float(rng.choice([-5.1,5.1])),y,.5,1.6))
    else:
        # Long central barrier and a stem create two visible branch choices.
        rects=[(0.,0.,7.,1.),(3.5,0.,.5,6.)]
        if seed%2:rects.append((-1.,3.1,2.4,1.))
    gx=X0+(np.arange(W)+.5)*CELL;gy=Y0+(np.arange(H)+.5)*CELL
    occ=np.zeros((W,H),bool)
    for x,y,sx,sy in rects:
        occ|=(np.abs(gx[:,None]-x)<=sx/2)&(np.abs(gy[None,:]-y)<=sy/2)
    occ[[0,-1],:]=True;occ[:,[0,-1]]=True
    bases=[cell((-6.5,-.75)),cell((-6.5,.75))]
    free=~inflate(occ);d,_=bfs(free,bases[0]);valid=d>=0
    assert valid[bases[1]],'Disconnected bases'
    assert valid.sum()>.8*free.sum(),'Disconnected navigable region'
    return occ,bases,valid,rects

class Sensor:
    def __init__(self,occ):self.occ=occ
    def scan(self,pos,yaw,others):
        # Dense sample spacing covers crossed cell interiors; duplicated cells
        # removed downstream. Axis-aligned conservative raster geometry.
        ang=yaw+np.deg2rad(np.linspace(-FOV/2,FOV/2,RAYS))
        ds=np.arange(0,RANGE+CELL/8,CELL/8)
        pts=xy(pos)[None,None]+np.stack([np.cos(ang),np.sin(ang)],-1)[:,None,:]*ds[None,:,None]
        ij=np.floor((pts-[X0,Y0])/CELL).astype(int)
        valid=(ij[:,:,0]>=0)&(ij[:,:,0]<W)&(ij[:,:,1]>=0)&(ij[:,:,1]<H)
        ij[:,:,0]=ij[:,:,0].clip(0,W-1);ij[:,:,1]=ij[:,:,1].clip(0,H-1)
        hits=self.occ[ij[:,:,0],ij[:,:,1]]|~valid
        # Drone bodies occlude the map too. They never become static shelves.
        dynamic=np.zeros(hits.shape,bool)
        for p in others:
            dynamic|=np.linalg.norm(pts-xy(p),axis=-1)<=DRONE_RADIUS
        allhit=hits|dynamic
        first=np.where(allhit.any(-1),allhit.argmax(-1),len(ds)-1)
        before=np.arange(len(ds))[None,:]<first[:,None]
        f=ij[before&valid]
        e=ij[np.arange(RAYS),first]
        static=hits[np.arange(RAYS),first]&~dynamic[np.arange(RAYS),first]
        visible=[]
        for p in others:
            v=xy(p)-xy(pos);distance=np.linalg.norm(v)
            if distance>RANGE or abs(wrap(math.atan2(v[1],v[0])-yaw))>math.radians(FOV/2):continue
            line=xy(pos)[None,:]+np.linspace(0,1,max(2,int(distance/(CELL/8))))[:,None]*v
            cells=np.floor((line-[X0,Y0])/CELL).astype(int)
            if not self.occ[cells[:,0],cells[:,1]].any():visible.append(tuple(p))
        return f,e[static],visible

@dataclasses.dataclass
class Controller:
    base:tuple
    method:str
    yaw:float
    pos:tuple=None
    distance:float=0.
    returning:bool=False
    done:bool=False
    deadline:int=MAX_STEPS
    conservative_unknown:bool=True
    return_ticks_per_cell:float=3.
    return_reserve_ticks:int=20
    def __post_init__(self):
        self.pos=self.base;self.map=np.full((W,H),-1,np.int8)
        self.path=[];self.target=None;self.tracks=[];self.last_plan=-999
        self.last_visible=[];self.scans=0;self.replans=0;self.blocked=0
        self.return_reason=None
        self.visits=np.zeros((W,H),np.int16)
    def observe(self,packet,t):
        free,occ,visible=packet
        if len(free):self.map[free[:,0],free[:,1]]=0
        if len(occ):self.map[occ[:,0],occ[:,1]]=1
        self.last_visible=visible
        self.tracks.extend((t,p) for p in visible)
        self.tracks=[(ts,p) for ts,p in self.tracks if (t-ts)*DT<=20.]
    def navigable(self):
        # Unknown is never traversed. The physical footprint needs observed
        # free clearance, not a privileged oracle collision test.
        free=~inflate(self.map!=0) if self.conservative_unknown else (self.map==0)&~inflate(self.map==1)
        # Ephemeral visible-body exclusion used by the common local planner.
        # It is rebuilt every observation and never updates static occupancy.
        for p in self.last_visible:
            for dx in range(-3,4):
                for dy in range(-3,4):
                    q=(p[0]+dx,p[1]+dy)
                    if 0<=q[0]<W and 0<=q[1]<H and math.hypot(dx,dy)*CELL<2*DRONE_RADIUS+.15:
                        free[q]=False
        return free
    def candidates(self,t):
        free=self.navigable();free[self.pos]=True
        d,parent=bfs(free,self.pos);home,_=bfs(free,self.base)
        unknown=self.map==-1
        # A safely reachable viewpoint near unknown space, including cells
        # just beyond the conservative footprint margin.
        near=np.zeros_like(free);gain=np.zeros((W,H),float)
        for dx in range(-4,5):
            for dy in range(-4,5):
                if dx*dx+dy*dy<=16:gain+=np.roll(unknown,(dx,dy),(0,1))
        near=gain>0
        mask=free&(d>=0)&(d>0)&near&(home>=0)
        mask&=(d+home)*CELL+3.<=BUDGET-self.distance
        cells=np.argwhere(mask)
        if len(cells)==0:return [],parent,d,home
        # Thin to spatially distinct viewpoints, ordered deterministically.
        order=np.argsort(d[cells[:,0],cells[:,1]],kind='stable')
        chosen=[]
        for k in order:
            p=tuple(map(int,cells[k]));
            if all(abs(p[0]-q[0])+abs(p[1]-q[1])>=4 for q in chosen):chosen.append(p)
            if len(chosen)>=24:break
        scored=[]
        for p in chosen:
            cost=float(d[p])*CELL
            # Predict observable unknown endpoints from this viewpoint using
            # own map only. Known occupied cells terminate a ray; unknown
            # behind a known wall is not counted as information gain.
            angles=np.linspace(0,2*math.pi,64,endpoint=False)
            ds=np.arange(CELL/2,RANGE,CELL/2)
            pts=xy(p)[None,None]+np.stack([np.cos(angles),np.sin(angles)],-1)[:,None,:]*ds[None,:,None]
            ij=np.floor((pts-[X0,Y0])/CELL).astype(int)
            ij[:,:,0]=ij[:,:,0].clip(0,W-1);ij[:,:,1]=ij[:,:,1].clip(0,H-1)
            values=self.map[ij[:,:,0],ij[:,:,1]];stop=values!=0
            first=np.where(stop.any(-1),stop.argmax(-1),len(ds)-1)
            endpoints=ij[np.arange(64),first]
            unknown_ends=values[np.arange(64),first]==-1
            predicted_gain=len(np.unique(endpoints[unknown_ends],axis=0))
            if not predicted_gain:continue
            penalty_visit=float(self.visits[max(0,p[0]-2):p[0]+3,max(0,p[1]-2):p[1]+3].sum())
            score=(-cost if self.method=='nearest' else predicted_gain/(1.+cost))-2.*penalty_visit
            if self.method=='teammate_aware':
                # Only observed positions, never peer map/goal/status. Decay
                # makes a stale movement trace a reversible soft preference.
                penalty=max((math.exp(-(t-ts)*DT/8.)*math.exp(-np.linalg.norm(xy(p)-xy(q))**2/8.) for ts,q in self.tracks),default=0.)
                score-=12.*penalty
            scored.append((score,p))
        scored.sort(key=lambda x:(-x[0],x[1]))
        return scored,parent,d,home
    def decide(self,t,force_return=False):
        if self.done:return self.pos
        if force_return:self.returning=True;self.return_reason='scheduled_exit'
        if self.returning and self.pos==self.base:self.done=True;return self.pos
        free=self.navigable();free[self.pos]=True
        # Shared observation routine: 360 degree initial survey, then periodic
        # turn-only sweep. This is scripted sensing, not learned active sensing.
        if t<16 or (self.scans>0):
            if t>=16:self.scans-=1
            self.yaw=wrap(self.yaw+math.pi/8);return self.pos
        need=(not self.path or t-self.last_plan>=16 or not free[self.path[0]])
        if need:
            scores,parent,d,home=self.candidates(t);self.last_plan=t;self.replans+=1
            homecells=int(home[self.pos]);homecost=max(0,homecells)*CELL
            if homecells<0:
                self.returning=True;self.return_reason=self.return_reason or 'home_temporarily_blocked'
            if BUDGET-self.distance<=homecost+4.:
                self.returning=True;self.return_reason='budget'
            if self.deadline-t<=max(40,homecost/CELL*self.return_ticks_per_cell+self.return_reserve_ticks):
                self.returning=True;self.return_reason=self.return_reason or 'deadline'
            if self.returning:
                _,par=bfs(free,self.pos);self.target=self.base;self.path=path_to(par,self.pos,self.base)
            elif scores:
                self.target=scores[0][1];self.path=path_to(parent,self.pos,self.target)
            else:
                self.blocked+=1;self.scans=15
                if self.blocked>=3:self.returning=True;self.return_reason='no_frontier'
                self.yaw=wrap(self.yaw+math.pi/8);return self.pos
        if not self.path:
            if self.returning:self.yaw=wrap(self.yaw+math.pi/8)
            return self.pos
        q=self.path[0];direction=math.atan2(q[1]-self.pos[1],q[0]-self.pos[0])
        # Sensor turns at 90 deg/s; controller only moves once it faces its path.
        err=wrap(direction-self.yaw)
        self.yaw=wrap(self.yaw+float(np.clip(err,-math.pi/8,math.pi/8)))
        if abs(err)>math.pi/4:return self.pos
        # Same local collision rule for all methods. This reads detections only.
        if any(np.linalg.norm(xy(q)-xy(p))<2*DRONE_RADIUS+.15 for p in self.last_visible):
            self.path=[];return self.pos
        return q
    def accept(self,q):
        if q!=self.pos:
            self.distance+=float(np.linalg.norm(xy(q)-xy(self.pos)))
            self.pos=q
            if self.path and self.path[0]==q:self.path.pop(0)
            if not self.path and not self.returning:
                self.visits[q]+=1
                self.scans=16

def episode(scene,seed,method,condition='normal',max_steps=MAX_STEPS,record=False):
    occ,bases,valid,rects=layout(scene,seed);sensor=Sensor(occ)
    rng=np.random.default_rng(seed+100000)
    actors=[Controller(b,method,float(rng.uniform(-math.pi,math.pi)),deadline=max_steps) for b in bases]
    contacts=0;static_contacts=0;trajectory=[];new_contribution=[0,0];coverage_at_exit=None
    visible_steps=0;blocked_edges=0
    per_agent_at_exit=None;post_exit_new_team=[0,0];target_changes=[0,0];last_targets=[None,None]
    for t in range(max_steps):
        # Synchronous observations: both see the same pre-action world.
        packets=[sensor.scan(a.pos,a.yaw,[b.pos for j,b in enumerate(actors) if j!=i]) for i,a in enumerate(actors)]
        before=np.logical_or.reduce([a.map==0 for a in actors])
        for i,a in enumerate(actors):
            old=a.map==0;a.observe(packets[i],t)
            new_contribution[i]+=int(((a.map==0)&~old&~before&valid).sum())
            if t>=EXIT_STEP:post_exit_new_team[i]+=int(((a.map==0)&~old&~before&valid).sum())
        visible_steps+=int(any(p[2] for p in packets))
        if t==EXIT_STEP:
            coverage_at_exit=float((np.logical_or.reduce([a.map==0 for a in actors])&valid).sum()/valid.sum())
            per_agent_at_exit=[float(((a.map==0)&valid).sum()/valid.sum()) for a in actors]
        proposals=[a.decide(t,condition=='exit' and i==1 and t>=EXIT_STEP) for i,a in enumerate(actors)]
        for i,a in enumerate(actors):
            if a.target!=last_targets[i]:
                if t>=EXIT_STEP and not a.returning:target_changes[i]+=1
                last_targets[i]=a.target
        for i,(a,q) in enumerate(zip(actors,proposals)):
            if q!=a.pos and inflate(occ)[q]:static_contacts+=1
        # No oracle safety shield: conflicts are counted and end the episode.
        p0,p1=[xy(a.pos) for a in actors];q0,q1=[xy(q) for q in proposals]
        r=p0-p1;v=(q0-p0)-(q1-p1);u=float(np.clip(-r@v/max(v@v,1e-12),0,1))
        if np.linalg.norm(r+u*v)<2*DRONE_RADIUS:contacts+=1
        if static_contacts or contacts:break
        for a,q in zip(actors,proposals):a.accept(q)
        if record:
            trajectory.append({'t':t,'positions':[list(a.pos) for a in actors],
              'yaw':[a.yaw for a in actors],'returning':[a.returning for a in actors],
              'targets':[list(a.target) if a.target else None for a in actors],
              'observation_counts':[[len(p[0]),len(p[1]),len(p[2])] for p in packets],
              'coverage':[float(((a.map==0)&valid).sum()/valid.sum()) for a in actors],
              'visible':[bool(p[2]) for p in packets]})
        if all(a.done for a in actors):break
    seen=[(a.map==0)&valid for a in actors];union=seen[0]|seen[1]
    return {'scene':scene,'seed':seed,'method':method,'condition':condition,'steps':t+1,
      'coverage':float(union.sum()/valid.sum()),
      'overlap_union':float((seen[0]&seen[1]).sum()/max(1,union.sum())),
      'per_agent_coverage':[float(s.sum()/valid.sum()) for s in seen],
      'distance':[a.distance for a in actors],
      'returned':[a.done and a.pos==a.base for a in actors],
      'return_reason':[a.return_reason for a in actors],
      'collision':bool(contacts or static_contacts),'static_contacts':static_contacts,
      'budget_exceeded':any(a.distance>BUDGET for a in actors),
      'visible_steps':visible_steps,'coverage_at_exit':coverage_at_exit,
      'per_agent_coverage_at_exit':per_agent_at_exit,
      'post_exit_new_team_area_fraction':[x/float(valid.sum()) for x in post_exit_new_team],
      'post_exit_exploration_target_changes':target_changes,
      'timeout':t+1==max_steps and not all(a.done for a in actors),
      'trajectory':trajectory if record else None,
      'final_maps':[a.map.tolist() for a in actors] if record else None,
      'valid':valid.tolist() if record else None,'rects':rects if record else None}

def summarize(rows):
    out=[]
    for scene in SCENES:
        for condition in ('normal','exit'):
            for method in METHODS:
                r=[x for x in rows if (x['scene'],x['condition'],x['method'])==(scene,condition,method)]
                if not r:continue
                out.append(dict(scene=scene,condition=condition,method=method,n=len(r),
                  coverage_mean=float(np.mean([x['coverage'] for x in r])),
                  coverage_std=float(np.std([x['coverage'] for x in r])),
                  overlap_mean=float(np.mean([x['overlap_union'] for x in r])),
                  collision_rate=float(np.mean([x['collision'] for x in r])),
                  all_returned_rate=float(np.mean([all(x['returned']) for x in r])),
                  timeout_rate=float(np.mean([x['timeout'] for x in r])),
                  budget_exceeded_rate=float(np.mean([x['budget_exceeded'] for x in r]))))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=20)
    p.add_argument('--steps',type=int,default=MAX_STEPS);p.add_argument('--out',default='results')
    p.add_argument('--seed-start',type=int,default=1000)
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];start=time.time()
    with (out/'episodes.jsonl').open('w') as f:
        for scene in SCENES:
            for seed in range(args.seed_start,args.seed_start+args.seeds):
                for condition in ('normal','exit'):
                    for method in METHODS:
                        row=episode(scene,seed,method,condition,args.steps,record=seed==args.seed_start)
                        if seed==args.seed_start:(out/f'replay_{scene}_{condition}_{method}.json').write_text(json.dumps(row))
                        slim={k:v for k,v in row.items() if k not in ('trajectory','final_maps','valid','rects')}
                        rows.append(slim);f.write(json.dumps(slim)+'\n');f.flush()
                print(json.dumps({'scene':scene,'seed':seed,'episodes':len(rows),'seconds':round(time.time()-start,1)}),flush=True)
    (out/'summary.json').write_text(json.dumps(summarize(rows),indent=2))
    (out/'run.json').write_text(json.dumps({'seconds':time.time()-start,'seeds':args.seeds,'seed_start':args.seed_start,'max_steps':args.steps,
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'config':{'cell':CELL,'range':RANGE,'fov':FOV,'rays':RAYS,'dt':DT,'budget_m':BUDGET,'exit_step':EXIT_STEP,
                'radius':DRONE_RADIUS,'physics':'fixed-altitude cardinal kinematics, no Isaac dynamics'}},indent=2))

if __name__=='__main__':main()
