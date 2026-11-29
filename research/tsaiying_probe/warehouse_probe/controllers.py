"""Velocity-level controllers: observation inputs only, common Lee flight control."""
import torch
from layout import PEEK_WAYPOINTS


class RuleController:
    def __init__(self,name,device):
        self.name,self.device=name,device
        self.waypoint=0
        self.commands=torch.cartesian_prod(torch.tensor([0.,.35,.7,1.1],device=device),
                                            torch.tensor([-.7,-.35,0.,.35,.7],device=device))
        self.times=torch.linspace(.15,1.5,10,device=device)

    def __call__(self,td,rays):
        # Ego state is available to every controller, including PPO/controller.
        ego=td['info','drone_state'][:,0]
        pos,vel=ego[:,:3],ego[:,7:10]
        goal=torch.tensor([6.5,0.],device=self.device)
        if self.name=='peek_dwa':
            target=torch.tensor(PEEK_WAYPOINTS[self.waypoint],device=self.device)
            if (pos[0,:2]-target).norm()<.35:
                self.waypoint=min(self.waypoint+1,len(PEEK_WAYPOINTS)-1)
                target=torch.tensor(PEEK_WAYPOINTS[self.waypoint],device=self.device)
        else:target=goal
        delta=target-pos[0,:2]
        vz=(1.2-pos[:,2]).clamp(-.45,.45)
        if self.name=='direct':
            vxy=delta/delta.norm().clamp_min(.01)*1.1
        else:
            commands=self.commands
            if self.name=='slow_dwa':commands=commands*.65
            future=commands[:,None,:]*self.times[None,:,None]
            # Reconstruct STATIC sensor returns from the same filtered LiDAR.
            scan=td['agents','observation','lidar'][0,0]
            hit=scan>.01
            distances=(4.-scan).reshape(-1)
            cloud=rays[0].reshape(-1,3)[:,:2]*distances[:,None]
            cloud=cloud[hit.reshape(-1)]
            risk=torch.zeros(len(commands),device=self.device)
            if len(cloud):
                separation=(future[:,:,None]-cloud[None,None]).norm(dim=-1)
                risk+=(separation.amin(dim=(1,2))<.34).float()*100
            # NavRL slot: unit rpos (3), horizontal distance, dz, velocity (3), size (2).
            dynamic=td['agents','observation','dynamic_obstacle'][0,0]
            valid=dynamic.abs().sum(-1)>1e-8
            dynamic=dynamic[valid]
            if len(dynamic):
                norm=(dynamic[:,3].square()+dynamic[:,4].square()).sqrt()
                relative=dynamic[:,:2]*norm[:,None]
                axis=td['agents','observation','direction'][0,0,:2]
                axis=axis/axis.norm().clamp_min(1e-6)
                rotation=torch.stack((axis,torch.stack((-axis[1],axis[0]))),dim=1)
                relative=relative@rotation.T
                measured_velocity=dynamic[:,5:7]@rotation.T
                predicted=relative[None,None]+measured_velocity[None,None]*self.times[None,:,None,None]
                separation=(future[:,:,None]-predicted).norm(dim=-1)
                risk+=(separation.amin(dim=(1,2))<.52).float()*100
            end=pos[0,:2]+future[:,-1]
            score=-(end-target).norm(dim=-1)-risk-.05*(commands-vel[0,:2]).norm(dim=-1)
            # Prefer small lateral motion unless it improves safety/target progress.
            score-=.03*commands[:,1].abs()
            vxy=commands[score.argmax()]
        return torch.cat((vxy,vz)).reshape(1,3)
