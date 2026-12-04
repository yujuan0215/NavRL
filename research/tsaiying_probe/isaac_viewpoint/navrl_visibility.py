"""Isaac Lab mesh visibility adapter; imported only after SimulationApp starts.

Rebuild actor dynamic observations from visible candidates BEFORE nearest-K.
Original reward/collision paths remain untouched. No hidden truth in actor slots.
"""
import math
import torch


def visible_dynamic_input(env, hfov=90.):
    from isaaclab.sensors import RayCaster
    from isaaclab.utils.warp import raycast_mesh
    from utils import vec_to_new_frame

    n, k = env.num_envs, env.cfg.algo.feature_extractor.dyn_obs_num
    count = env.dyn_obs_state.shape[0]
    if count == 0:
        return torch.zeros(n,1,k,10,device=env.device), torch.zeros(n,k,dtype=torch.bool,device=env.device)
    origin = env.root_state[:,0,:3]
    targets = env.dyn_obs_state[None,:,:3].expand(n,-1,-1)
    rel = targets-origin[:,None]
    distance = rel.norm(dim=-1)
    direction = rel/distance[:,:,None].clamp_min(1e-6)
    starts = origin[:,None,:].expand_as(targets).contiguous()
    hit_dist=torch.full_like(distance,float('inf'))
    # Every registered static sensor mesh participates in occlusion.
    for path in env.lidar.cfg.mesh_prim_paths:
        _, candidate, _, _ = raycast_mesh(starts, direction.contiguous(),
                                         RayCaster.meshes[path],
                                         max_dist=float(env.lidar_range),return_distance=True)
        hit_dist=torch.minimum(hit_dist,candidate)
    q=env.root_state[:,0,3:7]
    yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
    heading=torch.stack((yaw.cos(),yaw.sin()),-1)
    horizontal=rel[:,:,:2].norm(dim=-1)
    in_fov=(rel[:,:,:2]*heading[:,None]).sum(-1)/horizontal.clamp_min(1e-6) >= math.cos(math.radians(hfov/2))
    elevation=torch.rad2deg(torch.atan2(rel[:,:,2],horizontal))
    visible=(distance <= env.lidar_range) & in_fov & (elevation>=env.lidar_vfov[0]) & (elevation<=env.lidar_vfov[1])
    if getattr(env, "sensing", "opaque") == "transparent":
        hit_dist = torch.full_like(hit_dist, float("inf"))
    visible &= hit_dist >= distance-1e-3
    # Evaluation counterfactuals preserve target time, forward progress, and
    # actual flight dynamics. Only dynamic information is removed.
    center = origin.clone()
    center[:, 1] = 0.
    center_rel = targets - center[:, None]
    center_dist = center_rel.norm(dim=-1)
    center_clear = torch.ones_like(visible)
    if env.sensing == "no_side" or getattr(env, "audit_viewpoint", False):
        for path in env.lidar.cfg.mesh_prim_paths:
            _, hit, _, _ = raycast_mesh(
                center[:, None, :].expand_as(targets).contiguous(),
                (center_rel / center_dist[..., None].clamp_min(1e-6)).contiguous(),
                RayCaster.meshes[path], max_dist=float(env.lidar_range),
                return_distance=True)
            center_clear &= hit >= center_dist - 1e-3
    fixed_fov = rel[..., 0] / horizontal.clamp_min(1e-6) >= math.cos(math.radians(hfov/2))
    env.viewpoint_reveal = visible & ~center_clear
    env.yaw_reveal = visible & ~fixed_fov
    if env.sensing == "no_side":
        visible &= center_clear
    ranked=distance.masked_fill(~visible,float('inf'))
    selected=torch.argsort(ranked,dim=1,stable=True)[:,:min(k,count)]
    valid=visible.gather(1,selected)
    rp=rel.gather(1,selected[:,:,None].expand(-1,-1,3)).clone()
    # Match NavRL's tall-cylinder representation while keeping true 3D rays above.
    # All warehouse targets are finite 3D cuboids; preserve their true dz.
    target_dir=env.target_dir.clone();target_dir[...,2]=0
    rg=vec_to_new_frame(rp,target_dir)
    norm=rp.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    velocity=vec_to_new_frame(env.dyn_obs_vel[selected],target_dir)
    size=env.dyn_obs_size[selected]
    width=size[...,0:1]/env.dyn_obs_width_res-1
    height=torch.where(size[...,2:3]>env.max_obs_3d_height,0.,size[...,2:3])
    value=torch.cat((rg/norm,rg[:,:,:2].norm(dim=-1,keepdim=True),rg[:,:,2:3],velocity,width,height),-1)
    value=torch.where(valid[:,:,None],value,0.)
    if count<k:
        value=torch.nn.functional.pad(value,(0,0,0,k-count))
        valid=torch.nn.functional.pad(valid,(0,k-count))
    # Audit metadata is separate from the observation TensorDict.
    env.active_probe_visibility=dict(visible=visible.detach(),selected_visible=valid.detach())
    return value[:,None],valid


def filter_actor_observations(env, obs):
    obs=dict(obs)
    obs['dynamic_obstacle'],_=visible_dynamic_input(env)
    # Hide static rays outside the same sensor FOV; collision uses original scan.
    q=env.root_state[:,0,3:7]
    yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
    heading=torch.stack((yaw.cos(),yaw.sin()),-1)
    obs['state'] = torch.cat((obs['state'], heading), dim=-1)
    rays=env.lidar._ray_directions_w.reshape(env.num_envs,env.lidar_hbeams,env.lidar_vbeams,3)
    hnorm=rays[...,:2].norm(dim=-1).clamp_min(1e-6)
    keep=(rays[...,:2]*heading[:,None,None]).sum(-1)/hnorm >= math.cos(math.radians(45))
    # Zero means no return in NavRL's range-minus-distance encoding.
    obs['lidar']=torch.where(keep[:,None],obs['lidar'],0.)
    import os
    if os.environ.get('PROBE_AUDIT_LOG')=='1':
        calls=getattr(env,'_probe_audit_calls',0)
        if calls<3:
            import json
            print('PROBE_ADAPTER_AUDIT '+json.dumps(dict(
                origin=env.root_state[:,0,:3].detach().cpu().tolist(),
                dynamic_targets=env.dyn_obs_state[:,:3].detach().cpu().tolist(),
                visible=env.active_probe_visibility.get('visible',torch.empty(0)).cpu().tolist(),
                actor_dynamic=obs['dynamic_obstacle'].detach().cpu().tolist(),
                static_meshes=list(env.lidar.cfg.mesh_prim_paths))),flush=True)
        env._probe_audit_calls=calls+1
    return obs
