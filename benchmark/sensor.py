"""Finite ray fan and nearest-surface observation for the warehouse."""
import torch


def pattern(cfg, device):
    lo, hi, step = cfg.horizontal
    h, v = torch.meshgrid(
        torch.arange(lo, hi + 1, step, device=device),
        torch.tensor(cfg.vertical, device=device), indexing="ij",
    )
    h, v = h.deg2rad(), v.deg2rad()
    directions = torch.stack((v.cos() * h.cos(), v.cos() * h.sin(), v.sin()), -1)
    directions = directions.reshape(-1, 3)
    return torch.zeros_like(directions), directions


def rotate_yaw(rays, q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = yaw.cos()[..., None], yaw.sin()[..., None]
    x, y, z = rays.unbind(-1)
    return torch.stack((c*x-s*y, s*x+c*y, z), -1)


def box_distances(origin, directions, centers, width):
    delta = centers[None, None] - origin[:, None, None]
    ray = directions[:, :, None]
    parallel = ray.abs() < 1e-7
    safe = torch.where(parallel, 1., ray)
    a, b = (delta-width/2)/safe, (delta+width/2)/safe
    near = torch.where(parallel, -torch.inf, a.minimum(b)).amax(-1)
    far = torch.where(parallel, torch.inf, a.maximum(b)).amin(-1)
    valid = (~parallel | (delta.abs() <= width/2)).all(-1)
    distance = torch.where(near >= 0, near, far)
    return torch.where(valid & (far >= near.clamp_min(0)), distance, torch.inf)


def sense(origin, directions, static, centers, velocity, width, limit, condition):
    distances = box_distances(origin, directions, centers, width)
    dynamic, index = distances.min(-1)
    depth = static.minimum(dynamic)
    hit = depth <= limit
    visible = (dynamic <= limit) & ((dynamic < static) | (condition == 'transparent_dynamic'))
    wins = torch.arange(len(centers), device=centers.device) == index[..., None]
    distance = torch.where(wins & visible[..., None], dynamic[..., None], torch.inf).amin(1)
    order = distance.argsort(stable=True)
    ranked = distance.gather(1, order)
    valid = ranked.isfinite()
    values = torch.cat((centers[order]-origin[:, None], velocity[order],
                        torch.full_like(centers[order], width), ranked[..., None]), -1)
    return depth.clamp_max(limit), hit, torch.where(valid[..., None], values, 0.), valid


def legacy_depth(depth, limit, cfg):
    lo, hi, step = cfg.horizontal
    angles = torch.arange(lo, hi+1, step, device=depth.device)
    indices = (angles % 360 // 10).long()
    packed = depth.new_zeros((*depth.shape[:-2], 36, 4))
    packed[..., indices, :] = limit-depth
    return packed
