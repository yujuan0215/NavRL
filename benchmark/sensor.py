"""Finite ray fan and nearest-surface observation for the warehouse."""
import torch

from sensor_config import legacy_ppo_bins, ray_grid


def angle_axes(cfg, device):
    grid = ray_grid(cfg)
    return (torch.tensor(grid.azimuths, dtype=torch.float32, device=device),
            torch.tensor(grid.elevations, dtype=torch.float32, device=device))


def pattern(cfg, device):
    h, v = torch.meshgrid(*angle_axes(cfg, device), indexing="ij")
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
    return _box_intersections(delta, ray, width)


def _box_intersections(delta, ray, width):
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
    return visible_surfaces(origin, static, distances, centers, velocity,
                            torch.full_like(centers, width), limit, condition, len(centers))


def visible_surfaces(origin, static, distances, centers, velocity, dimensions, limit, condition, slots):
    """Fuse already intersected surfaces, with IDs in deterministic tie order."""
    if not len(centers):
        return (static.clamp_max(limit), static <= limit,
                origin.new_zeros((len(origin), slots, 10)),
                torch.zeros((len(origin), slots), dtype=torch.bool, device=origin.device))

    dynamic, index = distances.min(-1)
    depth = static.minimum(dynamic)
    hit = depth <= limit
    visible = (dynamic <= limit) & ((dynamic < static) | (condition == 'transparent_dynamic'))
    wins = torch.arange(len(centers), device=centers.device) == index[..., None]
    distance = torch.where(wins & visible[..., None], dynamic[..., None], torch.inf).amin(1)
    order = distance.argsort(stable=True)[:, :slots]
    ranked = distance.gather(1, order)
    valid = ranked.isfinite()
    values = torch.cat((centers[order] - origin[:, None], velocity[order],
                        dimensions[order], ranked[..., None]), -1)
    values = torch.where(valid[..., None], values, 0.)
    padding = slots - values.shape[1]
    return (depth.clamp_max(limit), hit, torch.nn.functional.pad(values, (0, 0, 0, padding)),
            torch.nn.functional.pad(valid, (0, padding)))


def _inverse_rotate(quaternion, vector):
    w, xyz = quaternion[..., :1], -quaternion[..., 1:]
    cross = 2 * torch.linalg.cross(xyz, vector)
    return vector + w * cross + torch.linalg.cross(xyz, cross)


def _cylinder_intersections(origin, ray, radius, half_height):
    """Nearest nonnegative intersection with a finite local Z cylinder."""
    o, d = origin[..., :2], ray[..., :2]
    a = d.square().sum(-1)
    b = (o * d).sum(-1)
    c = o.square().sum(-1) - radius.square()
    disc = b.square() - a * c
    root = disc.clamp_min(0).sqrt()
    denom = a.clamp_min(1e-12)
    sides = torch.stack(((-b - root) / denom, (-b + root) / denom), -1)
    side_z = origin[..., 2:3] + sides * ray[..., 2:3]
    side_hit = (a[..., None] > 1e-12) & (disc[..., None] >= 0) & (sides >= 0) & (side_z.abs() <= half_height[..., None])

    dz = ray[..., 2:3]
    safe_dz = torch.where(dz.abs() > 1e-7, dz, 1.)
    caps = (torch.stack((-half_height, half_height), -1) - origin[..., 2:3]) / safe_dz
    cap_xy = o[..., None, :] + caps[..., None] * d[..., None, :]
    cap_hit = (dz.abs() > 1e-7) & (caps >= 0) & (cap_xy.square().sum(-1) <= radius[..., None].square())
    return torch.minimum(torch.where(side_hit, sides, torch.inf).amin(-1),
                         torch.where(cap_hit, caps, torch.inf).amin(-1))


def peer_surface_distances(origin, directions, centers, quaternions, base_size, rotor_radius, rotor_half_height):
    """Intersect rays with each peer's authored box and four live rotor cylinders.

    Observer and peer axes use the same UAV order. The diagonal is excluded
    before these returns participate in the nearest-surface selection.
    """
    local_origins = _inverse_rotate(quaternions[None], origin[:, None, None] - centers[None])
    rays = _inverse_rotate(quaternions[None, None], directions[:, :, None, None])
    box = _box_intersections(-local_origins[:, None, :, 0], rays[..., 0, :], base_size)
    rotor = _cylinder_intersections(local_origins[:, None, :, 1:], rays[..., 1:, :],
                                    rotor_radius, rotor_half_height).amin(-1)
    self_mask = torch.eye(len(origin), dtype=torch.bool, device=origin.device)
    return torch.minimum(box, rotor).masked_fill(self_mask[:, None], torch.inf)


def legacy_depth(depth, limit, cfg):
    grid = ray_grid(cfg)
    if depth.shape[-2:] != grid.shape:
        raise ValueError(f'PPO depth shape {tuple(depth.shape[-2:])} does not match sensor grid {grid.shape}')
    indices = list(legacy_ppo_bins(grid))
    packed = depth.new_zeros((*depth.shape[:-2], 36, 4))
    packed[..., indices, :] = limit-depth
    return packed
