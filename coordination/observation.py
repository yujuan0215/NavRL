"""Research-only runtime annotations for the shared observation pipeline.

The shared benchmark files stay untouched. This adapter uses the existing
candidate ordering in SharedEnv: scripted boxes first, then peer UAV bodies.
"""

import numpy as np

from .gru_schema import ObjectType


def _visible_object_types(static, distances, limit, condition, slots, obstacle_count, peer_count):
    import torch

    observers, _, candidates = distances.shape
    if candidates != obstacle_count + peer_count:
        raise RuntimeError(
            "cannot classify dynamic candidates: SharedEnv candidate order or count changed"
        )
    result = torch.zeros((observers, slots), dtype=torch.int8, device=distances.device)
    if not candidates:
        return result

    nearest, index = distances.min(-1)
    visible = (nearest <= limit) & (
        (nearest < static) | (condition == "transparent_dynamic")
    )
    wins = torch.arange(candidates, device=distances.device) == index[..., None]
    per_candidate = torch.where(
        wins & visible[..., None], nearest[..., None], torch.inf
    ).amin(1)
    order = per_candidate.argsort(stable=True)[:, :slots]
    ranked = per_candidate.gather(1, order)
    candidate_types = torch.cat((
        torch.full((obstacle_count,), int(ObjectType.SCRIPTED_OBSTACLE),
                   dtype=torch.int8, device=distances.device),
        torch.full((peer_count,), int(ObjectType.PEER_UAV),
                   dtype=torch.int8, device=distances.device),
    ))
    selected = torch.where(
        torch.isfinite(ranked), candidate_types[order],
        torch.zeros_like(candidate_types[order]),
    )
    return torch.nn.functional.pad(selected, (0, slots - selected.shape[1]))


def install_shared_env_annotations(shared_env_module):
    """Temporarily annotate exact slot type and sensor origin at observation time."""
    shared_type = shared_env_module.SharedEnv
    original_compute = shared_type._compute_state_and_obs
    original_visible = shared_env_module.visible_surfaces
    context = {}

    def annotated_visible(origins, static, distances, centers, velocity, dimensions,
                          limit, condition, slots):
        output = original_visible(origins, static, distances, centers, velocity,
                                  dimensions, limit, condition, slots)
        env = context.get("env")
        if env is None:
            raise RuntimeError("dynamic object annotation ran outside SharedEnv observation")
        peer_count = int(env.drone.n) if env.peer_contacts is not None else 0
        context["object_type"] = _visible_object_types(
            static, distances, limit, condition, slots,
            int(env.scenario.num_scripted_obstacles), peer_count,
        )
        return output

    def annotated_compute(self):
        context.clear()
        context["env"] = self
        try:
            observation = original_compute(self)
            object_type = context.get("object_type")
            if object_type is None:
                raise RuntimeError("SharedEnv did not produce dynamic slot type annotations")
            self._task3_object_type = object_type.detach().clone()
            self._task3_sensor_origin_world = torch_cat_origins(self)
            return observation
        finally:
            context.clear()

    shared_env_module.visible_surfaces = annotated_visible
    shared_type._compute_state_and_obs = annotated_compute

    def uninstall():
        shared_env_module.visible_surfaces = original_visible
        shared_type._compute_state_and_obs = original_compute

    return uninstall


def torch_cat_origins(env):
    import torch

    return torch.cat([lidar.data.pos_w for lidar in env.lidars]).detach().clone()


def observation_annotations(env, observer_index, slot_count):
    """Return exact current sensor annotations or explicit unavailable values."""
    object_type = getattr(env, "_task3_object_type", None)
    sensor_origin = getattr(env, "_task3_sensor_origin_world", None)
    if object_type is None or sensor_origin is None:
        return (np.zeros(slot_count, dtype=np.int8),
                np.full(3, np.nan, dtype=np.float32), False)
    types = object_type[observer_index].detach().cpu().numpy().astype(np.int8, copy=True)
    origin = sensor_origin[observer_index].detach().cpu().numpy().astype(np.float32, copy=True)
    if types.shape != (slot_count,) or origin.shape != (3,):
        raise RuntimeError("unexpected Task 3 observation annotation shape")
    return types, origin, True
