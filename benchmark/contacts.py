"""Filtered PhysX contact points for authored Hummingbird rigid bodies."""
import torch


def has_collider_contact(separations, counts, starts):
    """Detect nonpositive separations in the valid contact point slices."""
    counts, starts = counts.to(torch.int64), starts.to(torch.int64)
    total = int(counts.sum().item())
    if total == 0:
        return False
    capacity = separations.numel()
    last = starts + counts
    if ((counts > 0) & ((starts < 0) | (last > capacity))).any() or total >= capacity:
        raise RuntimeError('PhysX contact data exceeded the peer contact buffer')
    indices = torch.arange(capacity, device=separations.device)
    valid_counts = (indices >= starts.reshape(-1, 1)) & (indices < last.reshape(-1, 1))
    return bool((valid_counts.any(0) & (separations.reshape(-1) <= 0)).any())


class PeerContacts:
    BODY_NAMES = ('base_link', 'rotor_0', 'rotor_1', 'rotor_2', 'rotor_3')

    @classmethod
    def body_groups(cls, prim_paths):
        return [[f'{prim}/{name}' for name in cls.BODY_NAMES] for prim in prim_paths]

    @classmethod
    def enable(cls, prim_paths, stage):
        from pxr import PhysxSchema, UsdPhysics

        for group in cls.body_groups(prim_paths):
            for path in group:
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise RuntimeError(f'expected an authored Hummingbird rigid body at {path}')
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)

    def __init__(self, prim_paths, simulation_view):
        groups = self.body_groups(prim_paths)
        sensors = [path for group in groups for path in group]
        filters = [
            [path for j, peers in enumerate(groups) if j != i for path in peers]
            for i, group in enumerate(groups) for _ in group
        ]
        self.view = simulation_view.create_rigid_contact_view(
            sensors, filter_patterns=filters, max_contact_data_count=4096,
        )
        if self.view.sensor_count != len(sensors) or self.view.filter_count != len(filters[0]):
            raise RuntimeError('PhysX failed to initialize filtered Hummingbird body contact tracking')

    def collided(self, dt):
        _, _, _, separations, counts, starts = self.view.get_contact_data(dt)
        return has_collider_contact(separations, counts, starts)
