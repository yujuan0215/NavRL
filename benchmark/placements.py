"""Deterministic station and base positions in Warehouse world coordinates."""

from math import dist, hypot

from planner import CLEARANCE_M, REFERENCE_ALTITUDE, GlobalPlanner

ARRIVAL_RADIUS_M = 0.4
STATION_POSITIONS = tuple(
    (x, y, REFERENCE_ALTITUDE) for x, y in (
        (6.5, 0.0), (-6.5, -2.6), (-6.5, 2.6), (6.5, 2.6),
        (-4.0, -2.6), (0.0, 2.6), (4.0, -2.6), (6.5, -2.6),
        (-4.0, 2.6), (0.0, -2.6), (4.0, 2.6), (6.5, 4.4),
    )
)
STATION_CONFIGS = {count: STATION_POSITIONS[:count] for count in (1, 4, 8, 12)}
BASE_POSITIONS = tuple(
    (x, y, REFERENCE_ALTITUDE) for x, y in (
        (-6.5, 0.0), (-6.5, -4.4), (-6.5, 4.4), (6.5, -4.4),
    )
)


def _distance_to_rectangle(x, y, rect):
    x0, y0, x1, y1 = rect
    return hypot(max(x0 - x, x - x1, 0.0), max(y0 - y, y - y1, 0.0))


def validate_placements(warehouse, bases, stations, scripted_scene):
    """Check arrival regions and connectivity against the canonical Warehouse."""
    planner = GlobalPlanner(warehouse)
    cube_half = scripted_scene.box_width / 2
    mover_xy_envelopes = [
        (x - ax - cube_half, y - ay - cube_half, x + ax + cube_half, y + ay + cube_half)
        for (x, y, _), (ax, ay, _) in zip(scripted_scene.center, scripted_scene.amplitude)
    ]
    sites = (*bases, *stations)
    for i, (x, y, z) in enumerate(sites):
        radius = ARRIVAL_RADIUS_M
        if not (abs(x) + radius < planner.x_limit and abs(y) + radius < planner.y_limit
                and warehouse.bounds[2] < z - radius and z + radius < warehouse.bounds[3]):
            raise ValueError(f'placement {(x, y, z)} is too close to a flight boundary')
        if any(_distance_to_rectangle(x, y, rect) <= radius for rect in planner.rectangles):
            raise ValueError(f'placement {(x, y, z)} has insufficient shelf clearance')
        if any(_distance_to_rectangle(x, y, rect) <= radius + CLEARANCE_M for rect in mover_xy_envelopes):
            raise ValueError(f'placement {(x, y, z)} intersects a scripted traffic envelope')
        if any(dist((x, y, z), other) <= 2 * radius + CLEARANCE_M for other in sites[:i]):
            raise ValueError(f'placement {(x, y, z)} is too close to another station or base')
        if i:
            planner.plan(bases[0], (x, y, z))
