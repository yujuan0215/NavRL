"""Two-dimensional A* over the nominal static map."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from math import dist, floor, ceil

REFERENCE_ALTITUDE = 1.2
GRID_M = 0.20
# Authored Hummingbird horizontal collider radius plus one terrain grid cell.
CLEARANCE_M = 0.27 + 0.10
NEIGHBORS = tuple((i, j) for i, j in product((-1, 0, 1), repeat=2) if i or j)


def intersects(start, end, rectangle):
    """Closed 2D segment against a closed axis-aligned rectangle."""
    x0, y0, x1, y1 = rectangle
    first, last = 0.0, 1.0
    for a, b, lo, hi in zip(start, end, (x0, y0), (x1, y1)):
        delta = b - a
        if delta == 0:
            if not lo <= a <= hi:
                return False
            continue
        entry, exit = sorted(((lo - a) / delta, (hi - a) / delta))
        first, last = max(first, entry), min(last, exit)
        if first > last:
            return False
    return True


@dataclass(frozen=True)
class NominalMap:
    shelves: tuple
    bounds: tuple

    @property
    def expanded_shelves(self):
        return tuple(
            (x - sx / 2 - CLEARANCE_M, y - sy / 2 - CLEARANCE_M,
             x + sx / 2 + CLEARANCE_M, y + sy / 2 + CLEARANCE_M)
            for _, x, y, sx, sy, _ in self.shelves
        )


class GlobalPlanner:
    def __init__(self, nominal_map: NominalMap):
        self.rectangles = nominal_map.expanded_shelves
        self.x_bound, self.y_bound = nominal_map.bounds[:2]
        self.x_limit = self.x_bound - CLEARANCE_M
        self.y_limit = self.y_bound - CLEARANCE_M

    def allows(self, point):
        x, y = point[:2]
        return (abs(x) <= self.x_limit and abs(y) <= self.y_limit
                and not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in self.rectangles))

    def clear_segment(self, start, end):
        start, end = tuple(start[:2]), tuple(end[:2])
        return (self.allows(start) and self.allows(end)
                and not any(intersects(start, end, rect) for rect in self.rectangles))

    def reentry_waypoint(self, position):
        """Find a local-control target back inside the A* region."""
        x, y, z = position
        if abs(x) > self.x_bound or abs(y) > self.y_bound:
            raise ValueError('reentry requires a position inside the flight bounds')

        margin = GRID_M / 2
        if abs(x) > self.x_limit or abs(y) > self.y_limit:
            safe_x, safe_y = self.x_limit - margin, self.y_limit - margin
            target = (max(-safe_x, min(x, safe_x)), max(-safe_y, min(y, safe_y)))
            if self.allows(target) and not any(intersects((x, y), target, box) for box in self.rectangles):
                return (*target, z)

        for box in self.rectangles:
            x0, y0, x1, y1 = box
            if x0 <= x <= x1 and y0 <= y <= y1:
                targets = ((x0 - margin, y), (x1 + margin, y), (x, y0 - margin), (x, y1 + margin))
                target = min(targets, key=lambda point: dist((x, y), point))
                if self.allows(target) and not any(
                    other != box and intersects((x, y), target, other) for other in self.rectangles
                ):
                    return (*target, z)
        raise ValueError('no reentry waypoint on the nominal static map')

    @staticmethod
    def _nearby(point):
        x, y = (v / GRID_M for v in point)
        return product(range(floor(x) - 1, ceil(x) + 2), range(floor(y) - 1, ceil(y) + 2))

    @staticmethod
    def _xy(node):
        return node[0] * GRID_M, node[1] * GRID_M

    def plan(self, position, destination):
        """Return waypoints excluding the start, ending at the exact destination XY."""
        start, goal = tuple(position[:2]), tuple(destination[:2])
        if not self.allows(start) or not self.allows(goal):
            raise ValueError('A* endpoints must be within nominal clearance and bounds')
        if self.clear_segment(start, goal):
            return [(*goal, REFERENCE_ALTITUDE)]

        # The exact endpoints connect to nearby visible grid nodes.
        starts = [node for node in self._nearby(start) if self.clear_segment(start, self._xy(node))]
        ends = {node for node in self._nearby(goal) if self.clear_segment(self._xy(node), goal)}
        costs = {node: dist(start, self._xy(node)) for node in starts}
        parents = {node: None for node in starts}
        queue = []
        for node, cost in costs.items():
            heappush(queue, (cost + dist(self._xy(node), goal), cost, node))

        while queue:
            _, cost, node = heappop(queue)
            if cost != costs[node]:
                continue
            xy = self._xy(node)
            if node in ends:
                route = [goal]
                while node is not None:
                    route.append(self._xy(node))
                    node = parents[node]
                return self._waypoints(start, route[::-1])
            for dx, dy in NEIGHBORS:
                other = node[0] + dx, node[1] + dy
                neighbor = self._xy(other)
                new_cost = cost + dist(xy, neighbor)
                if new_cost < costs.get(other, float('inf')) and self.clear_segment(xy, neighbor):
                    costs[other] = new_cost
                    parents[other] = node
                    heappush(queue, (new_cost + dist(neighbor, goal), new_cost, other))
        raise ValueError('no path on the nominal static map')

    def _waypoints(self, start, route):
        # Straight-line shortcuts use the same clearance checks as the grid edges.
        result = []
        while route:
            last = next(i for i in reversed(range(len(route))) if self.clear_segment(start, route[i]))
            start = route[last]
            result.append((*start, REFERENCE_ALTITUDE))
            route = route[last + 1:]
        return result
