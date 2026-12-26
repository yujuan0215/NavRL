"""Shelf layouts for run_rq1_train_layouts.py (training) and run_rq1_multi.py LAYOUT=... (evaluation). No Isaac, no torch.

Every layout is a warehouse of the benchmark's kind inside the same bounds: one long middle aisle with a cube moving along it,
cross aisles with cubes moving across, side aisles. Varied: position and width of all aisles, shelf depth, number of cross aisles
(1-3), missing shelves, cube centres and amplitudes. Vertical motion, cube size, shelf height and cube speeds are the benchmark's.
  TRAIN     8 layouts, used in training together with the benchmark layout
  HELD_OUT  4 layouts, never used in training: evaluation only
Layouts are in local coordinates. In training they lie in one terrain, SPACING m apart in y (terrain_shelves, offset); a drone at
the bound (|y| = 5.5) with 4 m LiDAR cannot see the neighbour's shelves (first one at SPACING - EDGE = 9.6 m).
All coordinates are multiples of 0.1 m, the terrain cell.
"""
import random
from dataclasses import dataclass

SHELF_H, EDGE, SPACING, TERRAIN_X = 2.6, 4.4, 14.0, 40.0
PAD, CUBE = 0.20, 0.44                    # scoring padding, cube width (reference.yaml)
MID = 2                                   # index of the cube in the middle aisle
PARKED = (40.0, 40.0, 1.2)
MID_JITTER = 0.3                          # training draws the middle cube's y within +- this of the aisle centre (rq1_layout jitter)


@dataclass(frozen=True)
class Layout:
    name: str
    shelves: tuple                        # (name, x, y, size x, size y, height), as NominalMap.shelves
    center: tuple                         # 5 cube centres
    amplitude: tuple                      # 5 cube amplitudes
    aisle_y: float                        # centre and half width of the middle aisle
    aisle_h: float


def _snap(v):
    return round(v * 10) / 10


def _make(name, rng):
    u = lambda a, b: _snap(rng.uniform(a, b))
    # x: cross aisles (centre, width) between the shelf columns
    n = rng.choices((1, 2, 3), (0.2, 0.55, 0.25))[0]
    left, right = u(-5.4, -4.8), u(4.8, 5.4)
    while True:
        c = {1: [u(-1.2, 1.2)], 2: [u(-2.7, -1.2), u(1.2, 2.7)], 3: [u(-3.5, -2.5), u(-.5, .5), u(2.5, 3.5)]}[n]
        g = [u(1.5, 2.0) for _ in c]
        edges = [left, *[_snap(e) for a, w in zip(c, g) for e in (a - w / 2, a + w / 2)], right]
        cols = list(zip(edges[::2], edges[1::2]))
        if min(b - a for a, b in cols) >= 1.0:
            break
    # y: middle aisle, then on each side an inner row, a side aisle and (if there is room) an outer row
    y0, h = u(-.5, .5), u(.8, 1.1)
    rows = []
    for s in (-1, 1):
        a = _snap(s * y0 + h)             # distances measured outwards on side s
        b = _snap(a + u(.7, 1.2))
        rows.append((s, a, b))
        a = _snap(b + u(1.6, 2.1))
        if EDGE - a >= .5:
            rows.append((s, a, EDGE))
    shelves = []
    for r, (s, a, b) in enumerate(rows):
        for k, (x0, x1) in enumerate(cols):
            if rng.random() < .1:
                continue                  # missing shelf
            shelves.append((f'R{r + 1}C{k + 1}', (x0 + x1) / 2, s * (a + b) / 2, x1 - x0, b - a, SHELF_H))
    # cubes 0, 1 cross the middle aisle; 2 moves along it; 3, 4 move in cross aisles beside it (as in reference.yaml)
    use = sorted(rng.sample(range(n), min(n, 2)))
    center, amp = [PARKED] * 5, [(0., 0., 0.)] * 5
    for j, k in enumerate(use):
        room = max(0., g[k] / 2 - CUBE / 2 - .3)
        x = _snap(c[k] + rng.uniform(-room, room))
        center[j], amp[j] = (x, u(-.3, .3), 1.2), (0., u(2.6, 3.2), .1)
        center[3 + j], amp[3 + j] = (x, rng.choice((-3., 3.)), 1.2), (0., u(.5, .9), .1)
    center[MID], amp[MID] = (u(-.4, .4), y0, 1.2), (u(3.9, 4.6), 0., .1)
    return Layout(name, tuple(shelves), tuple(center), tuple(amp), y0, h)


def problems(lay):
    """Geometry errors of a layout (empty list = usable). Swept cubes are checked at their full amplitude and middle-cube jitter."""
    bad, R = [], [(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2) for _, x, y, sx, sy, _ in lay.shelves]
    if len(R) < 6:
        bad.append('fewer than 6 shelves')
    if any(abs(v) > 5.45 for r in R for v in (r[0], r[2])) or any(abs(v) > EDGE + 1e-6 for r in R for v in (r[1], r[3])):
        bad.append('shelf outside the shelf area')
    for k, (c, a) in enumerate(zip(lay.center, lay.amplitude)):
        if c == PARKED:
            continue
        ex, ey = a[0] + CUBE / 2, a[1] + CUBE / 2 + (MID_JITTER if k == MID else 0.)
        if any(x0 < c[0] + ex and x1 > c[0] - ex and y0 < c[1] + ey and y1 > c[1] - ey for x0, y0, x1, y1 in R):
            bad.append(f'cube {k} runs into a shelf')
        if abs(c[1]) + ey > 5.5 or abs(c[0]) + ex > 5.6:
            bad.append(f'cube {k} leaves the area')
    # free width (drone centre) beside a centred middle cube: benchmark 0.18 m
    if (lay.aisle_h - PAD) - (CUBE / 2 + PAD) < .18 - 1e-6:
        bad.append('middle aisle narrower than the benchmark')
    near = [r for r in R if min(abs(r[1] - lay.aisle_y), abs(r[3] - lay.aisle_y)) <= lay.aisle_h + 1e-6]
    if {r[1] > lay.aisle_y for r in near} != {True, False} or len(near) < 2 * len({r[0] for r in R}) - 1:
        bad.append('middle aisle is open')
    return bad


def _pool(prefix, count, seed):
    rng, out = random.Random(seed), []
    while len(out) < count:
        lay = _make(f'{prefix}{len(out)}', rng)
        if not problems(lay):
            out.append(lay)
    return tuple(out)


TRAIN, HELD_OUT = _pool('t', 8, 20261226), _pool('h', 4, 20270101)


def offset(k):
    """y offset (m) of training layout k in the terrain: +14, -14, +28, -28, ... (the benchmark layout is at 0)."""
    return SPACING * (k // 2 + 1) * (1 if k % 2 == 0 else -1)


def terrain_size(layouts=TRAIN):
    """(x, y) of the terrain. y grows by whole multiples of 2 * SPACING, so the benchmark shelves keep their cells."""
    return TERRAIN_X, TERRAIN_X + 2 * SPACING * ((len(layouts) + 1) // 2)


def terrain_shelves(benchmark, layouts=TRAIN):
    """All shelves of the training terrain in world coordinates: the benchmark's first, unchanged."""
    return [*benchmark, *((f'{lay.name}_{n}', x, y + offset(k), sx, sy, h) for k, lay in enumerate(layouts)
                          for n, x, y, sx, sy, h in lay.shelves)]


def named(name):
    return {lay.name: lay for lay in (*TRAIN, *HELD_OUT)}[name]


if __name__ == '__main__':
    for lay in (*TRAIN, *HELD_OUT):
        print(f'{lay.name}: {len(lay.shelves)} shelves, aisle y {lay.aisle_y:+.1f} width {2 * lay.aisle_h:.1f}, cross aisles at '
              f'{[lay.center[k][0] for k in (0, 1) if lay.center[k] != PARKED]}')
