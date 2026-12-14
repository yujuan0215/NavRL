"""Oracle baseline for S1-h240: space-time reachability on the TRUE box motion (upper-bound reference, not a policy).

  ~/miniforge3/bin/python oracle_s1.py [--out runs/oracle_s1/oracle.json]     (host, CUDA; no Isaac)

At h240 the boxes span the whole flight height (collision band -0.2..2.6 m vs bounds 0.35..2.2 m), so the problem
is planar. The oracle knows every box's future position (phase and frequency of the episode seed, drawn with the
shared WarehouseEnv.set_scenario rule on a CUDA generator: checked equal to Isaac's logged box positions to 2e-6 m),
moves a point at horizontal speed <= vmax from B01 (-6.5, 0) and may wait anywhere. Safety exactly as s1_env.safety
in the plane: shelves padded by `pad`, boxes (0.44 m footprint) padded by `pad`, bounds |x| < 7.8, |y| < 5.5; a
cell must be free at every physics tick (62 Hz) of a planning step at both ends of the move. Success: reaching the
0.4 m sphere around S01 (6.5, 0) within the 25.806 s limit. Planning step 12 ticks (0.194 s); grid = the step length
/ 4 (0.058 m at 1.2 m/s, 0.048 m at 1.0 m/s), so a straight move covers exactly vmax and the reachable moves are the
grid points inside the vmax disk.
Discretisation makes it slightly optimistic between ticks and slightly pessimistic on the grid; the reported
arrival is the earliest planning step at which the goal sphere is reachable.

Settings: (1.2 m/s, 0.20 m) -- the shared padding, about the speed the Lee controller reaches at the 1.30 m/s
command; (1.0 m/s, 0.30 m) -- slower and with a wider margin. Also the static-only time (no boxes) at each speed.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

DT = 1 / 62
TICKS = 1600                                  # 25.806 s
SUB = 12                                      # physics ticks per planning step
CELLS_PER_STEP = 4
START, GOAL, TOL = (-6.5, 0.0), (6.5, 0.0), 0.4
BOUNDS = (7.8, 5.5)
SHELF_X, SHELF_Y, SHELF_HALF = (-4.0, 0.0, 4.0), (-3.9, -1.3, 1.3, 3.9), (1.2, 0.5)
BOX_HALF = 0.22
CENTER = [[-2, 0], [2, 0], [0, .1], [-2, 3], [2, 3]]
AMP = [[0, 3.1], [0, 3.1], [4.5, 0], [0, .7], [0, .7]]
FREQ = [.7, .85, .45, .6, .75]
SEED_SETS = {'shared12': list(range(10000, 10012)), 'heldout200': list(range(20000, 20200))}
SETTINGS = ((1.2, 0.20), (1.0, 0.30))


def draw(seed, dev):
    """WarehouseEnv.set_scenario (shared, 384d6bc): phase U(0, 2pi), frequency * U(0.8, 1.2), CUDA generator."""
    g = torch.Generator(device=dev).manual_seed(seed)
    ph = torch.rand(5, generator=g, device=dev) * 2 * math.pi
    fr = torch.tensor(FREQ, device=dev) * (.8 + .4 * torch.rand(5, generator=g, device=dev))
    return ph.double(), fr.double()


class Oracle:
    def __init__(self, vmax, pad, dev='cuda', boxes=True):
        self.dev, self.pad, self.boxes = dev, pad, boxes
        step = vmax * SUB * DT
        self.res = RES = step / CELLS_PER_STEP
        f = dict(device=dev, dtype=torch.float64)
        xs = torch.arange(-BOUNDS[0] + RES, BOUNDS[0], RES, **f)
        ys = torch.arange(-BOUNDS[1] + RES, BOUNDS[1], RES, **f)
        self.X, self.Y = torch.meshgrid(xs, ys, indexing='ij')
        free = torch.ones_like(self.X, dtype=torch.bool)
        for sx in SHELF_X:
            for sy in SHELF_Y:
                free &= ~(((self.X - sx).abs() < SHELF_HALF[0] + pad) & ((self.Y - sy).abs() < SHELF_HALF[1] + pad))
        self.static_free = free
        self.C, self.A = torch.tensor(CENTER, **f), torch.tensor(AMP, **f)
        k = CELLS_PER_STEP
        self.offs = [(i, j) for i in range(-k, k + 1) for j in range(-k, k + 1) if math.hypot(i, j) * RES <= step + 1e-9]
        self.goal = ((self.X - GOAL[0]) ** 2 + (self.Y - GOAL[1]) ** 2).sqrt() < TOL
        self.start = (int(torch.argmin((xs - START[0]).abs())), int(torch.argmin((ys - START[1]).abs())))

    def box_free(self, ph, fr, t):
        P = self.C + self.A * (ph + fr * t).sin()[:, None]
        occ = torch.zeros_like(self.static_free)
        for b in range(len(P)):
            occ |= ((self.X - P[b, 0]).abs() < BOX_HALF + self.pad) & ((self.Y - P[b, 1]).abs() < BOX_HALF + self.pad)
        return ~occ

    def dilate(self, m):
        out = torch.zeros_like(m)
        H, W = m.shape
        for i, j in self.offs:          # shift without wrap-around
            out[max(i, 0):H + min(i, 0), max(j, 0):W + min(j, 0)] |= m[max(-i, 0):H - max(i, 0), max(-j, 0):W - max(j, 0)]
        return out

    def solve(self, seed):
        """Earliest arrival time (s), or None if the goal is not reachable within the time limit."""
        ph, fr = draw(seed, self.dev)
        reach = torch.zeros_like(self.static_free)
        reach[self.start] = True
        for s in range(TICKS // SUB):
            free = self.static_free.clone()
            if self.boxes:
                for q in range(SUB + 1):
                    free &= self.box_free(ph, fr, (s * SUB + q) * DT)
            reach = self.dilate(reach & free) & free
            if (reach & self.goal).any():
                return (s + 1) * SUB * DT
            if not reach.any():
                return None
        return None


def summary(times):
    ok = sorted(t for t in times if t is not None)
    q = lambda p: ok[min(len(ok) - 1, int(p * len(ok)))] if ok else None
    return dict(n=len(times), success=len(ok) / len(times), arrival_mean_s=sum(ok) / len(ok) if ok else None,
                arrival_median_s=q(.5), arrival_min_s=ok[0] if ok else None, arrival_max_s=ok[-1] if ok else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'runs/oracle_s1/oracle.json')
    a = p.parse_args()
    t0 = time.time()
    result = dict(description=__doc__.split('\n\n')[1].replace('\n', ' '), cells_per_step=CELLS_PER_STEP, planning_step_ticks=SUB,
                  time_limit_s=TICKS * DT, settings={})
    for vmax, pad in SETTINGS:
        oracle = Oracle(vmax, pad)
        static = Oracle(vmax, pad, boxes=False).solve(0)
        per = {name: {s: oracle.solve(s) for s in seeds} for name, seeds in SEED_SETS.items()}
        key = f'v{vmax}_pad{pad}'
        result['settings'][key] = dict(vmax=vmax, pad=pad, grid_m=oracle.res, static_only_arrival_s=static,
                                       **{name: summary(list(v.values())) for name, v in per.items()},
                                       per_seed={name: {str(s): t for s, t in v.items()} for name, v in per.items()})
        print(key, json.dumps({k: v for k, v in result['settings'][key].items() if k != 'per_seed'}), flush=True)
    result['wall_s'] = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
