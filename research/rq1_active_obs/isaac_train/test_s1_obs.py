"""Host-side tests of s1_obs.py against the shared benchmark functions (no Isaac Sim needed).

  ~/miniforge3/bin/python test_s1_obs.py --shared <feat/shared-benchmark 384d6bc worktree> [--out result.json]

1. box_hits == sensor.box_distances for 0.44 m cubes (per env, random rays / boxes)
2. visible_surfaces_batched == sensor.visible_surfaces env by env (cubes, 1.2 m and 2.4 m boxes)
3. pack_observation (no dims) == rq1_adapter.pack_shared_observation (the 3D-B adapter layout); dims / 2.4 appended
4. no_look_filter keeps exactly the slots within +-80 deg of the goal direction, re-ranked to the front
5. segment_enters_sphere == mission._inside_interval is not None (random segments around the goal)
6. motion_state_batched == layout.motion_state env by env
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shared', type=Path, required=True)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    sys.path[:0] = [str(args.shared / 'benchmark'), str(HERE), str(HERE.parent / 'isaac_bridge')]
    import sensor
    from mission import _inside_interval
    import rq1_adapter
    import s1_obs

    g = torch.Generator().manual_seed(0)
    rnd = lambda *s: torch.rand(*s, generator=g)
    res = {}
    N, K = 64, 5
    _, dirs = sensor.pattern(type('S', (), dict(horizontal=(-80, 80, 10), vertical=(-10, 0, 10, 20)))(), 'cpu')
    R = len(dirs)
    yaw = rnd(N) * 2 * math.pi - math.pi
    q = torch.stack([(yaw / 2).cos(), torch.zeros(N), torch.zeros(N), (yaw / 2).sin()], -1)
    rays = sensor.rotate_yaw(dirs[None].expand(N, -1, -1), q)
    origins = torch.stack([rnd(N) * 12 - 6, rnd(N) * 4 - 2, 0.5 + rnd(N) * 1.5], -1)
    centers = origins[:, None] + torch.stack([rnd(N, K) * 6 - 3, rnd(N, K) * 6 - 3, rnd(N, K) * 1.2 - 0.6], -1)
    velocity = rnd(N, K, 3) * 2 - 1
    static = torch.where(rnd(N, R) < 0.5, rnd(N, R) * 5, torch.full((N, R), torch.inf))

    cube = torch.full((K, 3), 0.44)
    mine = s1_obs.box_hits(origins, rays, centers, cube)
    ref = torch.stack([sensor.box_distances(origins[i:i + 1], rays[i:i + 1], centers[i], 0.44)[0] for i in range(N)])
    res['box_hits_vs_box_distances'] = dict(max_abs=float(torch.nan_to_num((mine - ref).abs(), posinf=0).max()),
                                            inf_pattern_equal=bool((mine.isinf() == ref.isinf()).all()),
                                            n_finite=int(mine.isfinite().sum()))
    assert res['box_hits_vs_box_distances']['inf_pattern_equal'] and res['box_hits_vs_box_distances']['max_abs'] < 1e-5

    worst, n_valid = {}, {}
    for h in (0.44, 1.2, 2.4):
        dims = torch.tensor([[0.44, 0.44, h]] * K)
        d = s1_obs.box_hits(origins, rays, centers, dims)
        out = s1_obs.visible_surfaces_batched(origins, static, d, centers, velocity, dims, 4.0, 5)
        w = 0.0
        for i in range(N):
            r = sensor.visible_surfaces(origins[i:i + 1], static[i:i + 1], d[i:i + 1], centers[i], velocity[i],
                                        dims, 4.0, 'opaque', 5)
            for a, b in zip(out, r):
                w = max(w, float((a[i:i + 1].float() - b.float()).abs().max()))
        worst[str(h)], n_valid[str(h)] = w, int(out[3].sum())
        assert w == 0.0, (h, w)
    res['visible_surfaces_batched_vs_shared'] = dict(max_abs=worst, n_valid_slots=n_valid)

    dims = torch.tensor([[0.44, 0.44, 1.2]] * K)
    d = s1_obs.box_hits(origins, rays, centers, dims)
    depth, hit, rows, valid = s1_obs.visible_surfaces_batched(origins, static, d, centers, velocity, dims, 4.0, 5)
    ego = torch.cat([origins, q, rnd(N, 3) * 2 - 1, torch.zeros(N, 3)], -1)
    goal = torch.tensor([6.5, 0.0, 1.2])
    packet = dict(ego=ego, depth=depth.reshape(N, 17, 4), dynamic=rows, dynamic_valid=valid)
    obs = s1_obs.pack_observation(packet, goal, rq1_adapter.VMAX, rq1_adapter.VZMAX)
    assert obs.shape == (N, s1_obs.obs_dim(R)) == (N, 133)
    diff = 0.0
    for i in range(N):
        one = {k: v[i] for k, v in packet.items()}
        ref, _ = rq1_adapter.pack_shared_observation(one, goal)
        head = obs[i, :10 + R]
        slots = obs[i, 10 + R:].reshape(5, 11)
        diff = max(diff, float((head - ref[:10 + R]).abs().max()),
                   float((slots[:, :8] - ref[10 + R:].reshape(5, 8)).abs().max()))
    dims_ok = bool(torch.allclose(obs[:, 10 + R:].reshape(N, 5, 11)[..., 8:],
                                  valid[..., None] * rows[..., 6:9] / 2.4))
    res['pack_vs_3dB_adapter'] = dict(max_abs=diff, dims_field_ok=dims_ok, obs_dim=obs.shape[1])
    assert diff < 1e-6 and dims_ok

    nl_rows, nl_valid = s1_obs.no_look_filter(rows, valid, goal - origins)
    fwd = torch.atan2(goal[1] - origins[:, 1], goal[0] - origins[:, 0])
    bearing = torch.atan2(rows[..., 1], rows[..., 0])
    keep = valid & (s1_obs.wrap(bearing - fwd[:, None]).abs() <= math.radians(80))
    ok = True
    for i in range(N):
        expect = rows[i][keep[i]]
        ok &= bool(nl_valid[i, :len(expect)].all() and not nl_valid[i, len(expect):].any()
                   and torch.equal(nl_rows[i, :len(expect)], expect) and not nl_rows[i, len(expect):].any())
    res['no_look_filter'] = dict(ok=ok, kept=int(keep.sum()), visible=int(valid.sum()))
    assert ok

    M = 20000
    center = torch.tensor([6.5, 0.0, 1.2])
    prev = center + (rnd(M, 3) * 2 - 1) * 0.8
    pos = prev + (rnd(M, 3) * 2 - 1) * torch.where(rnd(M, 1) < 0.1, 0.0, 0.3)
    mine = s1_obs.segment_enters_sphere(prev, pos, center, 0.4)
    ref = torch.tensor([_inside_interval(a.tolist(), b.tolist(), center.tolist(), 0.4) is not None
                        for a, b in zip(prev, pos)])
    res['segment_enters_sphere_vs_mission'] = dict(mismatches=int((mine != ref).sum()), n=M, n_inside=int(ref.sum()))
    assert int((mine != ref).sum()) == 0

    from layout import motion_state
    center = torch.tensor([[-2, 0, 1.2], [2, 0, 1.2], [0, 0.1, 1.2], [-2, 3, 1.2], [2, 3, 1.2]])
    amp = torch.tensor([[0, 3.1, 0.1], [0, 3.1, 0.1], [4.5, 0, 0.1], [0, 0.7, 0.1], [0, 0.7, 0.1]])
    phase, freq, t = rnd(N, K) * 6.3, rnd(N, K) + 0.3, rnd(N, 1) * 25
    bp, bv = s1_obs.motion_state_batched(center, amp, phase, freq, t)
    w = 0.0
    for i in range(N):
        rp, rv = motion_state(center, amp, phase[i], freq[i], float(t[i]))
        w = max(w, float((bp[i] - rp).abs().max()), float((bv[i] - rv).abs().max()))
    res['motion_state_batched_vs_layout'] = dict(max_abs=w)
    assert w < 1e-5

    print(json.dumps(res, indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + '\n')


if __name__ == '__main__':
    main()
