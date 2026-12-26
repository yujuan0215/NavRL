"""'check' mode of run_rq1_train_layouts.py. LiDAR and scoring must see the same shelves in every layout, up to the benchmark's own
offset (the terrain is 0.1 m short on the +x and +y side of every shelf). Then check_final.check. Writes check_layouts.json."""
import json

import torch

FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')


def shelf_faces(env):
    """Per scene: for every LiDAR hit, the distance (m) by which it lies inside the scored shelf and the face it is on."""
    d = env.lidar.data
    hits = d.ray_hits_w - env.off[:, None]
    origin = d.pos_w - env.off
    near = (hits - origin[:, None]).norm(dim=-1) <= env.lidar_range
    out = {}
    for s in range(len(env.scene_off)):
        m = (env.scene == s)[:, None] & near
        p = hits[m]
        if not len(p):
            continue
        lo, hi = env.scene_lows[s][None, :, :2], env.scene_highs[s][None, :, :2]
        q = p[:, None, :2]
        k = torch.maximum(lo - q, q - hi).amax(-1).argmin(-1)                   # the shelf that was hit
        depth = torch.stack([p[:, 0] - lo[0, k, 0], hi[0, k, 0] - p[:, 0], p[:, 1] - lo[0, k, 1], hi[0, k, 1] - p[:, 1]], -1)
        face = depth.abs().argmin(-1)
        out[s] = torch.stack([depth.gather(-1, face[:, None])[:, 0], face.float(), depth.amin(-1)], -1).cpu()
    return out


def summary(rows):
    """rows: list of shelf_faces results of one scene -> hits, hits on no shelf ('stray'), median distance per face."""
    if not rows:
        return dict(hits=0, stray=0)
    v, face, low = torch.cat(rows).unbind(-1)
    return dict(hits=len(v), stray=int(((v.abs() > .16) | (low < -.06)).sum()),
                **{n: (round(float(v[face == i].median()), 3) if (face == i).sum() >= 50 else None) for i, n in enumerate(FACES)})


def check(args, config, scenario):
    import check_final
    import train_s1

    keep, build = {}, train_s1.build_env

    def build_env(*a, **k):
        keep['env'] = env = build(*a, **k)
        total = {}
        for _ in range(60):                    # new episodes: many start points in every scene
            env.reset_envs(torch.arange(env.num_envs, device=env.device))
            env.sim.step(render=False)
            env.lidar.update(env.dt, force_recompute=True)
            for s, r in shelf_faces(env).items():
                total.setdefault(s, []).append(r)
        names = ['benchmark', 'open', *(lay.name for lay in env.pool)]
        rep = {n: summary(total.get(s, [])) for s, n in enumerate(names)}
        ref, bad = rep['benchmark'], []
        for n, r in rep.items():
            if n == 'open':
                bad += ['open: LiDAR hits something'] * (r['hits'] > 0)
                continue
            if r['hits'] < 1000 or r['stray'] > .02 * r['hits']:
                bad.append(f'{n}: {r["hits"]} hits, {r["stray"]} not on a shelf')
            bad += [f'{n}: face {f} {r.get(f)} m, benchmark {ref.get(f)} m' for f in FACES
                    if r.get(f) is None or ref.get(f) is None or abs(r[f] - ref[f]) > .03]
        g = torch.tensor(env.group)
        out = dict(ok=not bad, problems=bad, faces=rep, groups=[int((g == k).sum()) for k in range(3)])
        (args.output_dir / 'check_layouts.json').write_text(json.dumps(out, indent=1))
        print('CHECK_LAYOUTS ' + json.dumps(out), flush=True)
        assert not bad, bad
        env.records = []
        return env
    train_s1.build_env = build_env
    check_final.check(args, config, scenario)
