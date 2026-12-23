"""Held-out evaluation for Task 4 belief models, with honest baselines (xinti 2026-12-23).

Adds what ``trans_evaluate.py`` (unchanged) lacked:
* peer categories: visible / occluded with a stale track / never tracked;
* motion baselines: oracle-association constant velocity and hold (they use
  the label only to decide *which* anonymous track is which teammate, so they
  are an optimistic reference), static schedule prior, and prior rolled to its
  arrival time;
* intent: top-1, macro (per-class mean), station-only accuracy, majority class
  and schedule-prior baselines;
* breakdowns by layout / condition / strategy, per-horizon error, per-seed
  errors with a seed-bootstrap 95% CI of the difference to the reference;
* optional strictly paired comparison with the Task 3 GRU on identical
  (episode, observer, anchor, teammate, step) points.
Both v1 and v2 checkpoints are accepted; the format field decides.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .gru_dataset import _split_for
from .trans_assoc import extrapolate_prior
from .trans_train_v2 import predict as predict_v2, prepare_split, to_device

CATS = ("visible", "occluded_stale_track", "never_tracked")


def _masks(t):
    matched = (t["assoc"] >= 0)[..., None]
    return {"visible": t["vis_mask"], "occluded_stale_track": t["inv_mask"] & matched,
            "never_tracked": t["inv_mask"] & ~matched}


def _err(pred, fp):
    return np.linalg.norm(pred - fp, axis=-1)


def _ade_fde(e, m):
    if not m.any():
        return dict(ade=None, fde=None, points=0)
    fm = m[..., -1]
    return dict(ade=float(e[m].mean()), fde=float(e[..., -1][fm].mean()) if fm.any() else None, points=int(m.sum()))


def _per_seed(e, m, seeds):
    out = {}
    for s in np.unique(seeds):
        sm = m & (seeds == s)[:, None, None]
        if sm.any():
            out[int(s)] = (float(e[sm].sum()), int(sm.sum()))
    return out


def _boot_diff(ea, eb, m, seeds, n=2000, rng=0):
    """Seed-bootstrap CI of ADE(a) - ADE(b) on identical points."""
    pa, pb = _per_seed(ea, m, seeds), _per_seed(eb, m, seeds)
    keys = sorted(set(pa) & set(pb))
    if not keys:
        return None
    sa = np.array([pa[k][0] for k in keys]); sb = np.array([pb[k][0] for k in keys]); c = np.array([pa[k][1] for k in keys])
    g = np.random.default_rng(rng)
    idx = g.integers(0, len(keys), size=(n, len(keys)))
    d = sa[idx].sum(1) / c[idx].sum(1) - sb[idx].sum(1) / c[idx].sum(1)
    return dict(diff=float(sa.sum() / c.sum() - sb.sum() / c.sum()), ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                seeds_better=int(((sa / c) < (sb / c)).sum()), seeds=len(keys))


def _predict_v1(path, t_np, dev):
    from .trans_model import load_task4_checkpoint
    model, _ = load_task4_checkpoint(path, dev)
    pos, logits = [], []
    n = len(t_np["ego_history"])
    with torch.no_grad():
        for s in range(0, n, 1024):
            g = lambda k: torch.from_numpy(np.ascontiguousarray(t_np[k][s:s + 1024])).to(dev)
            o = model(g("ego_history"), g("ego_valid"), g("peer_history"), g("peer_valid"), g("peer_visible"),
                      g("station_pos"), g("station_done"), g("schedule_prior"), layout_id=g("layout_id"))
            pos.append(t_np["prior_pos"][s:s + 1024, :, None, :] + o["position_delta"].cpu().numpy())
            logits.append(o["intent_logits"].cpu().numpy())
    return dict(position=np.concatenate(pos), intent_logits=np.concatenate(logits))


def _predict(path, t_np, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") == "task4-belief-transformer-v1":
        return _predict_v1(path, t_np, dev)
    from .trans_model_v2 import load_task4_v2_checkpoint
    model, _ = load_task4_v2_checkpoint(path, dev)
    return predict_v2(model, to_device(t_np, dev))


def _intent(logits_or_pred, t, k):
    m = t["intent_mask"]; gt = t["intent_class"][m]
    pred = logits_or_pred[m] if logits_or_pred.ndim == 2 else logits_or_pred.argmax(-1)[m]
    classes = np.unique(gt)
    st = gt < k
    return dict(top1=float((pred == gt).mean()),
                macro=float(np.mean([(pred[gt == c] == c).mean() for c in classes])),
                station_only=float((pred[st] == gt[st]).mean()) if st.any() else None,
                samples=int(m.sum()))


def _paired_gru(gru_root, gru_ckpt, t, preds, dev, dt):
    from .gru_inference import Task3InferenceAdapter
    g = {}
    for name in ("inputs", "labels", "masks", "metadata"):
        with np.load(Path(gru_root) / "test" / f"{name}.npz", allow_pickle=False) as f:
            g.update({k: f[k].copy() for k in f.files})
    adapter = Task3InferenceAdapter(gru_ckpt, dev)
    gp = []
    for s in range(0, len(g["meta__seed"]), 1024):
        r = adapter.predict(g["input__peer_observation_raw"][s:s + 1024], g["input__peer_visible_mask"][s:s + 1024],
                            g["input__peer_history_valid_mask"][s:s + 1024])
        gp.append(r["predicted_peer_positions"].cpu().numpy())
    gp = np.concatenate(gp)
    gmask = (g["mask__future_peer_label_valid"] & g["input__peer_prediction_mask"][..., None]
             & g["meta__peer_identity_alignment_valid"][..., None])
    key = {(e, int(o), round(float(a), 3)): i for i, (e, o, a) in enumerate(zip(t["_episode"], t["_observer"], t["_anchor_t"]))}
    rows_t, rows_r, rows_g, rows_s = [], [], [], []
    for i in np.flatnonzero(gmask.any(-1).any(-1)):
        j = key.get((g["meta__episode_id"][i], int(g["meta__observer_index"][i]), round(float(g["meta__anchor_time_s"][i]), 3)))
        if j is None:
            continue
        obs = int(g["meta__observer_index"][i])
        for s in range(gp.shape[1]):
            u = int(g["meta__peer_roster_index"][i, s])
            if u < 0 or u == obs or not gmask[i, s].any():
                continue
            rows_t.append(j); rows_r.append(u if u < obs else u - 1); rows_g.append(i); rows_s.append(s)
    if not rows_t:
        return {"error": "no paired points"}
    jt, jr, ig, sg = map(np.asarray, (rows_t, rows_r, rows_g, rows_s))
    fp_t = t["future_pos"][jt, jr]; fp_g = np.nan_to_num(g["label__future_peer_position"][ig, sg])
    m = gmask[ig, sg] & (t["vis_mask"] | t["inv_mask"])[jt, jr]
    label_gap = float(np.abs(fp_t - fp_g)[m].max())
    hist = g["input__peer_observation_raw"][ig, sg]
    steps = dt * np.arange(1, gp.shape[2] + 1)
    cv = hist[:, -1, None, :3] + hist[:, -1, None, 3:] * steps[None, :, None]
    methods = {"constant_velocity": cv, "current_position": np.repeat(hist[:, -1, None, :3], len(steps), 1),
               "gru": gp[ig, sg]}
    for name, p in preds.items():
        methods[name] = p["position"][jt, jr]
    errs = {k: _err(v, fp_g) for k, v in methods.items()}
    seeds = t["_seed"][jt]
    m3 = m[:, None, :]
    res = {"points": int(m.sum()), "label_max_abs_gap_m": label_gap,
           "methods": {k: _ade_fde(e, m) for k, e in errs.items()},
           "vs_constant_velocity": {k: _boot_diff(e[:, None], errs["constant_velocity"][:, None], m3, seeds)
                                    for k, e in errs.items() if k != "constant_velocity"},
           "vs_gru": {k: _boot_diff(e[:, None], errs["gru"][:, None], m3, seeds) for k, e in errs.items() if k != "gru"}}
    return res


def evaluate(dataset_root, checkpoints, output_json, device="auto", env="all", gru_dataset=None, gru_checkpoint=None):
    out = Path(output_json).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    root = Path(dataset_root)
    split_cfg = json.loads((root / "split_config.json").read_text())
    dt = float(split_cfg["dt_s"])
    t = prepare_split(root, "test", env, dt)
    seeds = t["_seed"]
    held = set(map(int, split_cfg["held_out_test_seeds"]))
    bad = [s for s in set(map(int, seeds)) if s not in held or _split_for(s, split_cfg) != "test"]
    if bad:
        raise ValueError(f"non-held-out seeds in test split: {sorted(bad)}")
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    fp, k, F_ = t["future_pos"], t["station_pos"].shape[1], t["future_pos"].shape[2]
    cats = _masks(t)

    N, R = t["assoc"].shape
    rows = np.arange(N)[:, None].repeat(R, 1); sl = np.clip(t["assoc"], 0, None)
    p0, v0, a0 = t["track_last_pos"][rows, sl], t["track_last_vel"][rows, sl], t["track_age"][rows, sl]
    lead = (a0[..., None] + np.arange(1, F_ + 1)) * dt
    base = {"oracle_assoc_constant_velocity": p0[:, :, None] + v0[:, :, None] * lead[..., None],
            "oracle_assoc_hold": np.repeat(p0[:, :, None], F_, 2),
            "schedule_prior_static": np.repeat(t["prior_pos"][:, :, None], F_, 2),
            "schedule_prior_rollout": extrapolate_prior(t["_raw_prior"], F_, dt)}
    preds = {Path(c).parent.name + "/" + Path(c).name: _predict(c, t, dev) for c in checkpoints}
    allp = {**base, **{n: p["position"] for n, p in preds.items()}}
    errs = {n: _err(p, fp) for n, p in allp.items()}

    motion = {}
    for c, m in cats.items():
        motion[c] = {}
        for n, e in errs.items():
            if n.startswith("oracle_assoc") and c == "never_tracked":
                continue
            r = _ade_fde(e, m)
            r["per_horizon_ade"] = [float(e[..., h][m[..., h]].mean()) if m[..., h].any() else None for h in range(F_)]
            motion[c][n] = r
        ref = "schedule_prior_static" if c == "never_tracked" else "oracle_assoc_constant_velocity"
        for n in preds:
            motion[c][n]["vs_" + ref] = _boot_diff(errs[n], errs[ref], m, seeds)
    combined = {n: _ade_fde(errs[n], t["vis_mask"] | t["inv_mask"]) for n in list(base)[2:] + list(preds)}

    breakdown = {}
    groups = {"layout": np.where(t["layout_id"] == 1, "warehouse", "open"), "condition": t["_condition"], "strategy": t["_strategy"]}
    for gname, gv in groups.items():
        breakdown[gname] = {}
        for val in np.unique(gv):
            sel = (gv == val)[:, None, None]
            breakdown[gname][str(val)] = {c: {n: _ade_fde(errs[n], m & sel)["ade"] for n in allp
                                              if not (n.startswith("oracle_assoc") and c == "never_tracked")}
                                          for c, m in cats.items()}

    pr = t["_raw_prior"][..., 5]
    prior_cls = np.where(pr < 0, k + 1, np.rint(pr * max(1, k - 1))).astype(np.int64)
    gt = t["intent_class"][t["intent_mask"]]
    intent = {"majority_class": dict(top1=float(np.bincount(gt).max() / len(gt)), cls=int(np.bincount(gt).argmax())),
              "schedule_prior": _intent(prior_cls, t, k)}
    for n, p in preds.items():
        intent[n] = _intent(p["intent_logits"], t, k)

    report = dict(dataset_root=str(root.resolve()), env=env, dt_s=dt, horizon=F_, test_windows=int(N),
                  held_out_seeds=sorted(set(map(int, seeds))),
                  missing_configured_held_out_seeds=sorted(held - set(map(int, seeds))),
                  checkpoints=list(map(str, checkpoints)),
                  category_points={c: int(m.sum()) for c, m in cats.items()},
                  motion=motion, combined_all_labelled=combined, intent=intent, breakdown=breakdown,
                  notes=["oracle_assoc_* use the future label only to pick which anonymous track is which teammate: optimistic reference, not a deployable method",
                         "CI = seed bootstrap of ADE difference (model - reference) on identical points; negative means model better"])
    if gru_dataset and gru_checkpoint:
        report["paired_with_gru"] = _paired_gru(gru_dataset, gru_checkpoint, t, preds, dev, dt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--checkpoint", action="append", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    p.add_argument("--gru-dataset")
    p.add_argument("--gru-checkpoint")
    a = p.parse_args(argv)
    r = evaluate(a.dataset, a.checkpoint, a.output_json, a.device, a.env, a.gru_dataset, a.gru_checkpoint)
    print(json.dumps({"category_points": r["category_points"], "combined": r["combined_all_labelled"], "intent": r["intent"],
                      "paired": (r.get("paired_with_gru") or {}).get("methods")}, indent=2))


if __name__ == "__main__":
    main()
