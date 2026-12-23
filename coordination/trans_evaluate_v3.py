"""E3 held-out evaluation for Task 4 belief models (xinti 2026-12-23).

Reports, on the held-out test seeds:

1. Track level (identity-free; v3 only): ADE/FDE of every anonymous track's
   trajectory vs constant velocity / hold, by time since last seen; strictly
   paired with the Task 3 GRU on identical points; sigma coverage.
2. Identity level (belief per roster teammate; v1/v2/v3): ADE/FDE by time
   since last seen (visible, 0-1 s, 1-2 s, no track in the 2 s history);
   minADE_K over mixture components (K = 1, 3, 6); mixture NLL; coverage of
   the top component; baselines = static schedule prior, prior rolled to
   arrival, and oracle-association CV (optimistic reference only).
3. Intent: top-1, top-3, macro, station-only; majority and prior baselines.
4. Re-acquisition: identity-level current-position error around the moment a
   teammate comes back into view after >= 1 s unseen.
Every model comparison includes a seed-bootstrap 95% CI on identical points.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .gru_dataset import _split_for
from .trans_assoc import extrapolate_prior
from .trans_evaluate_v2 import _ade_fde, _boot_diff, _predict_v1
from .trans_train_v3 import predict as predict_v3, prepare_split, to_device

AGE_BINS = (("visible", None), ("unseen_0-1s", (1, 4)), ("unseen_1-2s", (5, 8)))


def _err(a, b):
    return np.linalg.norm(a - b, axis=-1)


def _identity_bins(t):
    P = t["peer_history"].shape[1]
    N, R = t["assoc"].shape
    rows = np.arange(N)[:, None]
    age = np.where(t["assoc"] >= 0, t["track_age"][rows, np.clip(t["assoc"], 0, None)], 99)
    out = {"visible": t["vis_mask"]}
    for name, rng in AGE_BINS[1:]:
        out[name] = t["inv_mask"] & ((age >= rng[0]) & (age <= rng[1]) & (t["assoc"] >= 0))[..., None]
    out["no_track_in_2s_history"] = t["inv_mask"] & (t["assoc"] < 0)[..., None]
    out["all_unseen"] = t["inv_mask"]
    return out


def _track_bins(t):
    m = t["track_mask"]
    age = t["track_age"]
    out = {"visible": m & t["track_label_visible"][..., None]}
    for name, rng in AGE_BINS[1:]:
        out[name] = m & ~t["track_label_visible"][..., None] & ((age >= rng[0]) & (age <= rng[1]))[..., None]
    return out


def _mixture_stats(p, t, ks=(1, 3, 6)):
    """minADE_K over identity mixture components, mixture NLL, top-component coverage."""
    P = p["track_traj"].shape[1]
    N, R, K = p["mode_logits"].shape
    lw_ptr = torch.from_numpy(p["pointer_logits"]).log_softmax(-1).numpy()
    lw_mode = lw_ptr[..., P:] + torch.from_numpy(p["mode_logits"]).log_softmax(-1).numpy()
    lw = np.concatenate([lw_ptr[..., :P], lw_mode], -1)                      # (N,R,C)
    mu = np.concatenate([np.broadcast_to(p["track_traj"][:, None, ..., :2], (N, R, P) + p["track_traj"].shape[2:3] + (2,)),
                         p["modes"][..., :2]], 2)                                  # (N,R,C,F,2)
    ls = np.concatenate([np.broadcast_to(p["track_log_std"][:, None], (N, R, P) + p["track_log_std"].shape[2:]),
                         p["mode_log_std"]], 2)
    y = t["future_pos"][:, :, None, :, :2]
    e = np.linalg.norm(mu - y, axis=-1)                                            # (N,R,C,F)
    order = np.argsort(-lw, axis=-1)
    z2 = (((y - mu) * np.exp(-ls)) ** 2).sum(-1)                                   # (N,R,C,F)
    logn = -0.5 * z2 - ls.sum(-1) - np.log(2 * np.pi)
    nll = -np.logaddexp.reduce(lw[..., None] + logn, axis=2)                       # (N,R,F)
    top = order[..., 0]
    z2_top = np.take_along_axis(z2, top[..., None, None], 2)[:, :, 0]
    res = {"nll": nll, "cov68": z2_top <= 2.279, "cov95": z2_top <= 5.991}
    for k in ks:
        sel = order[..., :k]
        ek = np.take_along_axis(e, sel[..., None], 2)                              # (N,R,k,F)
        best = ek.mean(-1).argmin(-1)
        res[f"minade_{k}"] = np.take_along_axis(ek, best[..., None, None], 2)[:, :, 0]
    return res


def _intent(logits, t, k):
    m = t["intent_mask"]; gt = t["intent_class"][m]
    if logits.ndim == 2:
        top1 = logits[m]; top3 = None
    else:
        l = logits[m]; top1 = l.argmax(-1); top3 = np.argsort(-l, -1)[:, :3]
    st = gt < k
    r = dict(top1=float((top1 == gt).mean()),
             macro=float(np.mean([(top1[gt == c] == c).mean() for c in np.unique(gt)])),
             station_only_top1=float((top1[st] == gt[st]).mean()))
    if top3 is not None:
        hit3 = (top3 == gt[:, None]).any(-1)
        r.update(top3=float(hit3.mean()), station_only_top3=float(hit3[st].mean()))
    return r


def _reacquisition(t, errs, offsets=range(-4, 9), min_unseen=4):
    """Mean current-position (first-step) error around re-acquisition events."""
    key = {}
    for i, (e, o, a) in enumerate(zip(t["_episode"], t["_observer"], t["_anchor_t"])):
        key.setdefault((e, int(o)), []).append((a, i))
    R = t["assoc"].shape[1]
    events = []
    for seq in key.values():
        seq.sort()
        idx = np.array([i for _, i in seq])
        for r in range(R):
            v = t["vis_mask"][idx, r, 0]
            lab = (t["vis_mask"] | t["inv_mask"])[idx, r, 0]
            run = 0
            for s in range(len(idx)):
                if v[s] and run >= min_unseen:
                    events.append((idx, s, r))
                run = run + 1 if (lab[s] and not v[s]) else 0
    out = {"events": len(events), "offset_s": [o * 0.25 for o in offsets], "curves": {}}
    for name, e in errs.items():
        curve = []
        for o in offsets:
            vals = [e[idx[s + o], r, 0] for idx, s, r in events
                    if 0 <= s + o < len(idx) and (t["vis_mask"] | t["inv_mask"])[idx[s + o], r, 0]]
            curve.append(float(np.mean(vals)) if vals else None)
        out["curves"][name] = curve
    return out


def _paired_gru(gru_root, gru_ckpt, t, track_preds, dev, dt):
    from .gru_inference import Task3InferenceAdapter
    g = {}
    for name in ("inputs", "labels", "masks", "metadata"):
        with np.load(Path(gru_root) / "test" / f"{name}.npz", allow_pickle=False) as f:
            g.update({k: f[k].copy() for k in f.files})
    ad = Task3InferenceAdapter(gru_ckpt, dev)
    gp = np.concatenate([ad.predict(g["input__peer_observation_raw"][s:s + 1024], g["input__peer_visible_mask"][s:s + 1024],
                                    g["input__peer_history_valid_mask"][s:s + 1024])["predicted_peer_positions"].cpu().numpy()
                         for s in range(0, len(g["meta__seed"]), 1024)])
    gm = (g["mask__future_peer_label_valid"] & g["input__peer_prediction_mask"][..., None]
          & g["meta__peer_identity_alignment_valid"][..., None])
    key = {(e, int(o), round(float(a), 3)): i for i, (e, o, a) in enumerate(zip(t["_episode"], t["_observer"], t["_anchor_t"]))}
    J, TR, IG, SG = [], [], [], []
    for i in np.flatnonzero(gm.any(-1).any(-1)):
        j = key.get((g["meta__episode_id"][i], int(g["meta__observer_index"][i]), round(float(g["meta__anchor_time_s"][i]), 3)))
        if j is None:
            continue
        obs = int(g["meta__observer_index"][i])
        for s in range(gp.shape[1]):
            u = int(g["meta__peer_roster_index"][i, s])
            if u < 0 or u == obs or not gm[i, s].any():
                continue
            r = u if u < obs else u - 1
            tj = int(t["assoc"][j, r])
            if tj < 0:
                continue
            J.append(j); TR.append(tj); IG.append(i); SG.append(s)
    J, TR, IG, SG = map(np.asarray, (J, TR, IG, SG))
    y = np.nan_to_num(g["label__future_peer_position"][IG, SG])
    m = gm[IG, SG]
    h = g["input__peer_observation_raw"][IG, SG]
    steps = dt * np.arange(1, gp.shape[2] + 1)
    meth = {"constant_velocity": h[:, -1, None, :3] + h[:, -1, None, 3:] * steps[None, :, None],
            "gru_task3": gp[IG, SG]}
    for n, tp in track_preds.items():
        meth[n] = tp[J, TR]
    errs = {n: _err(v, y) for n, v in meth.items()}
    seeds = t["_seed"][J]
    m3 = m[:, None]
    return {"points": int(m.sum()), "methods": {n: _ade_fde(e, m) for n, e in errs.items()},
            "vs_constant_velocity": {n: _boot_diff(e[:, None], errs["constant_velocity"][:, None], m3, seeds)
                                     for n, e in errs.items() if n != "constant_velocity"},
            "vs_gru_task3": {n: _boot_diff(e[:, None], errs["gru_task3"][:, None], m3, seeds)
                             for n, e in errs.items() if n != "gru_task3"}}


def evaluate(dataset_root, checkpoints, output_json, device="auto", env="all", gru_dataset=None, gru_checkpoint=None):
    out = Path(output_json).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    root = Path(dataset_root)
    cfg = json.loads((root / "split_config.json").read_text())
    dt = float(cfg["dt_s"])
    t = prepare_split(root, "test", env, dt)
    held = set(map(int, cfg["held_out_test_seeds"]))
    bad = [s for s in set(map(int, t["_seed"])) if s not in held or _split_for(s, cfg) != "test"]
    if bad:
        raise ValueError(f"non-held-out seeds in test split: {sorted(bad)}")
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    fp, k, F_ = t["future_pos"], t["station_pos"].shape[1], t["future_pos"].shape[2]
    seeds = t["_seed"]

    preds, v3 = {}, {}
    for c in checkpoints:
        name = Path(c).parent.name + "/" + Path(c).name
        fmt = torch.load(c, map_location="cpu", weights_only=False).get("format")
        if fmt == "task4-belief-transformer-v1":
            preds[name] = _predict_v1(c, t, dev)
        elif fmt == "task4-belief-transformer-v3":
            from .trans_model_v3 import load_task4_v3_checkpoint
            model, _ = load_task4_v3_checkpoint(c, dev)
            preds[name] = v3[name] = predict_v3(model, to_device(t, dev))
            pm = preds[name]
            P_ = pm["track_traj"].shape[1]
            top = pm["pointer_logits"].argmax(-1)                                  # (N,R)
            rr = np.arange(len(top))[:, None]
            tr_pick = pm["track_traj"][rr, np.clip(top, 0, P_ - 1)]
            mode_pick = np.take_along_axis(pm["modes"], pm["mode_logits"].argmax(-1)[..., None, None, None], 2)[:, :, 0]
            preds[name + "#map"] = dict(position=np.where((top < P_)[..., None, None], tr_pick, mode_pick),
                                        intent_logits=pm["intent_logits"])
        else:
            raise ValueError(f"unsupported checkpoint format {fmt!r}")

    # ---- identity level
    N, R = t["assoc"].shape
    rows = np.arange(N)[:, None]; sl = np.clip(t["assoc"], 0, None)
    p0, v0, a0 = t["track_last_pos"][rows, sl], t["track_last_vel"][rows, sl], t["track_age"][rows, sl]
    lead = (a0[..., None] + np.arange(1, F_ + 1)) * dt
    base = {"oracle_assoc_constant_velocity": p0[:, :, None] + v0[:, :, None] * lead[..., None],
            "schedule_prior_static": np.repeat(t["prior_pos"][:, :, None], F_, 2),
            "schedule_prior_rollout": extrapolate_prior(t["_raw_prior"], F_, dt)}
    id_err = {n: _err(v, fp) for n, v in {**base, **{n: p["position"] for n, p in preds.items()}}.items()}
    bins = _identity_bins(t)
    identity = {}
    for b, m in bins.items():
        identity[b] = {}
        for n, e in id_err.items():
            if n.startswith("oracle") and b in ("no_track_in_2s_history", "all_unseen"):
                continue
            r = _ade_fde(e, m)
            if r["points"]:
                r["per_horizon_ade"] = [float(e[..., h][m[..., h]].mean()) if m[..., h].any() else None for h in range(F_)]
            identity[b][n] = r
        ref = "schedule_prior_static" if b in ("no_track_in_2s_history", "all_unseen") else "oracle_assoc_constant_velocity"
        for n in preds:
            identity[b][n]["vs_" + ref] = _boot_diff(id_err[n], id_err[ref], m, seeds)
    for n, p in v3.items():
        ms = _mixture_stats(p, t)
        for b, m in bins.items():
            identity[b][n].update({f"minade_{kk}": float(ms[f"minade_{kk}"][m].mean()) for kk in (1, 3, 6)})
            identity[b][n].update(nll=float(ms["nll"][m].mean()), top_component_coverage68=float(ms["cov68"][m].mean()),
                                  top_component_coverage95=float(ms["cov95"][m].mean()))
            if b in ("no_track_in_2s_history", "all_unseen"):
                identity[b][n]["minade_6_vs_schedule_prior"] = _boot_diff(ms["minade_6"], id_err["schedule_prior_static"], m, seeds)

    # ---- track level (v3)
    track = {}
    if v3:
        tb = _track_bins(t)
        steps = np.arange(1, F_ + 1)
        tl = (t["track_age"][..., None] + steps) * dt
        tbase = {"constant_velocity": t["track_last_pos"][:, :, None] + t["track_last_vel"][:, :, None] * tl[..., None],
                 "hold_last_seen": np.repeat(t["track_last_pos"][:, :, None], F_, 2)}
        terr = {n: _err(v, t["track_target"]) for n, v in tbase.items()}
        for n, p in v3.items():
            terr[n] = _err(p["track_traj"], t["track_target"])
        for b, m in tb.items():
            track[b] = {n: _ade_fde(e, m) for n, e in terr.items()}
            for n, p in v3.items():
                track[b][n]["vs_constant_velocity"] = _boot_diff(terr[n], terr["constant_velocity"], m, seeds)
                z2 = (((t["track_target"][..., :2] - p["track_traj"][..., :2]) * np.exp(-p["track_log_std"])) ** 2).sum(-1)
                track[b][n].update(coverage68=float((z2[m] <= 2.279).mean()), coverage95=float((z2[m] <= 5.991).mean()))

    # ---- intent
    pr = t["_raw_prior"][..., 5]
    prior_cls = np.where(pr < 0, k + 1, np.rint(pr * max(1, k - 1))).astype(np.int64)
    gt = t["intent_class"][t["intent_mask"]]
    intent = {"majority_class": float(np.bincount(gt).max() / len(gt)), "schedule_prior": _intent(prior_cls, t, k)}
    for n, p in preds.items():
        intent[n] = _intent(p["intent_logits"], t, k)

    # ---- breakdown and re-acquisition
    groups = {"layout": np.where(t["layout_id"] == 1, "warehouse", "open"), "condition": t["_condition"], "strategy": t["_strategy"]}
    breakdown = {g: {str(v): {b: {n: _ade_fde(e, m & (gv == v)[:, None, None])["ade"] for n, e in id_err.items()
                                  if not (n.startswith("oracle") and b in ("no_track_in_2s_history", "all_unseen"))}
                              for b, m in bins.items()} for v in np.unique(gv)} for g, gv in groups.items()}
    reacq = _reacquisition(t, {n: e for n, e in id_err.items() if not n.startswith("oracle")})

    report = dict(dataset_root=str(root.resolve()), env=env, dt_s=dt, horizon=F_, test_windows=int(N),
                  held_out_seeds=sorted(set(map(int, seeds))), checkpoints=list(map(str, checkpoints)),
                  identity_bin_points={b: int(m.sum()) for b, m in bins.items()},
                  identity_level=identity, track_level=track, intent=intent, reacquisition=reacq, breakdown=breakdown,
                  notes=["oracle_assoc_constant_velocity uses the label to pick which anonymous track is which teammate: reference only",
                         "history is 2 s, so teammates unseen > 2 s fall into no_track_in_2s_history together with never-seen ones",
                         "CI: seed bootstrap of ADE(model) - ADE(reference) on identical points; negative = model better",
                         "coverage: fraction of xy errors inside the 68% / 95% Gaussian ellipse of the (top) component"])
    if gru_dataset and gru_checkpoint and v3:
        report["track_level_paired_with_gru"] = _paired_gru(gru_dataset, gru_checkpoint, t,
                                                            {n: p["track_traj"] for n, p in v3.items()}, dev, dt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--env", choices=("open", "warehouse", "all"), default="all")
    ap.add_argument("--gru-dataset")
    ap.add_argument("--gru-checkpoint")
    a = ap.parse_args(argv)
    evaluate(a.dataset, a.checkpoint, a.output_json, a.device, a.env, a.gru_dataset, a.gru_checkpoint)
    print("wrote", a.output_json)


if __name__ == "__main__":
    main()
