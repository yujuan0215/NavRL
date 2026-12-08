"""Conflict Precision/Recall with job-station geometry ground truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from allocation import scene
from cpu_sim import run_episode
from world_model import HORIZON, HIST, history_features, load_checkpoint, predict_absolute


def nearest_job(point: np.ndarray, jobs_xy: np.ndarray) -> tuple[int, float]:
    d = np.linalg.norm(jobs_xy - point[None, :], axis=1)
    k = int(d.argmin())
    return k, float(d[k])


def station_conflict(traj: np.ndarray, job_xy: np.ndarray, radius: float) -> bool:
    """True if any future point or terminal is near the station."""
    if len(traj) == 0:
        return False
    d = np.linalg.norm(traj - job_xy[None, :], axis=1)
    return bool(d.min() < radius or d[-1] < radius)


def evaluate_conflict_pr(
    model,
    device,
    seeds: range,
    methods: list[str],
    conditions: list[str],
    radius: float = 1.0,
) -> dict:
    """
    For each ego with a current target, ask whether the peer's future path
    will approach that station. Compare predicted vs actual peer futures.
    """
    tp = fp = fn = tn = 0
    same_job_tp = same_job_fp = same_job_fn = 0
    samples = 0

    for seed in seeds:
        for method in methods:
            for condition in conditions:
                ep = run_episode(seed, method, condition, record_trace=True)
                trace = ep["trace"]
                jobs = ep["jobs"]
                jobs_xy = np.array([j["position"] for j in jobs], float)
                if len(trace) < HIST + HORIZON + 2:
                    continue
                n = len(trace[0]["positions"])
                times = np.array([row["t"] for row in trace], float)
                pos = np.array([row["positions"] for row in trace], float)
                targets = [row["targets"] for row in trace]

                for t0 in range(HIST - 1, len(trace) - HORIZON - 1, 2):
                    for ego in range(n):
                        ego_target = targets[t0][ego]
                        if ego_target is None:
                            continue
                        job_xy = jobs_xy[ego_target]
                        for peer in range(n):
                            if peer == ego:
                                continue
                            peer_xy = pos[:, peer, :2]
                            gt_fut = peer_xy[t0 + 1 : t0 + 1 + HORIZON]
                            if len(gt_fut) < HORIZON:
                                continue
                            hist_pos = peer_xy[t0 - HIST + 1 : t0 + 1]
                            hist_t = times[t0 - HIST + 1 : t0 + 1]
                            if len(hist_pos) < 2:
                                continue
                            pred_fut = predict_absolute(model, hist_pos, hist_t, device)

                            gt_c = station_conflict(gt_fut, job_xy, radius)
                            pred_c = station_conflict(pred_fut, job_xy, radius)
                            samples += 1
                            if pred_c and gt_c:
                                tp += 1
                            elif pred_c and not gt_c:
                                fp += 1
                            elif (not pred_c) and gt_c:
                                fn += 1
                            else:
                                tn += 1

                            # Terminal nearest-job agreement for same-station intent
                            pk, pd = nearest_job(pred_fut[-1], jobs_xy)
                            gk, gd = nearest_job(gt_fut[-1], jobs_xy)
                            pred_same = pk == ego_target and pd < radius
                            gt_same = gk == ego_target and gd < radius
                            if pred_same and gt_same:
                                same_job_tp += 1
                            elif pred_same and not gt_same:
                                same_job_fp += 1
                            elif (not pred_same) and gt_same:
                                same_job_fn += 1

    def pr(tp_, fp_, fn_):
        prec = tp_ / max(1, tp_ + fp_)
        rec = tp_ / max(1, tp_ + fn_)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        return dict(precision=prec, recall=rec, f1=f1, tp=tp_, fp=fp_, fn=fn_)

    return dict(
        radius=radius,
        horizon=HORIZON,
        samples=samples,
        approach_station=pr(tp, fp, fn) | dict(tn=tn),
        terminal_same_job_as_ego_target=pr(same_job_tp, same_job_fp, same_job_fn),
        definition={
            "approach_station": "peer future path within radius of ego current target station",
            "terminal_same_job": "peer future terminal nearest job equals ego target and within radius",
        },
        seeds=list(seeds),
        methods=methods,
        conditions=conditions,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=12000)
    p.add_argument("--seed-count", type=int, default=10)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device)
    report = evaluate_conflict_pr(
        model,
        device,
        range(args.seed_start, args.seed_start + args.seed_count),
        methods=["trajectory"],
        conditions=["normal", "dynamic"],
        radius=args.radius,
    )
    report["model_meta"] = {k: meta.get(k) for k in ("final_val_ade", "final_val_fde", "hidden", "horizon") if k in meta}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
