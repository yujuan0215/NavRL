"""MVP pipeline per plan: collect -> train World Model -> compare four methods."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cpu_sim import run_episode
from dataset import collect_from_cpu, collect_from_isaac_dir, save_arrays
from world_model import ade_fde, load_checkpoint
from wm_policy import WorldModelAllocator


ROOT = Path(__file__).resolve().parents[1]


def train_inline(data_path: Path, out: Path, epochs: int, device: str):
    import train as train_mod

    sys.argv = [
        "train.py",
        "--data",
        str(data_path),
        "--out",
        str(out),
        "--epochs",
        str(epochs),
        "--device",
        device,
    ]
    train_mod.main()


def eval_prediction_on_holdout(model, samples, device, out: Path):
    if not samples:
        return {}
    ades, fdes = [], []
    rng = np.random.default_rng(1)
    take = (
        samples
        if len(samples) <= 2000
        else [samples[i] for i in rng.choice(len(samples), 2000, replace=False)]
    )
    model.eval()
    with torch.no_grad():
        for x, y in take:
            pred = model(torch.tensor(x[None], device=device)).cpu().numpy()[0]
            a, f = ade_fde(pred, y)
            ades.append(a)
            fdes.append(f)
    metrics = dict(n=len(take), ade=float(np.mean(ades)), fde=float(np.mean(fdes)))
    (out / "holdout_predict_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def wm_factory_builder(model, device):
    def factory(free, jobs, bases, seed):
        return [
            WorldModelAllocator(i, free, jobs, bases[i], seed, model, device)
            for i in range(len(bases))
        ]

    return factory


def run_comparison(seeds, model, device, out: Path):
    methods = ["nearest", "position", "trajectory", "world_model"]
    rows = []
    factory = wm_factory_builder(model, device)
    for seed in seeds:
        for condition in ("normal", "dynamic"):
            for method in methods:
                if method == "world_model":
                    ep = run_episode(
                        seed,
                        method,
                        condition,
                        record_trace=False,
                        allocator_factory=factory,
                    )
                else:
                    ep = run_episode(seed, method, condition, record_trace=False)
                row = dict(ep["result"])
                row.update(ep.get("wm_stats") or {})
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out / "episodes.json").write_text(json.dumps(rows, indent=2))
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(summary_md(summary))
    return summary


def summarize(rows):
    out = {}
    for method in sorted({r["method"] for r in rows}):
        for condition in ("normal", "dynamic"):
            rr = [r for r in rows if r["method"] == method and r["condition"] == condition]
            if not rr:
                continue
            key = f"{method}|{condition}"
            out[key] = {
                "n": len(rr),
                "success": float(np.mean([r["success"] for r in rr])),
                "completion_fraction": float(np.mean([r["completion_fraction"] for r in rr])),
                "switches": float(np.mean([r["switches"] for r in rr])),
                "aba_cycles_6s": float(np.mean([r["aba_cycles_6s"] for r in rr])),
                "duplicate_assignment_seconds": float(
                    np.mean([r["duplicate_assignment_seconds"] for r in rr])
                ),
                "collision_seconds": float(np.mean([r.get("collision_seconds", 0.0) for r in rr])),
                "safety_failure_rate": float(
                    np.mean([r["safety_failure"] is not None for r in rr])
                ),
                "seconds": float(np.mean([r["seconds"] for r in rr])),
                "replanning_count": float(np.mean([r["switches"] for r in rr])),
            }
    return out


def summary_md(summary):
    lines = [
        "# World Model coordination MVP",
        "",
        "Group B decision metrics (prediction metrics are in predict_metrics / holdout_predict_metrics).",
        "",
        "|method|condition|n|success|completion|switches|ABA|dup_s|coll_s|seconds|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, x in summary.items():
        method, condition = key.split("|")
        lines.append(
            f"|{method}|{condition}|{x['n']}|{x['success']:.1%}|{x['completion_fraction']:.1%}|"
            f"{x['switches']:.1f}|{x['aba_cycles_6s']:.1f}|{x['duplicate_assignment_seconds']:.1f}|"
            f"{x['collision_seconds']:.1f}|{x['seconds']:.1f}|"
        )
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "mvp")
    p.add_argument("--isaac-traces", type=Path, default=None)
    p.add_argument("--cpu-train-seeds", type=int, default=40)
    p.add_argument("--eval-seeds", type=int, default=20)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    (out / "run_config.json").write_text(
        json.dumps(
            dict(
                hypothesis="history->future prediction helps earlier conflict detection and fewer unnecessary replans",
                methods=["nearest", "position", "trajectory", "world_model"],
                physics="cpu_kinematic_first",
                isaac_traces=str(args.isaac_traces) if args.isaac_traces else None,
                device=args.device,
                started=started,
            ),
            indent=2,
        )
    )

    print("## collect", flush=True)
    samples = []
    if args.isaac_traces and Path(args.isaac_traces).exists():
        samples.extend(collect_from_isaac_dir(Path(args.isaac_traces)))
        print(json.dumps(dict(isaac_windows=len(samples))), flush=True)
    cpu_seeds = range(11000, 11000 + args.cpu_train_seeds)
    cpu_samples = collect_from_cpu(
        cpu_seeds, ["nearest", "position", "trajectory"], ["normal", "dynamic"]
    )
    print(json.dumps(dict(cpu_windows=len(cpu_samples))), flush=True)
    samples.extend(cpu_samples)
    data_meta = save_arrays(samples, out / "data")
    print(json.dumps(data_meta), flush=True)

    print("## train", flush=True)
    train_inline(out / "data" / "traj_windows.npz", out / "model", args.epochs, args.device)
    model, meta = load_checkpoint(out / "model" / "world_model.pt", torch.device(args.device))

    print("## holdout predict (Group A)", flush=True)
    holdout = collect_from_cpu(range(12000, 12010), ["trajectory"], ["normal", "dynamic"])
    pred_metrics = eval_prediction_on_holdout(model, holdout, torch.device(args.device), out)
    print(json.dumps(dict(holdout_predict=pred_metrics)), flush=True)

    print("## compare (Group B)", flush=True)
    eval_seeds = list(range(13000, 13000 + args.eval_seeds))
    summary = run_comparison(eval_seeds, model, torch.device(args.device), out)
    (out / "complete.json").write_text(
        json.dumps(
            dict(
                complete=True,
                elapsed_s=time.time() - started,
                predict=pred_metrics,
                train=meta,
                summary=summary,
            ),
            indent=2,
        )
    )
    print(json.dumps(dict(done=True, elapsed_s=time.time() - started)), flush=True)


if __name__ == "__main__":
    main()
