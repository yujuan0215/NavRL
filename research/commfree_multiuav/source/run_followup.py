"""Follow-up: Conflict P/R + tuned World Model policy, same eval seeds as MVP."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from conflict_eval import evaluate_conflict_pr
from cpu_sim import run_episode
from run_mvp import summarize, summary_md, wm_factory_builder
from world_model import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "mvp" / "model" / "world_model.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "followup_tuned")
    p.add_argument("--eval-seed-start", type=int, default=13000)
    p.add_argument("--eval-seeds", type=int, default=15)
    p.add_argument("--conflict-seed-start", type=int, default=12000)
    p.add_argument("--conflict-seeds", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = torch.device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device)

    (out / "run_config.json").write_text(
        json.dumps(
            dict(
                purpose=["conflict_precision_recall", "tuned_decision_policy_rerun"],
                checkpoint=str(args.checkpoint),
                eval_seeds=list(range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds)),
                conflict_seeds=list(
                    range(args.conflict_seed_start, args.conflict_seed_start + args.conflict_seeds)
                ),
                policy_tune=dict(
                    hold=8.0,
                    margin=5.0,
                    conflict_cost=4.0,
                    strong_threshold=1.5,
                    wait_seconds=1.5,
                    note="longer commitment, higher replan bar, lighter conflict cost vs mvp",
                ),
                same_seeds_as_mvp_group_b=True,
                device=args.device,
                model_meta=meta,
                started=started,
            ),
            indent=2,
        )
    )

    print("## conflict precision/recall", flush=True)
    conflict = evaluate_conflict_pr(
        model,
        device,
        range(args.conflict_seed_start, args.conflict_seed_start + args.conflict_seeds),
        methods=["trajectory"],
        conditions=["normal", "dynamic"],
        radius=1.0,
    )
    (out / "conflict_metrics.json").write_text(json.dumps(conflict, indent=2))
    print(json.dumps(conflict, indent=2), flush=True)

    print("## compare tuned world_model vs baselines (same seeds)", flush=True)
    factory = wm_factory_builder(model, device)
    methods = ["nearest", "position", "trajectory", "world_model"]
    rows = []
    seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds))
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
    approach = conflict["approach_station"]
    terminal = conflict["terminal_same_job_as_ego_target"]
    lines = [
        "# Follow-up: Conflict P/R + tuned World Model",
        "",
        "## Group A conflict (job-station geometry)",
        "",
        "|metric|precision|recall|f1|tp|fp|fn|",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"|approach_station|{approach['precision']:.3f}|{approach['recall']:.3f}|{approach['f1']:.3f}|{approach['tp']}|{approach['fp']}|{approach['fn']}|",
        f"|terminal_same_job|{terminal['precision']:.3f}|{terminal['recall']:.3f}|{terminal['f1']:.3f}|{terminal['tp']}|{terminal['fp']}|{terminal['fn']}|",
        "",
        f"samples={conflict['samples']}, radius={conflict['radius']}, seeds={conflict['seeds'][0]}-{conflict['seeds'][-1]}",
        "",
        "## Group B decision (same seeds as MVP)",
        "",
    ]
    body = summary_md(summary).split("\n")
    table_start = next(i for i, line in enumerate(body) if line.startswith("|method|"))
    lines.extend(body[table_start:])
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    (out / "complete.json").write_text(
        json.dumps(
            dict(
                complete=True,
                elapsed_s=time.time() - started,
                conflict=conflict,
                summary=summary,
                checkpoint=str(args.checkpoint),
            ),
            indent=2,
        )
    )
    print(json.dumps(dict(done=True, elapsed_s=time.time() - started, out=str(out))), flush=True)


if __name__ == "__main__":
    main()
