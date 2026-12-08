"""Policy v2: mid-commitment World Model vs baselines, same seeds as MVP."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cpu_sim import run_episode
from run_mvp import summarize, summary_md
from wm_policy import WorldModelAllocator
from world_model import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def factory_builder(model, device, mode="gru"):
    def factory(free, jobs, bases, seed):
        return [
            WorldModelAllocator(
                i, free, jobs, bases[i], seed, model=model, device=device, mode=mode
            )
            for i in range(len(bases))
        ]

    return factory


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "mvp" / "model" / "world_model.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "followup_v2")
    p.add_argument("--eval-seed-start", type=int, default=13000)
    p.add_argument("--eval-seeds", type=int, default=15)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = torch.device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device)
    factory = factory_builder(model, device, mode="gru")

    (out / "run_config.json").write_text(
        json.dumps(
            dict(
                purpose="policy_v2_mid_commitment",
                hold=5.0,
                margin=3.5,
                conflict_cost=7.0,
                strong_threshold=1.2,
                wait_seconds=1.0,
                seeds=list(range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds)),
                checkpoint=str(args.checkpoint),
                model_meta=meta,
                started=started,
            ),
            indent=2,
        )
    )

    methods = ["nearest", "position", "trajectory", "world_model"]
    rows = []
    for seed in range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds):
        for condition in ("normal", "dynamic"):
            for method in methods:
                if method == "world_model":
                    ep = run_episode(
                        seed, method, condition, record_trace=False, allocator_factory=factory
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
    body = "\n".join(summary_md(summary).split("\n")[3:])
    (out / "summary.md").write_text("# Follow-up v2: mid-commitment World Model\n\n" + body)
    (out / "complete.json").write_text(
        json.dumps(dict(complete=True, elapsed_s=time.time() - started, summary=summary), indent=2)
    )
    print(json.dumps(dict(done=True, elapsed_s=time.time() - started)), flush=True)


if __name__ == "__main__":
    main()
