
"""Unified held-out evaluator for Task 3 GRU and Task 4 Transformer."""

import argparse
import json
from pathlib import Path

from . import gru_evaluate
from . import trans_evaluate


def evaluate(
    model,
    env,
    output,
    gru_dataset=None,
    gru_checkpoint=None,
    trans_dataset=None,
    trans_checkpoint=None,
    device="auto",
    batch_size=256,
):
    if model not in ("gru", "transformer", "both"):
        raise ValueError(f"Unsupported model: {model}")

    if env not in ("open", "warehouse", "all"):
        raise ValueError(f"Unsupported env: {env}")

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    output = Path(output).expanduser().resolve()

    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite evaluation output: {output}"
        )

    # Validate required arguments before creating output.
    if model in ("gru", "both"):
        if not gru_dataset or not gru_checkpoint:
            raise ValueError(
                "Task 3 requires --gru-dataset and "
                "--gru-checkpoint"
            )

    if model in ("transformer", "both"):
        if not trans_dataset or not trans_checkpoint:
            raise ValueError(
                "Task 4 requires --trans-dataset and "
                "--trans-checkpoint"
            )

    output.mkdir(parents=True, exist_ok=False)

    report = {
        "model_selection": model,
        "env": env,
        "device": device,
        "batch_size": batch_size,
        "results": {},
    }

    # --------------------------------------------------
    # Task 3: GRU trajectory prediction
    # --------------------------------------------------
    if model in ("gru", "both"):
        gru_output = output / "gru"

        result = gru_evaluate.evaluate(
            dataset_root=gru_dataset,
            checkpoint_path=gru_checkpoint,
            output_dir=gru_output,
            device=device,
            batch_size=batch_size,
            env=env,
        )

        report["results"]["gru"] = {
            "output": "gru/evaluation.json",
            "metrics": result["metrics"],
            "held_out_seeds": result["held_out_seeds"],
            "missing_configured_held_out_seeds":
                result["missing_configured_held_out_seeds"],
        }

    # --------------------------------------------------
    # Task 4: Transformer belief prediction
    # --------------------------------------------------
    if model in ("transformer", "both"):
        trans_output = output / "transformer"
        trans_output.mkdir(parents=True, exist_ok=False)

        result = trans_evaluate.evaluate(
            dataset_root=trans_dataset,
            belief_checkpoint=trans_checkpoint,
            output_json=trans_output / "evaluation.json",
            device=device,
            batch_size=batch_size,
            env=env,
        )

        report["results"]["transformer"] = {
            "output": "transformer/evaluation.json",
            "methods": result["methods"],
            "held_out_seeds": result["held_out_seeds"],
            "missing_configured_held_out_seeds":
                result["missing_configured_held_out_seeds"],
        }

    if model == "both":
        gru_seeds = set(report["results"]["gru"]["held_out_seeds"])
        transformer_seeds = set(report["results"]["transformer"]["held_out_seeds"])
        report["held_out_seed_comparison"] = {
            "same_seed_set": gru_seeds == transformer_seeds,
            "common_seeds": sorted(gru_seeds & transformer_seeds),
            "gru_only_seeds": sorted(gru_seeds - transformer_seeds),
            "transformer_only_seeds": sorted(transformer_seeds - gru_seeds),
            "note": (
                "Matching seed sets are necessary but do not guarantee identical "
                "windows or per-peer masks; compare metrics on a paired window "
                "intersection for a strict head-to-head result."
            ),
        }

    # --------------------------------------------------
    # Unified summary
    # --------------------------------------------------
    summary_path = output / "combined_summary.json"

    summary_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--model",
        choices=("gru", "transformer", "both"),
        default="both",
    )

    parser.add_argument(
        "--env",
        choices=("open", "warehouse", "all"),
        default="all",
    )

    parser.add_argument("--gru-dataset")
    parser.add_argument("--gru-checkpoint")

    parser.add_argument("--transformer-dataset")
    parser.add_argument("--transformer-checkpoint")

    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    result = evaluate(
        model=args.model,
        env=args.env,
        output=args.output,
        gru_dataset=args.gru_dataset,
        gru_checkpoint=args.gru_checkpoint,
        trans_dataset=args.transformer_dataset,
        trans_checkpoint=args.transformer_checkpoint,
        device=args.device,
        batch_size=args.batch_size,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
