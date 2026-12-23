"""Supervised training script for Task 4 Transformer Belief Model (do NOT run on laptop)."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .trans_dataset import TASK4_SCHEMA_VERSION
from .trans_model import TASK4_MODEL_FORMAT, Task4BeliefTransformer


class BeliefWindows(Dataset):
    def __init__(self, dataset_root, split, env="all"):
        root = Path(dataset_root) / split
        with np.load(root / "inputs.npz", allow_pickle=False) as f:
            self.inputs = {k: f[k].copy() for k in f.files}
        with np.load(root / "labels.npz", allow_pickle=False) as f:
            self.labels = {k: f[k].copy() for k in f.files}
        with np.load(root / "masks.npz", allow_pickle=False) as f:
            self.masks = {k: f[k].copy() for k in f.files}
        with np.load(root / "metadata.npz", allow_pickle=False) as f:
            self.metadata = {k: f[k].copy() for k in f.files}
        total = len(self.metadata["meta__seed"])
        if env in ("open", "warehouse") and "input__layout_id" in self.inputs:
            target_id = 1 if env == "warehouse" else 0
            self.indices = np.flatnonzero(self.inputs["input__layout_id"] == target_id)
        else:
            self.indices = np.arange(total, dtype=np.int64)
        self.length = len(self.indices)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        idx = int(self.indices[i])
        layout_id = int(self.inputs["input__layout_id"][idx]) if "input__layout_id" in self.inputs else 0
        return {
            "ego_history": torch.from_numpy(self.inputs["input__ego_state"][idx].astype(np.float32)),
            "ego_valid": torch.from_numpy(self.inputs["input__ego_history_valid_mask"][idx].astype(np.bool_)),
            "peer_history": torch.from_numpy(self.inputs["input__peer_observation"][idx].astype(np.float32)),
            "peer_valid": torch.from_numpy(self.inputs["input__peer_history_valid_mask"][idx].astype(np.bool_)),
            "peer_visible": torch.from_numpy(self.inputs["input__peer_visible_mask"][idx].astype(np.bool_)),
            "station_pos": torch.from_numpy(self.inputs["input__station_positions"][idx].astype(np.float32)),
            "station_done": torch.from_numpy(self.inputs["input__station_completed"][idx].astype(np.bool_)),
            "schedule_prior": torch.from_numpy(self.inputs["input__schedule_prior"][idx].astype(np.float32)),
            "layout_id": torch.tensor(layout_id, dtype=torch.long),
            "prior_pos": torch.from_numpy(self.inputs["input__schedule_prior_raw"][idx, :, :3].astype(np.float32)),
            "future_pos": torch.from_numpy(self.labels["label__future_peer_position"][idx].astype(np.float32)),
            "intent_class": torch.from_numpy(self.labels["label__intent_class"][idx].astype(np.int64)),
            "vis_mask": torch.from_numpy(self.masks["mask__visible_peer_label_valid"][idx].astype(np.bool_)),
            "inv_mask": torch.from_numpy(self.masks["mask__invisible_peer_label_valid"][idx].astype(np.bool_)),
            "intent_mask": torch.from_numpy(self.masks["mask__intent_class_valid"][idx].astype(np.bool_)),
        }


def _gaussian_nll_masked(pred_pos, log_std, target_pos, mask):
    if not mask.any():
        return pred_pos.sum() * 0.0, 0
    diff = pred_pos - target_pos
    var = torch.exp(2.0 * log_std)
    nll = 0.5 * (diff.square() / var + 2.0 * log_std + math.log(2.0 * math.pi))
    coord_mask = mask.unsqueeze(-1).expand_as(nll)
    count = int(mask.sum().item())
    return nll.masked_select(coord_mask).mean(), count


def _compute_losses(out, batch, lambda_inv, lambda_intent):
    pred_pos = batch["prior_pos"][:, :, None, :] + out["position_delta"]
    target_pos = torch.nan_to_num(batch["future_pos"], nan=0.0)
    loss_vis, vis_pts = _gaussian_nll_masked(
        pred_pos, out["log_std"], target_pos, batch["vis_mask"]
    )
    loss_inv, inv_pts = _gaussian_nll_masked(
        pred_pos, out["log_std"], target_pos, batch["inv_mask"]
    )
    intent_mask = batch["intent_mask"]
    if intent_mask.any():
        logits = out["intent_logits"][intent_mask]
        targets = batch["intent_class"][intent_mask]
        loss_intent = F.cross_entropy(logits, targets)
        intent_cnt = int(intent_mask.sum().item())
    else:
        loss_intent = out["intent_logits"].sum() * 0.0
        intent_cnt = 0
    total = loss_vis + float(lambda_inv) * loss_inv + float(lambda_intent) * loss_intent
    return total, {
        "loss_vis": float(loss_vis.item()),
        "loss_inv": float(loss_inv.item()),
        "loss_intent": float(loss_intent.item()),
        "vis_pts": vis_pts,
        "inv_pts": inv_pts,
        "intent_cnt": intent_cnt,
        "pred_pos": pred_pos,
    }


def _evaluate_split(model, loader, device, lambda_inv, lambda_intent):
    model.eval()
    vis_ade_sum = inv_ade_sum = 0.0
    vis_pts = inv_pts = intent_ok = intent_cnt = 0
    loss_sum = 0.0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                batch["ego_history"], batch["ego_valid"],
                batch["peer_history"], batch["peer_valid"], batch["peer_visible"],
                batch["station_pos"], batch["station_done"], batch["schedule_prior"],
                layout_id=batch["layout_id"],
            )
            total, stats = _compute_losses(out, batch, lambda_inv, lambda_intent)
            loss_sum += float(total.item())
            batches += 1
            dist = torch.linalg.vector_norm(
                stats["pred_pos"] - torch.nan_to_num(batch["future_pos"], nan=0.0), dim=-1
            )
            if batch["vis_mask"].any():
                vis_ade_sum += float(dist[batch["vis_mask"]].sum().item())
                vis_pts += int(batch["vis_mask"].sum().item())
            if batch["inv_mask"].any():
                inv_ade_sum += float(dist[batch["inv_mask"]].sum().item())
                inv_pts += int(batch["inv_mask"].sum().item())
            if batch["intent_mask"].any():
                preds = out["intent_logits"][batch["intent_mask"]].argmax(dim=-1)
                intent_ok += int((preds == batch["intent_class"][batch["intent_mask"]]).sum().item())
                intent_cnt += int(batch["intent_mask"].sum().item())
    return {
        "loss": loss_sum / max(1, batches),
        "val_visible_ade": vis_ade_sum / vis_pts if vis_pts else None,
        "val_invisible_ade": inv_ade_sum / inv_pts if inv_pts else None,
        "val_intent_acc": intent_ok / intent_cnt if intent_cnt else None,
        "vis_pts": vis_pts,
        "inv_pts": inv_pts,
        "intent_cnt": intent_cnt,
    }


def train(dataset_root, output_dir, epochs=30, batch_size=128, lr=3e-4,
          lambda_inv=1.0, lambda_intent=0.5, seed=42, device="auto", env="all"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    train_ds = BeliefWindows(dataset_root, "train", env=env)
    val_ds = BeliefWindows(dataset_root, "validation", env=env)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    norm = json.loads((Path(dataset_root) / "normalization.json").read_text(encoding="utf-8"))
    model_config = dict(
        d_model=128, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
        dim_feedforward=256, dropout=0.1,
        history_length=int(train_ds.inputs["input__ego_state"].shape[1]),
        prediction_horizon=int(train_ds.labels["label__future_peer_position"].shape[2]),
        peer_capacity=int(train_ds.inputs["input__peer_observation"].shape[1]),
        station_count=int(train_ds.inputs["input__station_positions"].shape[1]),
    )
    model = Task4BeliefTransformer(**model_config).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_score = float("inf")
    best_epoch = 0
    best_val_metrics = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            opt.zero_grad()
            out = model(
                batch["ego_history"], batch["ego_valid"],
                batch["peer_history"], batch["peer_valid"], batch["peer_visible"],
                batch["station_pos"], batch["station_done"], batch["schedule_prior"],
                layout_id=batch["layout_id"],
            )
            loss, _ = _compute_losses(out, batch, lambda_inv, lambda_intent)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_metrics = _evaluate_split(model, val_loader, dev, lambda_inv, lambda_intent)
        history.append({"epoch": epoch, **val_metrics})
        score = val_metrics["loss"]
        ckpt = {
            "format": TASK4_MODEL_FORMAT,
            "schema_version": TASK4_SCHEMA_VERSION,
            "model_config": model_config,
            "normalization": norm["statistics"],
            "seed": seed,
            "epoch": epoch,
            "val_metrics": val_metrics,
            "state_dict": model.state_dict(),
        }
        torch.save(ckpt, out_dir / "last.pt")
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            torch.save(ckpt, out_dir / "best.pt")

    (out_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n",
        encoding="utf-8",
    )

    resolved_config = dict(
        dataset_root=str(Path(dataset_root).expanduser().resolve()),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        lambda_inv=lambda_inv,
        lambda_intent=lambda_intent,
        seed=seed,
        device=str(dev),
        env=env,
        train_windows=len(train_ds),
        validation_windows=len(val_ds),
        model_config=model_config,
        model_format=TASK4_MODEL_FORMAT,
        schema_version=TASK4_SCHEMA_VERSION,
    )

    (out_dir / "config.json").write_text(
        json.dumps(resolved_config, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = dict(
        best_checkpoint=str(out_dir / "best.pt"),
        last_checkpoint=str(out_dir / "last.pt"),
        best_epoch=best_epoch,
        best_validation_loss=best_score,
        best_validation_metrics=best_val_metrics,
        training_log=str(out_dir / "history.json"),
        config=str(out_dir / "config.json"),
        env=env,
        train_windows=len(train_ds),
        validation_windows=len(val_ds),
    )

    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-inv", type=float, default=1.0)
    parser.add_argument("--lambda-intent", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--env", choices=("open", "warehouse", "all"), default="all",
                        help="filter dataset windows by layout (open, warehouse, or all)")
    args = parser.parse_args(argv)
    result = train(
        args.dataset, args.output_dir, args.epochs, args.batch_size,
        args.lr, args.lambda_inv, args.lambda_intent, args.seed, args.device,
        env=args.env,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
