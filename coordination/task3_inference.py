"""RL-facing, truth-free inference adapter for the Task 3 trajectory GRU."""

import torch

from .task3_model import load_task3_checkpoint


class Task3InferenceAdapter:
    """Normalize observed histories and return absolute future peer positions.

    The peer axis must use the caller's persistent anonymous local-track order.
    No simulator identity or truth is accepted by this interface.
    """

    def __init__(self, checkpoint_path, device="auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.model, self.checkpoint = load_task3_checkpoint(
            checkpoint_path, self.device
        )
        normalization = self.checkpoint.get("normalization", {})
        self.mean = torch.tensor(
            normalization.get("mean", []), dtype=torch.float32, device=self.device
        )
        self.scale = torch.tensor(
            normalization.get("scale", []), dtype=torch.float32, device=self.device
        )
        if self.mean.shape != (6,) or self.scale.shape != (6,):
            raise ValueError("checkpoint must contain six peer-feature normalization values")
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.scale).all():
            raise ValueError("checkpoint normalization contains non-finite values")
        if torch.any(self.scale <= 0):
            raise ValueError("checkpoint normalization scale must be positive")
        self.dt = float(self.checkpoint["dt_s"])
        self.horizon = self.model.prediction_horizon

    @torch.no_grad()
    def predict(
        self,
        peer_history,
        peer_visible_mask,
        peer_history_valid_mask,
    ):
        """Predict from raw world-frame observations.

        Args:
            peer_history: float tensor ``(B,P,8,6)``. Each feature is
                ``[world_x, world_y, world_z, observed_vx, observed_vy,
                observed_vz]`` in meters and meters/second. The last sample is
                the current observation.
            peer_visible_mask: bool tensor ``(B,P)`` for current visibility.
            peer_history_valid_mask: bool tensor ``(B,P,8)``.

        Returns tensors on the adapter device. Invalid peer trajectories are
        zero-filled and identified only by ``prediction_mask``.
        """
        history = torch.as_tensor(
            peer_history, dtype=torch.float32, device=self.device
        )
        visible = torch.as_tensor(
            peer_visible_mask, dtype=torch.bool, device=self.device
        )
        history_valid = torch.as_tensor(
            peer_history_valid_mask, dtype=torch.bool, device=self.device
        )
        expected = (
            self.model.peer_capacity,
            self.model.history_length,
            6,
        )
        if history.ndim != 4 or tuple(history.shape[1:]) != expected:
            raise ValueError(
                "peer_history must have shape "
                f"(B,{expected[0]},{expected[1]},{expected[2]})"
            )
        batch, peers = history.shape[:2]
        if visible.shape != (batch, peers):
            raise ValueError("peer_visible_mask must have shape (B,P)")
        if history_valid.shape != (batch, peers, self.model.history_length):
            raise ValueError("peer_history_valid_mask must have shape (B,P,H)")

        prediction_mask = (
            visible
            & history_valid.all(dim=-1)
            & history_valid[..., -1]
        )
        if prediction_mask.any():
            selected = history[prediction_mask]
            if not torch.isfinite(selected).all():
                raise ValueError("visible, history-valid peer features must be finite")

        safe_history = torch.where(
            history_valid[..., None], history, torch.zeros_like(history)
        )
        normalized = (safe_history - self.mean) / self.scale
        relative_positions = self.model(normalized, prediction_mask)
        current_position = history[:, :, -1, :3]
        absolute_positions = current_position[:, :, None, :] + relative_positions
        absolute_positions = torch.where(
            prediction_mask[..., None, None],
            absolute_positions,
            torch.zeros_like(absolute_positions),
        )
        return {
            "predicted_peer_positions": absolute_positions,
            "prediction_mask": prediction_mask,
            "prediction_horizon": self.horizon,
            "dt": self.dt,
        }
