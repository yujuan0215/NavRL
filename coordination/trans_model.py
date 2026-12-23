"""Cross-Attention Set-to-Set Transformer Belief Model (Task 4)."""

import torch
from torch import nn

TASK4_MODEL_FORMAT = "task4-belief-transformer-v1"
EGO_DIM = 13
PEER_DIM = 6
PRIOR_DIM = 8
STATION_DIM = 4  # xyz (3) + completed flag (1)


class Task4BeliefTransformer(nn.Module):
    """Maintain position, uncertainty, and station-intent beliefs for 3 peers."""

    def __init__(
        self,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        history_length=8,
        prediction_horizon=8,
        peer_capacity=3,
        station_count=12,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_encoder_layers = int(num_encoder_layers)
        self.num_decoder_layers = int(num_decoder_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.peer_capacity = int(peer_capacity)
        self.station_count = int(station_count)

        self.time_pos = nn.Parameter(torch.randn(1, self.history_length, self.d_model) * 0.02)
        self.ego_step_proj = nn.Linear(EGO_DIM, self.d_model)
        self.peer_step_proj = nn.Linear(PEER_DIM, self.d_model)
        self.station_proj = nn.Linear(STATION_DIM, self.d_model)
        self.prior_query_proj = nn.Linear(PRIOR_DIM, self.d_model)

        self.visible_embed = nn.Embedding(2, self.d_model)
        self.layout_embed = nn.Embedding(2, self.d_model)  # 0=open, 1=warehouse
        self.token_type_embed = nn.Embedding(3, self.d_model)  # 0=ego, 1=peer_track, 2=station

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=self.num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=self.num_decoder_layers)

        self.trajectory_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.prediction_horizon * 3),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.prediction_horizon * 3),
        )
        self.intent_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.station_count + 2),  # K stations + idle + returning
        )

    def _masked_temporal_pool(self, seq, valid_mask):
        # seq: (..., H, D), valid_mask: (..., H) bool
        weights = valid_mask.to(dtype=seq.dtype).unsqueeze(-1)
        denom = weights.sum(dim=-2).clamp(min=1.0)
        return (seq * weights).sum(dim=-2) / denom

    def forward(
        self,
        ego_history,
        ego_history_valid_mask,
        peer_history,
        peer_history_valid_mask,
        peer_visible_mask,
        station_positions,
        station_completed,
        schedule_prior,
        layout_id=None,
    ):
        batch = ego_history.shape[0]
        device = ego_history.device
        lid = (
            torch.zeros(batch, dtype=torch.long, device=device)
            if layout_id is None
            else layout_id.to(dtype=torch.long, device=device)
        )
        layout_bias = self.layout_embed(lid).unsqueeze(1)  # (B, 1, D)

        # 1. Ego token: (B, 1, D)
        ego_seq = self.ego_step_proj(ego_history) + self.time_pos
        ego_tok = self._masked_temporal_pool(ego_seq, ego_history_valid_mask).unsqueeze(1)
        ego_tok = ego_tok + layout_bias + self.token_type_embed(torch.zeros(1, dtype=torch.long, device=device))
        ego_pad = ~ego_history_valid_mask.any(dim=-1, keepdim=True)  # (B, 1)

        # 2. Observed track tokens: (B, P, D) — supports 1..H valid steps
        peer_seq = self.peer_step_proj(peer_history) + self.time_pos.unsqueeze(1)
        peer_tok = self._masked_temporal_pool(peer_seq, peer_history_valid_mask)
        vis_idx = peer_visible_mask.to(dtype=torch.long)
        peer_tok = peer_tok + self.visible_embed(vis_idx)
        peer_tok = peer_tok + self.token_type_embed(torch.ones(1, dtype=torch.long, device=device))
        peer_pad = ~peer_history_valid_mask.any(dim=-1)  # (B, P)

        # 3. Station tokens: (B, K, D)
        station_in = torch.cat(
            [station_positions, station_completed.to(dtype=station_positions.dtype).unsqueeze(-1)],
            dim=-1,
        )
        station_tok = self.station_proj(station_in)
        station_tok = station_tok + self.token_type_embed(
            torch.full((1,), 2, dtype=torch.long, device=device)
        )
        station_pad = torch.zeros((batch, self.station_count), dtype=torch.bool, device=device)

        memory_in = torch.cat([ego_tok, peer_tok, station_tok], dim=1)
        memory_pad = torch.cat([ego_pad, peer_pad, station_pad], dim=1)
        memory = self.encoder(memory_in, src_key_padding_mask=memory_pad)

        # 4. Decoder queries from public Schedule Prior: (B, P, D)
        queries = self.prior_query_proj(schedule_prior) + layout_bias
        decoded = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=memory_pad,
        )

        deltas = self.trajectory_head(decoded).reshape(
            batch, self.peer_capacity, self.prediction_horizon, 3
        )
        log_std = self.uncertainty_head(decoded).reshape(
            batch, self.peer_capacity, self.prediction_horizon, 3
        ).clamp(-5.0, 3.0)
        intent_logits = self.intent_head(decoded)
        return {
            "position_delta": deltas,
            "log_std": log_std,
            "intent_logits": intent_logits,
        }


def load_task4_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format") != TASK4_MODEL_FORMAT:
        raise ValueError(
            f"unsupported Task 4 checkpoint format: {checkpoint.get('format')!r}"
        )
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint is missing model_config")
    model = Task4BeliefTransformer(**config)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
