"""Task 4 belief Transformer, v2 (xinti fix 2026-12-23).

Differences from ``trans_model.py`` (v1), which stays unchanged:

1. Time x agent tokens: every valid history step of every track is its own
   token, plus a per-track summary token with the latest observation, its
   age and visibility.  v1 averaged the 8 steps linearly into one token, so
   the latest position was not recoverable.
2. Output anchoring.  v1 predicted ``static schedule prior + delta`` for every
   peer, even ones currently in view.  v2 lets each identity query point at
   one of the anonymous tracks (or at "no track"); the anchor is the soft
   mixture of that track's constant-velocity rollout and, for "no track", the
   public schedule prior.  Two residual heads correct the anchor: a bounded
   one (|d| <= 0.5 m) for the track path and a free one for the prior path,
   so large no-track corrections cannot bleed into tracked teammates.
3. The uncertainty head is trained on a detached mean (see trans_train_v2),
   so a shrinking sigma can no longer drive model selection.

Inputs stay partial-observation only: anonymous tracks, own state, public
station state and the public zero-communication schedule.  The pointer is
trained with an association label derived offline from the future label;
that label is never an input.
"""

import math

import torch
from torch import nn

TASK4_V2_MODEL_FORMAT = "task4-belief-transformer-v2"
EGO_DIM = 13
PEER_DIM = 6
PRIOR_DIM = 8
STATION_DIM = 4


class Task4BeliefTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                 dim_feedforward=256, dropout=0.1, history_length=8, prediction_horizon=8,
                 peer_capacity=3, station_count=12, dt_s=0.25):
        super().__init__()
        self.d_model = int(d_model)
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.peer_capacity = int(peer_capacity)
        self.station_count = int(station_count)
        self.dt_s = float(dt_s)
        d = self.d_model

        self.time_pos = nn.Parameter(torch.randn(1, self.history_length, d) * 0.02)
        self.ego_step_proj = nn.Linear(EGO_DIM, d)
        self.peer_step_proj = nn.Linear(PEER_DIM, d)
        self.peer_last_proj = nn.Linear(PEER_DIM + 3, d)   # last feature + offset to ego / 5 m
        self.age_embed = nn.Embedding(self.history_length + 1, d)
        self.visible_embed = nn.Embedding(2, d)
        self.station_proj = nn.Linear(STATION_DIM, d)
        self.prior_query_proj = nn.Linear(PRIOR_DIM, d)
        self.role_embed = nn.Embedding(self.peer_capacity, d)
        self.layout_embed = nn.Embedding(2, d)
        self.token_type_embed = nn.Embedding(3, d)
        self.slot_embed = nn.Embedding(self.peer_capacity, d)
        self.track_residual_scale = 0.5
        self.prior_residual_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.prediction_horizon * 3))

        enc = nn.TransformerEncoderLayer(d, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=int(num_encoder_layers))
        dec = nn.TransformerDecoderLayer(d, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, num_layers=int(num_decoder_layers))

        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.ptr_none = nn.Linear(d, 1)
        self.trajectory_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.prediction_horizon * 3))
        self.uncertainty_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.prediction_horizon * 3))
        self.intent_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.station_count + 2))
        nn.init.zeros_(self.trajectory_head[-1].weight)
        nn.init.zeros_(self.trajectory_head[-1].bias)
        nn.init.zeros_(self.prior_residual_head[-1].weight)
        nn.init.zeros_(self.prior_residual_head[-1].bias)

    @staticmethod
    def _pool(seq, valid):
        w = valid.to(seq.dtype).unsqueeze(-1)
        return (seq * w).sum(-2) / w.sum(-2).clamp(min=1.0)

    def forward(self, b):
        """``b``: dict of tensors produced by ``trans_train_v2.prepare_split``.

        Memory tokens (time x agent): H ego step tokens, H step tokens per
        track slot, one summary token per track (latest observation, age,
        visibility), K station tokens.
        """
        B = b["ego_history"].shape[0]
        dev = b["ego_history"].device
        P, F, H = self.peer_capacity, self.prediction_horizon, self.history_length
        layout = self.layout_embed(b["layout_id"]).unsqueeze(1)
        tt = self.token_type_embed.weight
        slot = self.slot_embed.weight                                       # (P,d)

        ego_tok = self.ego_step_proj(b["ego_history"]) + self.time_pos + tt[0] + layout
        ego_pad = ~b["ego_valid"]

        vis = self.visible_embed(b["peer_visible"].long())                  # (B,P,d)
        step_tok = (self.peer_step_proj(b["peer_history"]) + self.time_pos.unsqueeze(1)
                    + slot[None, :, None] + vis.unsqueeze(2) + tt[1])
        step_tok = step_tok.reshape(B, P * H, -1)
        step_pad = (~b["peer_valid"]).reshape(B, P * H)

        summ = self.peer_last_proj(torch.cat([b["track_last_norm"], b["track_offset"]], -1))
        summ = summ + self.age_embed(b["track_age"].clamp(max=H)) + vis + slot + tt[1]
        summ_pad = ~b["track_ok"]

        st_in = torch.cat([b["station_pos"], b["station_done"].to(b["station_pos"].dtype).unsqueeze(-1)], -1)
        st_tok = self.station_proj(st_in) + tt[2]
        st_pad = torch.zeros(B, self.station_count, dtype=torch.bool, device=dev)

        tokens = torch.cat([ego_tok, step_tok, summ, st_tok], 1)
        pad = torch.cat([ego_pad, step_pad, summ_pad, st_pad], 1)
        memory = self.encoder(tokens, src_key_padding_mask=pad)
        q = self.prior_query_proj(b["schedule_prior"]) + self.role_embed.weight.unsqueeze(0) + layout
        dec = self.decoder(q, memory, memory_key_padding_mask=pad)

        s0 = H + P * H
        tracks_mem = memory[:, s0:s0 + P]
        logits = torch.einsum("brd,bpd->brp", self.ptr_q(dec), self.ptr_k(tracks_mem)) / math.sqrt(self.d_model)
        logits = logits.masked_fill(summ_pad.unsqueeze(1), -1e4)
        logits = torch.cat([logits, self.ptr_none(dec)], -1)            # (B,R,P+1)
        w = logits.softmax(-1)
        w_none = w[..., P:].unsqueeze(-1)                                # (B,R,1,1)

        steps = torch.arange(1, F + 1, device=dev, dtype=b["track_last_pos"].dtype)
        lead = (b["track_age"].to(steps.dtype).unsqueeze(-1) + steps) * self.dt_s
        cand = b["track_last_pos"].unsqueeze(2) + b["track_last_vel"].unsqueeze(2) * lead.unsqueeze(-1)
        cand = torch.where(b["track_ok"][:, :, None, None], cand, torch.zeros_like(cand))
        prior = b["prior_pos"].unsqueeze(2).expand(B, P, F, 3)
        anchor = torch.einsum("brp,bpfc->brfc", w[..., :P], cand) + w_none * prior

        # separate residuals: small bounded correction on a tracked teammate,
        # free correction when falling back to the public prior
        d_track = self.track_residual_scale * torch.tanh(self.trajectory_head(dec)).reshape(B, P, F, 3)
        d_none = self.prior_residual_head(dec).reshape(B, P, F, 3)
        delta = (1.0 - w_none) * d_track + w_none * d_none
        log_std = self.uncertainty_head(dec).reshape(B, P, F, 3).clamp(-4.0, 2.0)
        return {
            "position": anchor + delta,
            "anchor": anchor,
            "pointer_logits": logits,
            "log_std": log_std,
            "intent_logits": self.intent_head(dec),
        }


def load_task4_v2_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != TASK4_V2_MODEL_FORMAT:
        raise ValueError(f"unsupported Task 4 v2 checkpoint format: {ck.get('format')!r}")
    model = Task4BeliefTransformerV2(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck
