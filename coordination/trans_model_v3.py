"""Task 4 belief Transformer, v3 (xinti fix 2026-12-23).

Two output levels, so that motion prediction and identity inference can be
judged separately:

* Track level (identity-free).  Every anonymous track gets its own future
  trajectory: constant-velocity rollout from its latest sample plus a bounded
  learned residual, with a per-step Gaussian sigma.  Comparable 1:1 with the
  Task 3 GRU and with constant velocity.
* Identity level (belief about each teammate, as ordered by the public
  roster).  A pointer decides which track, if any, is that teammate; pointer
  logits get a geometric bias from the distance between each track and the
  teammate's public schedule position; optionally (joint_assignment) a few
  Sinkhorn steps make the assignment consistent (each track = one teammate).  "No track" falls back to K
  trajectory modes around the public schedule prior, each with its own
  probability and sigma (multimodal belief for teammates never seen).

Memory tokens are time x agent: H ego steps, H steps per track slot, one
summary token per track (latest sample, age since last seen, visibility),
K station tokens.  Inputs are partial-observation only; the association and
mode labels used in training come from future labels and never enter the
model.
"""

import math

import torch
from torch import nn

TASK4_V3_MODEL_FORMAT = "task4-belief-transformer-v3"
EGO_DIM, PEER_DIM, PRIOR_DIM, STATION_DIM = 13, 6, 8, 4


class Task4BeliefTransformerV3(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_encoder_layers=3, num_decoder_layers=2,
                 dim_feedforward=256, dropout=0.1, history_length=8, prediction_horizon=8,
                 peer_capacity=3, station_count=12, dt_s=0.25, num_modes=6, track_residual_m=0.5,
                 joint_assignment=False, sinkhorn_iters=3):
        super().__init__()
        self.d_model = int(d_model)
        self.history_length = H = int(history_length)
        self.prediction_horizon = F = int(prediction_horizon)
        self.peer_capacity = P = int(peer_capacity)
        self.station_count = int(station_count)
        self.dt_s = float(dt_s)
        self.num_modes = K = int(num_modes)
        self.track_residual_m = float(track_residual_m)
        self.joint_assignment = bool(joint_assignment)
        self.sinkhorn_iters = int(sinkhorn_iters)
        d = self.d_model

        self.time_pos = nn.Parameter(torch.randn(1, H, d) * 0.02)
        self.ego_step_proj = nn.Linear(EGO_DIM, d)
        self.peer_step_proj = nn.Linear(PEER_DIM, d)
        self.peer_last_proj = nn.Linear(PEER_DIM + 3, d)
        self.age_embed = nn.Embedding(H + 1, d)
        self.visible_embed = nn.Embedding(2, d)
        self.slot_embed = nn.Embedding(P, d)
        self.station_proj = nn.Linear(STATION_DIM, d)
        self.prior_query_proj = nn.Linear(PRIOR_DIM, d)
        self.role_embed = nn.Embedding(P, d)
        self.layout_embed = nn.Embedding(2, d)
        self.token_type_embed = nn.Embedding(3, d)

        enc = nn.TransformerEncoderLayer(d, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=int(num_encoder_layers), enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(d, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, num_layers=int(num_decoder_layers))

        def mlp(o):
            return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, o))

        self.track_head = mlp(F * 3)
        self.track_sigma = mlp(F * 2)
        self.ptr_q = nn.Linear(d, d)
        self.ptr_k = nn.Linear(d, d)
        self.ptr_none = nn.Linear(d, 1)
        self.ptr_geo = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))
        self.mode_head = mlp(K * F * 3)
        self.mode_logit = mlp(K)
        self.mode_sigma = mlp(K * F * 2)
        self.intent_head = mlp(self.station_count + 2)
        nn.init.zeros_(self.track_head[-1].weight)
        nn.init.zeros_(self.track_head[-1].bias)

    def forward(self, b):
        B = b["ego_history"].shape[0]
        dev = b["ego_history"].device
        P, F, H, K = self.peer_capacity, self.prediction_horizon, self.history_length, self.num_modes
        layout = self.layout_embed(b["layout_id"]).unsqueeze(1)
        tt = self.token_type_embed.weight
        slot = self.slot_embed.weight

        ego_tok = self.ego_step_proj(b["ego_history"]) + self.time_pos + tt[0] + layout
        vis = self.visible_embed(b["peer_visible"].long())
        step_tok = (self.peer_step_proj(b["peer_history"]) + self.time_pos.unsqueeze(1)
                    + slot[None, :, None] + vis.unsqueeze(2) + tt[1]).reshape(B, P * H, -1)
        summ = self.peer_last_proj(torch.cat([b["track_last_norm"], b["track_offset"]], -1))
        summ = summ + self.age_embed(b["track_age"].clamp(max=H)) + vis + slot + tt[1]
        st_in = torch.cat([b["station_pos"], b["station_done"].to(b["station_pos"].dtype).unsqueeze(-1)], -1)
        st_tok = self.station_proj(st_in) + tt[2]
        tokens = torch.cat([ego_tok, step_tok, summ, st_tok], 1)
        pad = torch.cat([~b["ego_valid"], (~b["peer_valid"]).reshape(B, P * H), ~b["track_ok"],
                         torch.zeros(B, self.station_count, dtype=torch.bool, device=dev)], 1)
        memory = self.encoder(tokens, src_key_padding_mask=pad)
        track_mem = memory[:, H + P * H:H + P * H + P]

        # ---- track level (identity-free)
        steps = torch.arange(1, F + 1, device=dev, dtype=b["track_last_pos"].dtype)
        lead = (b["track_age"].to(steps.dtype).unsqueeze(-1) + steps) * self.dt_s
        cv = b["track_last_pos"].unsqueeze(2) + b["track_last_vel"].unsqueeze(2) * lead.unsqueeze(-1)
        cv = torch.where(b["track_ok"][:, :, None, None], cv, torch.zeros_like(cv))
        track_traj = cv + self.track_residual_m * torch.tanh(self.track_head(track_mem)).reshape(B, P, F, 3)
        track_log_std = self.track_sigma(track_mem).reshape(B, P, F, 2).clamp(-4.0, 2.0)

        # ---- identity level
        q = self.prior_query_proj(b["schedule_prior"]) + self.role_embed.weight.unsqueeze(0) + layout
        dec = self.decoder(q, memory, memory_key_padding_mask=pad)
        dpos = (b["track_last_pos"][:, None, :, :2] - b["prior_pos"][:, :, None, :2]) / 5.0      # (B,R,P,2)
        dvel = b["track_last_vel"][:, None, :, :2] - b["prior_vel"][:, :, None, :]
        geo = torch.cat([dpos, dpos.norm(dim=-1, keepdim=True), dvel,
                         (b["track_age"][:, None, :, None].to(dpos.dtype) / H).expand(-1, P, -1, -1)], -1)
        logits = torch.einsum("brd,bpd->brp", self.ptr_q(dec), self.ptr_k(track_mem)) / math.sqrt(self.d_model)
        logits = logits + self.ptr_geo(geo).squeeze(-1)
        logits = logits.masked_fill(~b["track_ok"].unsqueeze(1), -1e4)
        logits = torch.cat([logits, self.ptr_none(dec)], -1)                                     # (B,R,P+1)
        if self.joint_assignment:
            # every visible/stale track is exactly one teammate: Sinkhorn in log space,
            # track columns normalised over teammates, rows over (tracks + none)
            invalid = (~b["track_ok"]).unsqueeze(1)
            for _ in range(self.sinkhorn_iters):
                cols = logits[..., :P] - torch.logsumexp(logits[..., :P], dim=1, keepdim=True)
                cols = cols.masked_fill(invalid, -1e4)
                logits = torch.cat([cols, logits[..., P:]], -1)
                logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

        prior = b["prior_pos"][:, :, None, None, :]
        modes = prior + self.mode_head(dec).reshape(B, P, K, F, 3)
        mode_logits = self.mode_logit(dec)
        mode_log_std = self.mode_sigma(dec).reshape(B, P, K, F, 2).clamp(-4.0, 2.5)

        w = logits.softmax(-1)
        pi = mode_logits.softmax(-1)
        mean = (torch.einsum("brp,bpfc->brfc", w[..., :P], track_traj)
                + w[..., P:].unsqueeze(-1) * torch.einsum("brk,brkfc->brfc", pi, modes))
        return {"position": mean, "track_traj": track_traj, "track_log_std": track_log_std,
                "pointer_logits": logits, "modes": modes, "mode_logits": mode_logits,
                "mode_log_std": mode_log_std, "intent_logits": self.intent_head(dec)}


def mixture_components(out):
    """Identity-level belief as a Gaussian mixture over (P tracks + K modes).

    Returns means (B,R,C,F,2), log_std (B,R,C,F,2), log-weights (B,R,C).
    """
    P = out["track_traj"].shape[1]
    B, R, K = out["mode_logits"].shape
    lw_ptr = out["pointer_logits"].log_softmax(-1)
    lw_track = lw_ptr[..., :P]
    lw_modes = lw_ptr[..., P:] + out["mode_logits"].log_softmax(-1)
    track_mu = out["track_traj"][..., :2].unsqueeze(1).expand(B, R, P, *out["track_traj"].shape[2:3], 2)
    track_ls = out["track_log_std"].unsqueeze(1).expand_as(track_mu)
    mu = torch.cat([track_mu, out["modes"][..., :2]], 2)
    ls = torch.cat([track_ls, out["mode_log_std"]], 2)
    return mu, ls, torch.cat([lw_track, lw_modes], -1)


def load_task4_v3_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != TASK4_V3_MODEL_FORMAT:
        raise ValueError(f"unsupported Task 4 v3 checkpoint format: {ck.get('format')!r}")
    model = Task4BeliefTransformerV3(**ck["model_config"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck
