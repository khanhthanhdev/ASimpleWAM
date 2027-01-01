"""KineFlow-FAR v3.1 (sweep_v3): Disentangled Sharp+Motion Native-Video JEPA + Latent-Velocity Kinematic Flow.

Research Question:
    Can a frozen video world model (V-JEPA 2) perceiving disentangled sharp current frames
    (`[ext_t, ext_t]`, `[wrist_t, wrist_t]`) and a native 2-frame motion clip (`[ext_{t-dt}, ext_t]`)
    via 3D tubelet embeddings + 3D RoPE — paired with a zero-dropout Kinematic Flow Action Head and
    a Spatial-Attention `LatentVelocityHead` — predict conveyor belt speed directly from frozen video
    latents and drive moving-conveyor manipulation with ZERO oracle speed at eval?

Key fixes in v3.1 over v3.0:
1. Disentangled Sharp Spatial State + Native 2-Frame Motion Latent in ONE batched `(3B, 2, 3, 256, 256)`
   V-JEPA 2 forward call: `ext_sharp` preserves crisp object/arm pose; `ext_motion` drives
   `LatentVelocityHead` (~0.5-0.8 cm/s MAE) and adds a zero-init residual `motion_proj(motion_norm(motion_fused - ext_fused))`.
2. Zero dropout across Flow/Context/Proprio/Speed/Vision layers (dropout=0.10 kept ONLY inside
   `LatentVelocityHead` probe) so continuous rectified-flow velocity converges cleanly.
3. Order-preserving Hashed Word/Bigram/Char-3gram + Centered Frozen BERT `PureTextEncoder`
   (ZERO `task_embed(387)` ID lookup) so color-swap / sequence-order prompts never collapse.
4. Full head capacity matching v2.0 (`ctx=4L×1024, 16H, 2752` + `act=8L×768, 12H, 2048`), zero spatial shift, zero jitter.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RotaryEmbedding
from .sweep_v2 import (
    ActionExpertBlock,
    ContextBlock,
    DynamicLayerFusion,
    FlowTimeEmbedder,
    FourierEncoder,
    PROMPT_VOCAB_SIZE,
    Rope1D,
)


class LatentVelocityHead(nn.Module):
    """Predict continuous encoded belt speed `(|v| - 0.25)/0.15` purely from frozen exterior video latents.

    Uses dedicated per-layer softmax weights (independent of task/proprio) + 4-query spatial attention
    pooling so static background patches are ignored while moving belt/object patches drive `v_hat`.
    """

    def __init__(
        self,
        in_dim: int,
        num_layers: int,
        pool_dim: int = 256,
        num_queries: int = 4,
        num_heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.pool_dim = int(pool_dim)
        self.num_queries = int(num_queries)
        self.num_heads = int(num_heads)
        self.head_dim = self.pool_dim // self.num_heads

        # Mild prior favoring mid-to-late spatiotemporal layers while staying fully learnable across all L layers.
        prior = torch.linspace(-0.5, 0.5, self.num_layers, dtype=torch.float32)
        self.layer_logits = nn.Parameter(prior)
        self.in_norm = nn.LayerNorm(in_dim)
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, self.pool_dim) * 0.02)
        self.kv_proj = nn.Linear(in_dim, 2 * self.pool_dim, bias=False)
        self.out_proj = nn.Linear(self.pool_dim, self.pool_dim, bias=False)
        self.head = nn.Sequential(
            nn.LayerNorm(self.num_queries * self.pool_dim),
            nn.Dropout(dropout),
            nn.Linear(self.num_queries * self.pool_dim, self.pool_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.pool_dim, 1),
        )

    def forward(self, ext_layers: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        """ext_layers: (B, L, N, D) or list of L tensors (B, N, D) -> encoded belt speed (B, 1) FP32."""
        stacked = ext_layers if isinstance(ext_layers, torch.Tensor) else torch.stack(list(ext_layers), dim=1)
        bsz, num_l, seq_len, dim = stacked.shape
        device = stacked.device
        with torch.autocast(device.type, enabled=False):
            # Per-layer RMS normalization + learned scalar depth weighting in FP32
            normed = F.layer_norm(stacked.float(), (dim,))
            w = torch.softmax(self.layer_logits.float(), dim=0).view(1, num_l, 1, 1)
            z = (normed * w).sum(dim=1)  # (B, N, D)
            z = self.in_norm(z)
            k, v = self.kv_proj(z).chunk(2, dim=-1)
            q = self.queries.expand(bsz, -1, -1)
            q = q.view(bsz, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            pooled = F.scaled_dot_product_attention(q, k, v)
            pooled = pooled.transpose(1, 2).reshape(bsz, self.num_queries, self.pool_dim)
            pooled = self.out_proj(pooled).reshape(bsz, self.num_queries * self.pool_dim)
            return self.head(pooled)


class PureTextEncoder(nn.Module):
    """Order-preserving semantic prompt encoder: hashed word/bigram/char-3gram bag + centered BERT (no Task-ID lookup)."""

    def __init__(
        self,
        num_tasks: int,
        dim: int,
        text_embed_dim: int = 768,
        dropout: float = 0.0,
        vocab_size: int = PROMPT_VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.text_embed_dim = int(text_embed_dim)
        self.token_embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.semantic_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(dim, dim),
        )
        nn.init.normal_(self.token_embed.weight, std=0.02)
        with torch.no_grad():
            self.token_embed.weight[0].zero_()
        if self.text_embed_dim > 0:
            self.register_buffer("text_table", torch.zeros(num_tasks, self.text_embed_dim))
            self.register_buffer("text_mean", torch.zeros(self.text_embed_dim))
            self.register_buffer("text_std", torch.ones(self.text_embed_dim))
            self.text_proj = nn.Sequential(
                nn.LayerNorm(self.text_embed_dim),
                nn.Linear(self.text_embed_dim, dim),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(dim, dim),
            )

    @torch.no_grad()
    def set_text_embeddings(
        self, centered: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> None:
        if self.text_embed_dim <= 0:
            return
        if tuple(centered.shape) != tuple(self.text_table.shape):
            raise ValueError(
                f"Expected text embeddings {tuple(self.text_table.shape)}, got {tuple(centered.shape)}"
            )
        self.text_table.copy_(centered.to(self.text_table.device, dtype=self.text_table.dtype))
        self.text_mean.copy_(mean.to(self.text_mean.device, dtype=self.text_mean.dtype))
        self.text_std.copy_(std.to(self.text_std.device, dtype=self.text_std.dtype))

    def forward(
        self,
        task_id: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out: torch.Tensor | None = None
        if self.text_embed_dim > 0:
            emb = self.text_table[task_id] if text_embed is None else text_embed.to(self.text_table.dtype)
            out = self.text_proj(emb)
        if prompt_tokens is not None:
            tok_emb = self.token_embed(prompt_tokens)
            mask = (prompt_tokens != 0).unsqueeze(-1).to(tok_emb.dtype)
            pooled = tok_emb.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            ngram_out = self.semantic_mlp(pooled)
            out = ngram_out if out is None else (out + ngram_out)
        if out is None:
            raise ValueError("PureTextEncoder without text_embed_dim requires prompt_tokens.")
        return out


class SweepV3ActionHead(nn.Module):
    """Compact, anti-overfit Kinematic Flow Action Head with optional LatentVelocityHead (Zero-Oracle)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.horizon = int(config["horizon"])
        self.action_dim = int(config["action_dim"])
        self.state_dim = int(config.get("state_dim", 8))
        self.speed_conditioned = bool(config.get("speed_conditioned", False))
        self.predict_speed = bool(config.get("predict_speed", not self.speed_conditioned))
        self.speed_loss_weight = float(config.get("speed_loss_weight", 0.5))
        self.history_frames = int(config.get("history_frames", 2))
        self.history_stride = int(config.get("history_stride", 4))
        self.delta_joints = bool(config.get("delta_joints", True))
        self.native_video = bool(config.get("native_video", True))
        self.image_size = int(config.get("image_size", 256))
        self.dt = float(config.get("dt", 0.05))
        self.ode_steps = int(config.get("ode_steps", 8))
        self.flow_samples = int(config.get("flow_samples", 4))
        self.vel_loss_weight = float(config.get("vel_loss_weight", 0.2))
        self.text_embed_dim = int(config.get("text_embed_dim", 768))
        self.has_speed_signal = bool(self.speed_conditioned or self.predict_speed)

        in_dim = int(config.get("feature_dim", 1024))
        num_layers = int(config.get("feature_layers", 24))
        ctx_dim = int(config.get("ctx_width", 1024))
        ctx_depth = int(config.get("ctx_depth", 4))
        ctx_heads = int(config.get("ctx_heads", 16))
        ctx_head_dim = ctx_dim // ctx_heads
        ctx_mlp = int(config.get("ctx_mlp_dim", 2752))

        act_dim = int(config.get("act_width", 768))
        act_depth = int(config.get("act_depth", 8))
        act_heads = int(config.get("act_heads", 12))
        act_head_dim = act_dim // act_heads
        act_mlp = int(config.get("act_mlp_dim", 2048))
        dropout = float(config.get("dropout", 0.0))
        grid = int(config.get("grid_size", 16))
        patches = grid * grid

        # 0. Auxiliary / Zero-Oracle Latent Velocity Head directly on frozen exterior motion video latents
        # Only the speed probe uses dropout=0.10 so continuous rectified-flow regression stays crisp.
        self.vel_head = (
            LatentVelocityHead(in_dim, num_layers, pool_dim=256, num_queries=4, num_heads=4, dropout=max(dropout, 0.10))
            if self.predict_speed
            else None
        )
        self._last_speed_mae_cms: torch.Tensor | None = None

        # 1. Order-preserving semantic text (hashed n-grams + centered BERT, no Task-ID) + FP32 Fourier state/speed
        self.prompt_encoder = PureTextEncoder(
            int(config["num_tasks"]),
            ctx_dim,
            text_embed_dim=self.text_embed_dim,
            dropout=dropout,
            vocab_size=int(config.get("prompt_vocab_size", PROMPT_VOCAB_SIZE)),
        )
        self.proprio_fourier = FourierEncoder(self.state_dim, num_freqs=6, max_freq=8.0)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(self.proprio_fourier.out_dim, ctx_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ctx_dim, ctx_dim),
        )
        self.speed_fourier = FourierEncoder(1, num_freqs=6, max_freq=8.0)
        self.speed_mlp = nn.Sequential(
            nn.Linear(self.speed_fourier.out_dim, ctx_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ctx_dim, ctx_dim),
        )

        # 2. Condition-gated multi-layer fusion over frozen JEPA backbone
        self.vision_fuser = DynamicLayerFusion(
            in_dim,
            ctx_dim,
            num_layers,
            num_views=2,
            final_weight=float(config.get("final_layer_weight", 0.7)),
        )
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, ctx_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ctx_dim, ctx_dim),
        )
        self.view_embed = nn.Embedding(2, ctx_dim)

        # Zero-init motion residual: for native_video, prev_ext_layers holds V-JEPA 2 motion tubelet [ext_{t-4}, ext_t]
        # while ext_layers holds sharp [ext_t, ext_t]; for static backbones, prev_ext_layers holds f(ext_{t-4}).
        if self.history_frames >= 2:
            self.motion_norm = nn.LayerNorm(in_dim)
            self.motion_proj = nn.Sequential(nn.Linear(in_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim))
            nn.init.zeros_(self.motion_proj[-1].weight)
            nn.init.zeros_(self.motion_proj[-1].bias)
        else:
            self.motion_norm = None
            self.motion_proj = None

        # 3. Stage A: Compact Context Encoder (515 tokens: 256 ext + 256 wrist + 3 meta [Text, Proprio, Speed])
        ids = torch.arange(patches)
        ext_pos = torch.stack((torch.zeros_like(ids), ids // grid, ids % grid), dim=-1)
        wrist_pos = torch.stack((torch.ones_like(ids), ids // grid, ids % grid), dim=-1)
        meta_pos = torch.tensor([[2, 0, 0], [2, 1, 0], [2, 2, 0]], dtype=torch.long)
        self.register_buffer("ctx_positions", torch.cat((ext_pos, wrist_pos, meta_pos), dim=0), persistent=False)
        self.ctx_rope = RotaryEmbedding(ctx_head_dim)
        self.ctx_layers = nn.ModuleList(
            ContextBlock(ctx_dim, ctx_heads, ctx_head_dim, ctx_mlp, dropout) for _ in range(ctx_depth)
        )
        self.ctx_norm = nn.LayerNorm(ctx_dim)
        self.gradient_checkpointing = False

        # 4. Stage B: Compact KV-Cached Kinematic Flow Action Expert (16 action tokens only)
        self.act_dim = act_dim
        self.ctx_to_act = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, act_dim))
        self.action_in_proj = nn.Sequential(
            nn.Linear(self.action_dim, act_dim), nn.SiLU(), nn.Linear(act_dim, act_dim)
        )
        self.action_queries = nn.Parameter(torch.randn(1, self.horizon, act_dim) * 0.02)
        self.flow_time_embed = FlowTimeEmbedder(act_dim)
        self.kin_fourier = FourierEncoder(3, num_freqs=6, max_freq=8.0)
        self.kin_mlp = nn.Sequential(
            nn.Linear(self.kin_fourier.out_dim, act_dim), nn.SiLU(), nn.Linear(act_dim, act_dim)
        )
        lead_times = torch.arange(1, self.horizon + 1, dtype=torch.float32) * self.dt
        self.register_buffer("lead_times", lead_times, persistent=False)
        h_weights = torch.linspace(1.35, 0.65, self.horizon, dtype=torch.float32)
        h_weights = h_weights / h_weights.mean()
        self.register_buffer("horizon_weights", h_weights, persistent=False)

        self.act_rope = Rope1D(act_head_dim)
        self.act_layers = nn.ModuleList(
            ActionExpertBlock(act_dim, ctx_dim, act_heads, act_head_dim, act_mlp, dropout) for _ in range(act_depth)
        )
        self.final_norm = nn.LayerNorm(act_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(act_dim, 2 * act_dim))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.action_out = nn.Linear(act_dim, self.action_dim)

    def predict_speed_from_layers(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        motion_layers: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.vel_head is None:
            raise RuntimeError("This SweepV3ActionHead was built with predict_speed=False.")
        return self.vel_head(motion_layers if motion_layers is not None else ext_layers)

    def encode_context(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        wrist_layers: torch.Tensor | list[torch.Tensor],
        task_id: torch.Tensor,
        state: torch.Tensor,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prev_ext_layers: torch.Tensor | list[torch.Tensor] | None = None,
        text_embed: torch.Tensor | None = None,
        predicted_speed: torch.Tensor | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        bsz = state.shape[0]
        device = state.device
        if self.speed_conditioned:
            if belt_speed is None:
                raise ValueError("This oracle-speed SweepV3 head requires belt_speed.")
            belt_speed_val = belt_speed.float().reshape(bsz, 1)
        elif self.predict_speed:
            # Zero-Oracle mode: NEVER read ground-truth belt_speed; use latent-predicted speed (or EMA override).
            motion_src = prev_ext_layers if prev_ext_layers is not None else ext_layers
            v_hat = self.vel_head(motion_src) if predicted_speed is None else predicted_speed.float().reshape(bsz, 1)
            belt_speed_val = v_hat.clamp(-1.3, 1.3)
        else:
            belt_speed_val = torch.zeros(bsz, 1, device=device, dtype=torch.float32)

        with torch.autocast(device.type, enabled=False):
            task_vec = self.prompt_encoder(task_id, prompt_tokens, text_embed=text_embed).float()
            proprio_vec = self.proprio_mlp(self.proprio_fourier(state.float()))
            speed_vec = self.speed_mlp(self.speed_fourier(belt_speed_val))
            cond_vec = task_vec + proprio_vec + speed_vec

            w_ext = self.vision_fuser.weights_for(cond_vec, view_id=0)
            w_wrist = self.vision_fuser.weights_for(cond_vec, view_id=1)
            ext_fused = self.vision_fuser.fuse(ext_layers, w_ext)
            wrist_fused = self.vision_fuser.fuse(wrist_layers, w_wrist)
            delta_ext = None
            if self.motion_proj is not None and prev_ext_layers is not None:
                motion_fused = self.vision_fuser.fuse(prev_ext_layers, w_ext)
                delta_ext = (motion_fused - ext_fused) if self.native_video else (ext_fused - motion_fused)

        ext_tok = self.vision_proj(ext_fused) + self.view_embed.weight[0].view(1, 1, -1)
        wrist_tok = self.vision_proj(wrist_fused) + self.view_embed.weight[1].view(1, 1, -1)
        if delta_ext is not None and self.motion_proj is not None and self.motion_norm is not None:
            ext_tok = ext_tok + self.motion_proj(self.motion_norm(delta_ext))

        task_tok = task_vec.to(ext_tok.dtype).unsqueeze(1)
        proprio_tok = proprio_vec.to(ext_tok.dtype).unsqueeze(1)
        speed_tok = speed_vec.to(ext_tok.dtype).unsqueeze(1)

        ctx = torch.cat((ext_tok, wrist_tok, task_tok, proprio_tok, speed_tok), dim=1)
        ctx_cond = cond_vec.to(ext_tok.dtype).unsqueeze(1)
        for block in self.ctx_layers:
            if self.training and self.gradient_checkpointing:
                ctx = checkpoint(block, ctx, ctx_cond, self.ctx_positions, self.ctx_rope, use_reentrant=False)
            else:
                ctx = block(ctx, ctx_cond, self.ctx_positions, self.ctx_rope)
        memory = self.ctx_norm(ctx)
        kv_cache = [layer.cross_attn.project_kv(memory) for layer in self.act_layers]

        with torch.autocast(device.type, enabled=False):
            t_grid = self.lead_times.view(1, self.horizon, 1).expand(bsz, -1, -1)
            v_enc = belt_speed_val.view(bsz, 1, 1).expand(-1, self.horizon, -1)
            v_mps = (v_enc * 0.15 + 0.25) if self.has_speed_signal else torch.zeros_like(v_enc)
            disp = v_mps * t_grid
            kin_in = torch.cat((t_grid, v_enc, disp), dim=-1)
            kin_cond = self.kin_mlp(self.kin_fourier(kin_in))
        base_act_cond = self.ctx_to_act(ctx_cond) + kin_cond.to(memory.dtype)
        return kv_cache, base_act_cond

    def predict_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        base_act_cond: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x_tau.shape[0]
        with torch.autocast(x_tau.device.type, enabled=False):
            tau_emb = self.flow_time_embed(tau.float().reshape(bsz, 1)).unsqueeze(1)
        act_cond = base_act_cond + tau_emb.to(base_act_cond.dtype)
        h = self.action_in_proj(x_tau.to(base_act_cond.dtype)) + self.action_queries.to(base_act_cond.dtype)
        for layer, (k_ctx, v_ctx) in zip(self.act_layers, kv_cache):
            h = layer(h, act_cond, k_ctx, v_ctx, self.act_rope)
        shift, scale = self.final_adaLN(act_cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + scale) + shift
        with torch.autocast(h.device.type, enabled=False):
            return self.action_out(h.float())

    def compute_flow_loss(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        wrist_layers: torch.Tensor | list[torch.Tensor],
        task_id: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        valid: torch.Tensor,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prev_ext_layers: torch.Tensor | list[torch.Tensor] | None = None,
        text_embed: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        flow_samples: int | None = None,
    ) -> torch.Tensor:
        motion_src = prev_ext_layers if prev_ext_layers is not None else ext_layers
        v_pred = self.vel_head(motion_src) if self.vel_head is not None else None
        kv_cache, base_act_cond = self.encode_context(
            ext_layers, wrist_layers, task_id, state,
            belt_speed=(belt_speed if self.speed_conditioned else None),
            prompt_tokens=prompt_tokens,
            prev_ext_layers=prev_ext_layers,
            text_embed=text_embed,
            predicted_speed=v_pred,
        )
        k_samples = self.flow_samples if flow_samples is None else int(flow_samples)
        bsz = actions.shape[0]
        if k_samples > 1:
            kv_rep = [(k.repeat_interleave(k_samples, dim=0), v.repeat_interleave(k_samples, dim=0))
                      for k, v in kv_cache]
            cond_rep = base_act_cond.repeat_interleave(k_samples, dim=0)
            target = actions.float().repeat_interleave(k_samples, dim=0)
            valid_rep = valid.repeat_interleave(k_samples, dim=0)
        else:
            kv_rep, cond_rep, target, valid_rep = kv_cache, base_act_cond, actions.float(), valid

        tau = torch.sigmoid(torch.randn(bsz * k_samples, 1, 1, device=target.device, dtype=torch.float32))
        tau = tau.clamp(1e-3, 1.0 - 1e-3)
        noise = torch.randn_like(target)
        x_tau = (1.0 - tau) * noise + tau * target
        v_target = target - noise
        v_flow_pred = self.predict_velocity(x_tau, tau.squeeze(-1), kv_rep, cond_rep)

        h_w = self.horizon_weights.view(1, self.horizon, 1)
        weights = valid_rep.float() * h_w
        flow_err = F.smooth_l1_loss(v_flow_pred, v_target, beta=0.1, reduction="none")
        weights_exp = weights.expand_as(flow_err)
        total = ((flow_err * weights_exp).sum((-2, -1)) / weights_exp.sum((-2, -1)).clamp_min(1.0)).mean()

        if self.vel_loss_weight > 0.0 and self.horizon >= 2:
            a_hat = x_tau + (1.0 - tau) * v_flow_pred
            vel_err = ((a_hat[:, 1:] - a_hat[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs()
            vel_valid = (valid_rep[:, 1:] & valid_rep[:, :-1]).float() * tau
            vel_valid_exp = vel_valid.expand_as(vel_err)
            vel_loss = ((vel_err * vel_valid_exp).sum((-2, -1)) / vel_valid_exp.sum((-2, -1)).clamp_min(1.0)).mean()
            total = total + self.vel_loss_weight * vel_loss

        if v_pred is not None and belt_speed is not None and self.speed_loss_weight > 0.0:
            v_gt = belt_speed.float().reshape(bsz, 1)
            mask = (
                has_prev.float().reshape(bsz, 1)
                if has_prev is not None
                else torch.ones_like(v_gt)
            )
            denom = mask.sum().clamp_min(1.0)
            # Only supervise LatentVelocityHead on genuine motion pairs (prev_ext != ext_t).
            sp_err = F.smooth_l1_loss(v_pred, v_gt, beta=0.05, reduction="none") * mask
            speed_loss = sp_err.sum() / denom
            total = total + self.speed_loss_weight * speed_loss
            with torch.no_grad():
                # Convert encoded delta (1.0 = 0.15 m/s = 15 cm/s) to cm/s without CPU sync (torch.compile-friendly).
                mae_enc = ((v_pred.detach() - v_gt).abs() * mask).sum() / denom
                self._last_speed_mae_cms = mae_enc * 15.0
        return total

    @torch.inference_mode()
    def sample_actions(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        wrist_layers: torch.Tensor | list[torch.Tensor],
        task_id: torch.Tensor,
        state: torch.Tensor,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prev_ext_layers: torch.Tensor | list[torch.Tensor] | None = None,
        text_embed: torch.Tensor | None = None,
        predicted_speed: torch.Tensor | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        kv_cache, base_act_cond = self.encode_context(
            ext_layers, wrist_layers, task_id, state, belt_speed, prompt_tokens, prev_ext_layers,
            text_embed=text_embed, predicted_speed=predicted_speed,
        )
        steps = self.ode_steps if ode_steps is None else int(ode_steps)
        bsz = state.shape[0]
        if deterministic:
            x = torch.zeros(bsz, self.horizon, self.action_dim, device=state.device, dtype=torch.float32)
        else:
            x = torch.randn(
                (bsz, self.horizon, self.action_dim),
                device=state.device,
                dtype=torch.float32,
                generator=generator,
            )
        u = torch.linspace(0.0, 1.0, steps + 1, device=state.device, dtype=torch.float32)
        schedule = 1.0 - (1.0 - u).pow(1.25)
        for i in range(steps):
            t0 = schedule[i]
            t1 = schedule[i + 1]
            dt = t1 - t0
            tau0 = torch.full((bsz, 1), float(t0), device=state.device, dtype=torch.float32)
            v0 = self.predict_velocity(x, tau0, kv_cache, base_act_cond)
            if i + 1 < steps:
                tau_mid = torch.full((bsz, 1), float(t0 + 0.5 * dt), device=state.device, dtype=torch.float32)
                v_mid = self.predict_velocity(x + 0.5 * dt * v0, tau_mid, kv_cache, base_act_cond)
                x = x + dt * v_mid
            else:
                x = x + dt * v0
        return x

    def forward(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        wrist_layers: torch.Tensor | list[torch.Tensor],
        task_id: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prev_ext_layers: torch.Tensor | list[torch.Tensor] | None = None,
        text_embed: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        predicted_speed: torch.Tensor | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if actions is not None and valid is not None:
            return self.compute_flow_loss(
                ext_layers, wrist_layers, task_id, state, actions, valid,
                belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
                text_embed=text_embed, has_prev=has_prev,
            )
        return self.sample_actions(
            ext_layers, wrist_layers, task_id, state,
            belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
            text_embed=text_embed, predicted_speed=predicted_speed,
            ode_steps=ode_steps, generator=generator, deterministic=deterministic,
        )


class KineFlowFARv3(nn.Module):
    """Full KineFlow-FAR v3 pairing a frozen native-video V-JEPA 2 (or static JEPA) encoder with SweepV3ActionHead."""

    def __init__(self, encoder: nn.Module, model_config: dict) -> None:
        super().__init__()
        self.head = SweepV3ActionHead(model_config)
        self.encoder = encoder.requires_grad_(False).eval()
        self.native_video = bool(model_config.get("native_video", getattr(encoder, "native_video", False)))

    def train(self, mode: bool = True) -> "KineFlowFARv3":
        super().train(mode)
        self.encoder.eval()
        return self

    def _encode_views(
        self, views: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, num_views = views.shape[:2]
        if self.native_video:
            # views = [ext_t, wrist_t, ext_{t-stride}, (optional) wrist_{t-stride}]
            # Disentangle sharp current-instant spatial state from native 2-frame motion dynamics in ONE V-JEPA 2 pass.
            ext_sharp = views[:, 0:1].expand(-1, 2, -1, -1, -1)
            wrist_sharp = views[:, 1:2].expand(-1, 2, -1, -1, -1)
            if num_views >= 3:
                ext_motion = torch.stack((views[:, 2], views[:, 0]), dim=1)
                clips = torch.cat((ext_sharp, wrist_sharp, ext_motion), dim=0)  # (3B, 2, 3, H, W)
                with torch.no_grad(), torch.autocast(views.device.type, enabled=False):
                    features = self.encoder(clips)
                stacked = torch.stack(features, dim=1)  # (3B, L, 256, D)
                ext_layers = stacked[:bsz]
                wrist_layers = stacked[bsz : 2 * bsz]
                motion_layers = stacked[2 * bsz :]
                return ext_layers, wrist_layers, motion_layers
            clips = torch.cat((ext_sharp, wrist_sharp), dim=0)  # (2B, 2, 3, H, W)
            with torch.no_grad(), torch.autocast(views.device.type, enabled=False):
                features = self.encoder(clips)
            stacked = torch.stack(features, dim=1)  # (2B, L, 256, D)
            return stacked[:bsz], stacked[bsz:], None

        flat = views.reshape(bsz * num_views, *views.shape[2:])
        with torch.no_grad(), torch.autocast(views.device.type, enabled=False):
            features = self.encoder(flat)
        stacked = torch.stack(features, dim=1).view(bsz, num_views, len(features), *features[0].shape[1:])
        ext_layers = stacked[:, 0]
        wrist_layers = stacked[:, 1]
        prev_ext_layers = stacked[:, 2] if num_views >= 3 else None
        return ext_layers, wrist_layers, prev_ext_layers

    def forward(
        self,
        views: torch.Tensor,
        task_id: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        has_prev: torch.Tensor | None = None,
        predicted_speed: torch.Tensor | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        ext_layers, wrist_layers, prev_ext_layers = self._encode_views(views)
        return self.head(
            ext_layers, wrist_layers, task_id, state,
            actions=actions, valid=valid,
            belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
            text_embed=text_embed, has_prev=has_prev, predicted_speed=predicted_speed,
            ode_steps=ode_steps, generator=generator, deterministic=deterministic,
        )
