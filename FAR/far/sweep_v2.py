"""KineFlow-FAR (sweep_v2): Dual-view kinematic flow-matching architecture for SWEEP-Bench.

Key architectural breakthroughs over vanilla FAR:
1. Full-resolution dual-view perception (224x224 exterior + 224x224 wrist = 512 tokens,
   2x horizontal resolution along the conveyor belt with zero aspect-ratio distortion).
2. Optional 2-frame temporal motion-residual fusion (`f(ext_t) - f(ext_{t-dt})`) folded into
   exterior tokens plus a global motion summary token (captures belt & object velocity visually
   without bloating transformer sequence length).
3. Condition-gated multi-layer vision fusion (`DynamicLayerFusion`) so each view/task/speed
   dynamically blends shallow geometric and deep semantic ViT features.
4. Hybrid semantic prompt encoder (word + char-trigram hashed EmbeddingBag + task residual)
   sharing object/color/action semantics across all 387+ SWEEP-Bench tasks.
5. Dedicated Fourier-encoded proprioception & belt-speed tokens fed into a decoupled 4-layer
   Context Encoder whose Cross-Attention KV pairs are computed ONCE and cached.
6. Lightweight 8-layer KV-cached Flow-Matching Action Expert operating only on the H action
   tokens with per-horizon kinematic lead-time conditioning (`v, k*dt, v*k*dt`), bidirectional
   action self-attention, SwiGLU FFNs, residual delta-joint targets, and multi-timestep training.
"""

from __future__ import annotations

import math
import re
import zlib

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RotaryEmbedding


PROMPT_VOCAB_SIZE = 4096
MAX_PROMPT_TOKENS = 64
_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_prompt(text: str, vocab_size: int = PROMPT_VOCAB_SIZE, max_tokens: int = MAX_PROMPT_TOKENS) -> list[int]:
    """Deterministically hash prompt words, bigrams, and char 3-grams into 1..vocab_size-1 (0=pad)."""
    words = _WORD_RE.findall((text or "").lower())
    feats: list[str] = []
    for w in words:
        feats.append(f"w:{w}")
    for a, b in zip(words, words[1:]):
        feats.append(f"b:{a}_{b}")
    for w in words:
        if len(w) >= 3:
            padded = f"<{w}>"
            for i in range(len(padded) - 2):
                feats.append(f"c:{padded[i:i + 3]}")
    seen: set[int] = set()
    ids: list[int] = []
    buckets = vocab_size - 1
    for feat in feats:
        idx = (zlib.crc32(feat.encode("utf-8")) % buckets) + 1
        if idx not in seen:
            seen.add(idx)
            ids.append(idx)
            if len(ids) >= max_tokens:
                break
    if len(ids) < max_tokens:
        ids.extend([0] * (max_tokens - len(ids)))
    return ids


class FourierEncoder(nn.Module):
    """Multi-frequency sinusoidal positional encoding for continuous proprioception and kinematics."""

    def __init__(self, in_dim: int, num_freqs: int = 8, max_freq: float = 16.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = in_dim * (1 + 2 * num_freqs)
        freqs = torch.logspace(0.0, math.log10(max_freq), num_freqs) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        phases = x_f.unsqueeze(-1) * self.freqs
        return torch.cat((x_f, phases.sin().flatten(-2), phases.cos().flatten(-2)), dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(self.drop(F.silu(gate) * val)))


class Rope1D(nn.Module):
    """1D Rotary embedding for the action horizon tokens."""

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for 1D RoPE.")
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim)),
                             persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = q.shape[2]
        pos = torch.arange(length, device=q.device, dtype=torch.float32)
        phase = torch.outer(pos, self.inv_freq)
        phase = torch.cat((phase, phase), dim=-1)[None, None]
        cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            a, b = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-b, a), dim=-1) * sin

        return rotate(q), rotate(k)


class _ResConvBlock(nn.Module):
    """Lightweight pre-activation-style residual conv block for sub-patch visual details."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False), nn.GroupNorm(8, out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class HighResDetailBranch(nn.Module):
    """End-to-end trainable spatial CNN stem (224->112->56->28->16x16) complementing frozen ViT-H/14 patches.

    Preserves sub-patch edges, tiny colored buttons, narrow kit slots, and fragile shell contours
    that frozen 14px ViT patches blur out, without increasing transformer token count.
    """

    def __init__(self, ctx_dim: int, grid_size: int = 16, history_frames: int = 2) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.history_frames = history_frames
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            _ResConvBlock(64, 128, stride=2),
            _ResConvBlock(128, 256, stride=2),
            _ResConvBlock(256, 256, stride=1),
            nn.Conv2d(256, 384, kernel_size=1, bias=False),
            nn.GroupNorm(16, 384),
            nn.SiLU(),
        )
        self.ext_proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim))
        self.wrist_proj = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim))
        nn.init.normal_(self.ext_proj[-1].weight, std=0.01)
        nn.init.zeros_(self.ext_proj[-1].bias)
        nn.init.normal_(self.wrist_proj[-1].weight, std=0.01)
        nn.init.zeros_(self.wrist_proj[-1].bias)
        if history_frames >= 2:
            self.motion_proj = nn.Sequential(
                nn.LayerNorm(384), nn.Linear(384, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim)
            )
            nn.init.zeros_(self.motion_proj[-1].weight)
            nn.init.zeros_(self.motion_proj[-1].bias)

    def forward(self, views: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # views: (B, V, 3, 224, 224) -> returns (ext_detail, wrist_detail) each (B, grid*grid, ctx_dim)
        bsz, num_views = views.shape[:2]
        flat = views.reshape(bsz * num_views, *views.shape[2:]).to(self.stem[0].weight.dtype)
        feat = self.stem(flat)
        feat = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        tokens = feat.flatten(2).transpose(1, 2).reshape(bsz, num_views, self.grid_size * self.grid_size, 384)
        ext_f = tokens[:, 0]
        wrist_f = tokens[:, 1]
        ext_out = self.ext_proj(ext_f)
        if self.history_frames >= 2 and num_views >= 3:
            ext_out = ext_out + self.motion_proj(ext_f - tokens[:, 2])
        wrist_out = self.wrist_proj(wrist_f)
        return ext_out, wrist_out


def encode_prompts_bert(
    prompts: list[str],
    model_name: str = "google-bert/bert-base-uncased",
    *,
    local_files_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode prompt list with frozen local BERT and center across tasks so boilerplate cancels out.

    Returns (centered_embeds [N, 768], raw_mean [768], raw_std [768]).
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).eval()
    chunks: list[torch.Tensor] = []
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            inp = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
            hidden = encoder(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            chunks.append(pooled.float().cpu())
    raw = torch.cat(chunks, dim=0)
    mean = raw.mean(dim=0)
    std = raw.std(dim=0, unbiased=False).clamp_min(1e-4)
    centered = (raw - mean) / std
    return centered, mean, std


class PromptEncoder(nn.Module):
    """Self-contained semantic prompt encoder + optional pretrained BERT table + per-task residual."""

    def __init__(
        self,
        num_tasks: int,
        dim: int,
        vocab_size: int = PROMPT_VOCAB_SIZE,
        text_embed_dim: int = 0,
    ) -> None:
        super().__init__()
        self.text_embed_dim = int(text_embed_dim)
        self.token_embed = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.semantic_mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.task_embed = nn.Embedding(num_tasks, dim)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        with torch.no_grad():
            self.token_embed.weight[0].zero_()
        nn.init.normal_(self.task_embed.weight, std=0.02)
        if self.text_embed_dim > 0:
            self.register_buffer("text_table", torch.zeros(num_tasks, self.text_embed_dim))
            self.register_buffer("text_mean", torch.zeros(self.text_embed_dim))
            self.register_buffer("text_std", torch.ones(self.text_embed_dim))
            self.text_proj = nn.Sequential(
                nn.LayerNorm(self.text_embed_dim),
                nn.Linear(self.text_embed_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )

    def set_text_embeddings(self, centered: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.text_embed_dim <= 0:
            raise ValueError("PromptEncoder was initialized with text_embed_dim=0.")
        if tuple(centered.shape) != tuple(self.text_table.shape):
            raise ValueError(f"Expected text_table {tuple(self.text_table.shape)}, got {tuple(centered.shape)}")
        with torch.no_grad():
            self.text_table.copy_(centered.to(self.text_table))
            self.text_mean.copy_(mean.to(self.text_mean))
            self.text_std.copy_(std.to(self.text_std))

    def forward(
        self,
        task_id: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.task_embed(task_id)
        if prompt_tokens is not None:
            mask = (prompt_tokens != 0).unsqueeze(-1)
            emb = self.token_embed(prompt_tokens) * mask
            pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            out = out + self.semantic_mlp(pooled)
        if self.text_embed_dim > 0:
            vec = text_embed if text_embed is not None else self.text_table[task_id]
            out = out + self.text_proj(vec.to(out.dtype))
        return out


class DynamicLayerFusion(nn.Module):
    """Per-view, condition-gated fusion over frozen ViT feature hierarchy."""

    def __init__(self, in_dim: int, cond_dim: int, layers: int, num_views: int = 2, final_weight: float = 0.7) -> None:
        super().__init__()
        self.layers = layers
        self.pre_fusion_norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.layer_logits = nn.Parameter(torch.zeros(num_views, layers, in_dim))
        with torch.no_grad():
            self.layer_logits[:, -1].fill_(math.log(final_weight * (layers - 1) / (1.0 - final_weight)))
        self.cond_gate = nn.Linear(cond_dim, num_views * layers)
        nn.init.zeros_(self.cond_gate.weight)
        nn.init.zeros_(self.cond_gate.bias)
        self.post_fusion_norm = nn.LayerNorm(in_dim)
        self.num_views = num_views

    def weights_for(self, cond: torch.Tensor, view_id: int) -> torch.Tensor:
        # cond: (B, cond_dim) -> weights: (B, layers, in_dim)
        bias = self.cond_gate(cond.float()).view(cond.shape[0], self.num_views, self.layers)[:, view_id]
        logits = self.layer_logits[view_id].float().unsqueeze(0) + bias.unsqueeze(-1)
        return logits.softmax(dim=1)

    def fuse(self, features: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...], weights: torch.Tensor) -> torch.Tensor:
        if isinstance(features, torch.Tensor):
            stacked = features
        else:
            if len(features) != self.layers:
                raise ValueError(f"Expected {self.layers} feature layers, got {len(features)}.")
            stacked = torch.stack(features, dim=1)
        if stacked.shape[1] != self.layers:
            raise ValueError(f"Expected {self.layers} feature layers, got {stacked.shape[1]}.")
        # LayerNorm computes stats in FP32 internally even on bf16 inputs; fuse weighted sum in FP32 without huge FP32 copies.
        normed = self.pre_fusion_norm(stacked)
        w = weights.unsqueeze(2).to(normed.dtype)
        fused = (normed * w).sum(dim=1, dtype=torch.float32)
        return self.post_fusion_norm(fused)


class ContextBlock(nn.Module):
    """Bidirectional self-attention block with 3D RoPE, QK-RMSNorm, AdaLN, and SwiGLU."""

    def __init__(self, dim: int, heads: int, head_dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, mlp_dim, dropout)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, positions: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale1) + shift1
        bsz, length, _ = h.shape
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = self.norm_q(q.view(bsz, length, self.heads, self.head_dim)).transpose(1, 2)
        k = self.norm_k(k.view(bsz, length, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, length, self.heads, self.head_dim).transpose(1, 2)
        q, k = rope(q, k, positions)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + gate1 * self.to_out(attn.transpose(1, 2).reshape(bsz, length, -1))
        x = x + gate2 * self.mlp(self.norm2(x) * (1.0 + scale2) + shift2)
        return x


class CrossAttentionKV(nn.Module):
    """Cross-attention with explicit precomputable/cacheable (K, V) from the context memory."""

    def __init__(self, act_dim: int, ctx_dim: int, heads: int, head_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.to_q = nn.Linear(act_dim, inner, bias=False)
        self.to_kv = nn.Linear(ctx_dim, 2 * inner, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_out = nn.Sequential(nn.Linear(inner, act_dim, bias=False), nn.Dropout(dropout))

    def project_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, mem_len, _ = memory.shape
        k, v = self.to_kv(memory).chunk(2, dim=-1)
        k = self.norm_k(k.view(bsz, mem_len, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, mem_len, self.heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor) -> torch.Tensor:
        bsz, length, _ = x.shape
        q = self.norm_q(self.to_q(x).view(bsz, length, self.heads, self.head_dim)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k_ctx, v_ctx, dropout_p=self.dropout if self.training else 0.0)
        return self.to_out(out.transpose(1, 2).reshape(bsz, length, -1))


class ActionExpertBlock(nn.Module):
    """Action-only block: Per-horizon AdaLN + Bidirectional Self-Attn + KV-Cached Cross-Attn + SwiGLU."""

    def __init__(self, act_dim: int, ctx_dim: int, heads: int, head_dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(act_dim, elementwise_affine=False, eps=1e-6)
        self.to_qkv = nn.Linear(act_dim, 3 * inner, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_out = nn.Sequential(nn.Linear(inner, act_dim, bias=False), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(act_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttentionKV(act_dim, ctx_dim, heads, head_dim, dropout)
        self.norm3 = nn.LayerNorm(act_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(act_dim, mlp_dim, dropout)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(act_dim, 9 * act_dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        rope1d: Rope1D,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.adaLN(cond).chunk(9, dim=-1)
        h = self.norm1(x) * (1.0 + sc1) + s1
        bsz, length, _ = h.shape
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = self.norm_q(q.view(bsz, length, self.heads, self.head_dim)).transpose(1, 2)
        k = self.norm_k(k.view(bsz, length, self.heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, length, self.heads, self.head_dim).transpose(1, 2)
        q, k = rope1d(q, k)
        self_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g1 * self.to_out(self_out.transpose(1, 2).reshape(bsz, length, -1))
        x = x + g2 * self.cross_attn(self.norm2(x) * (1.0 + sc2) + s2, k_ctx, v_ctx)
        x = x + g3 * self.mlp(self.norm3(x) * (1.0 + sc3) + s3)
        return x


class FlowTimeEmbedder(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fourier = FourierEncoder(1, num_freqs=32, max_freq=64.0)
        self.net = nn.Sequential(nn.Linear(self.fourier.out_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.net(self.fourier(tau))


class SweepV2ActionHead(nn.Module):
    """Decoupled Context-Encoder + KV-Cached Kinematic Flow-Matching Action Expert."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.horizon = int(config["horizon"])
        self.action_dim = int(config["action_dim"])
        self.state_dim = int(config.get("state_dim", 8))
        self.speed_conditioned = bool(config.get("speed_conditioned", True))
        self.history_frames = int(config.get("history_frames", 2))
        self.history_stride = int(config.get("history_stride", 4))
        self.delta_joints = bool(config.get("delta_joints", True))
        self.dt = float(config.get("dt", 0.05))
        self.ode_steps = int(config.get("ode_steps", 8))
        self.flow_samples = int(config.get("flow_samples", 4))
        self.vel_loss_weight = float(config.get("vel_loss_weight", 0.2))

        in_dim = int(config.get("feature_dim", config.get("width", 1280)))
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

        # Conditioning encoders
        self.text_embed_dim = int(config.get("text_embed_dim", 0))
        self.use_detail_branch = bool(config.get("detail_branch", False))
        self.prompt_encoder = PromptEncoder(
            int(config["num_tasks"]),
            ctx_dim,
            vocab_size=int(config.get("prompt_vocab_size", PROMPT_VOCAB_SIZE)),
            text_embed_dim=self.text_embed_dim,
        )
        self.detail_branch = (
            HighResDetailBranch(ctx_dim, grid_size=grid, history_frames=self.history_frames)
            if self.use_detail_branch
            else None
        )
        self.proprio_fourier = FourierEncoder(self.state_dim, num_freqs=6, max_freq=8.0)
        self.proprio_mlp = nn.Sequential(
            nn.Linear(self.proprio_fourier.out_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim),
        )
        self.speed_fourier = FourierEncoder(1, num_freqs=6, max_freq=8.0)
        self.speed_mlp = nn.Sequential(
            nn.Linear(self.speed_fourier.out_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim),
        )

        # Vision fusion + dual-view projection + optional 2-frame motion residual
        self.vision_fuser = DynamicLayerFusion(in_dim, ctx_dim, int(config["feature_layers"]),
                                               num_views=2, final_weight=float(config.get("final_layer_weight", 0.7)))
        self.vision_proj = nn.Sequential(nn.Linear(in_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim))
        self.view_embed = nn.Embedding(2, ctx_dim)
        if self.history_frames >= 2:
            self.motion_norm = nn.LayerNorm(in_dim)
            self.motion_proj = nn.Sequential(nn.Linear(in_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim))
            nn.init.zeros_(self.motion_proj[-1].weight)
            nn.init.zeros_(self.motion_proj[-1].bias)
            self.motion_summary_proj = nn.Sequential(
                nn.LayerNorm(2 * in_dim), nn.Linear(2 * in_dim, ctx_dim), nn.SiLU(), nn.Linear(ctx_dim, ctx_dim),
            )
            nn.init.zeros_(self.motion_summary_proj[-1].weight)
            nn.init.zeros_(self.motion_summary_proj[-1].bias)

        self.register_token = nn.Parameter(torch.randn(1, 1, ctx_dim) * 0.02)

        # 3D RoPE positions for 516 context tokens: 256 ext + 256 wrist + 4 semantic/kinematic tokens
        ids = torch.arange(patches)
        ext_pos = torch.stack((torch.zeros_like(ids), ids // grid, ids % grid), dim=-1)
        wrist_pos = torch.stack((torch.ones_like(ids), ids // grid, ids % grid), dim=-1)
        meta_pos = torch.tensor([[2, 0, 0], [2, 1, 0], [2, 2, 0], [2, 3, 0]], dtype=torch.long)
        self.register_buffer("ctx_positions", torch.cat((ext_pos, wrist_pos, meta_pos), dim=0), persistent=False)
        self.ctx_rope = RotaryEmbedding(ctx_head_dim)
        self.ctx_layers = nn.ModuleList(
            ContextBlock(ctx_dim, ctx_heads, ctx_head_dim, ctx_mlp, dropout) for _ in range(ctx_depth)
        )
        self.ctx_norm = nn.LayerNorm(ctx_dim)
        self.gradient_checkpointing = False

        # KV-Cached Flow-Matching Action Expert
        self.act_dim = act_dim
        self.ctx_to_act = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, act_dim))
        self.action_in_proj = nn.Sequential(nn.Linear(self.action_dim, act_dim), nn.SiLU(), nn.Linear(act_dim, act_dim))
        self.action_queries = nn.Parameter(torch.randn(1, self.horizon, act_dim) * 0.02)
        self.flow_time_embed = FlowTimeEmbedder(act_dim)
        # Kinematic lead-time features per horizon step k: [t_k, v_encoded, v_mps * t_k]
        self.kin_fourier = FourierEncoder(3, num_freqs=6, max_freq=8.0)
        self.kin_mlp = nn.Sequential(
            nn.Linear(self.kin_fourier.out_dim, act_dim), nn.SiLU(), nn.Linear(act_dim, act_dim),
        )
        lead_times = (torch.arange(1, self.horizon + 1, dtype=torch.float32) * self.dt)
        self.register_buffer("lead_times", lead_times, persistent=False)
        # Gentle front-loaded horizon weights emphasizing the executed replan prefix while keeping full lookahead.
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

    def encode_context(
        self,
        ext_layers: torch.Tensor | list[torch.Tensor],
        wrist_layers: torch.Tensor | list[torch.Tensor],
        task_id: torch.Tensor,
        state: torch.Tensor,
        belt_speed: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prev_ext_layers: torch.Tensor | list[torch.Tensor] | None = None,
        views: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Run Context Encoder ONCE and return cached Cross-Attention (K, V) per Action Expert layer + action cond."""
        bsz = state.shape[0]
        device = state.device
        if self.speed_conditioned and belt_speed is None:
            raise ValueError("This SweepV2 head requires belt_speed.")
        if not self.speed_conditioned:
            belt_speed_val = torch.zeros(bsz, 1, device=device, dtype=torch.float32)
        else:
            belt_speed_val = belt_speed.float().reshape(bsz, 1)

        # High-precision FP32 encoding of continuous proprioception & belt speed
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
            if self.history_frames >= 2 and prev_ext_layers is not None:
                prev_fused = self.vision_fuser.fuse(prev_ext_layers, w_ext)
                delta_ext = ext_fused - prev_fused

        ext_tok = self.vision_proj(ext_fused) + self.view_embed.weight[0].view(1, 1, -1)
        wrist_tok = self.vision_proj(wrist_fused) + self.view_embed.weight[1].view(1, 1, -1)
        if self.detail_branch is not None:
            if views is None:
                raise ValueError("This SweepV2 head uses detail_branch=True and requires raw RGB views.")
            ext_detail, wrist_detail = self.detail_branch(views)
            ext_tok = ext_tok + ext_detail.to(ext_tok.dtype)
            wrist_tok = wrist_tok + wrist_detail.to(wrist_tok.dtype)
        speed_tok_vec = speed_vec.to(ext_tok.dtype)
        if delta_ext is not None:
            ext_tok = ext_tok + self.motion_proj(self.motion_norm(delta_ext))
            motion_pool = torch.cat((delta_ext.mean(dim=1), delta_ext.abs().mean(dim=1)), dim=-1)
            speed_tok_vec = speed_tok_vec + self.motion_summary_proj(motion_pool).to(ext_tok.dtype)

        task_tok = task_vec.to(ext_tok.dtype).unsqueeze(1)
        proprio_tok = proprio_vec.to(ext_tok.dtype).unsqueeze(1)
        speed_tok = speed_tok_vec.unsqueeze(1)
        reg_tok = self.register_token.to(ext_tok.dtype).expand(bsz, -1, -1)

        ctx = torch.cat((ext_tok, wrist_tok, task_tok, proprio_tok, speed_tok, reg_tok), dim=1)
        ctx_cond = (cond_vec.to(ext_tok.dtype) + (speed_tok_vec - speed_vec.to(ext_tok.dtype))).unsqueeze(1)
        for block in self.ctx_layers:
            if self.training and self.gradient_checkpointing:
                ctx = checkpoint(block, ctx, ctx_cond, self.ctx_positions, self.ctx_rope, use_reentrant=False)
            else:
                ctx = block(ctx, ctx_cond, self.ctx_positions, self.ctx_rope)
        memory = self.ctx_norm(ctx)
        kv_cache = [layer.cross_attn.project_kv(memory) for layer in self.act_layers]

        # Build per-horizon kinematic conditioning (B, H, act_dim) in FP32
        with torch.autocast(device.type, enabled=False):
            t_grid = self.lead_times.view(1, self.horizon, 1).expand(bsz, -1, -1)
            v_enc = belt_speed_val.view(bsz, 1, 1).expand(-1, self.horizon, -1)
            v_mps = (v_enc * 0.15 + 0.25) if self.speed_conditioned else torch.zeros_like(v_enc)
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
        """Predict Rectified Flow velocity u = a - eps for noisy actions x_tau using cached Context KV."""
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
        views: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        flow_samples: int | None = None,
    ) -> torch.Tensor:
        """Compute multi-timestep horizon-weighted Rectified Flow + velocity-consistency loss."""
        kv_cache, base_act_cond = self.encode_context(
            ext_layers, wrist_layers, task_id, state, belt_speed, prompt_tokens, prev_ext_layers,
            views=views, text_embed=text_embed,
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

        # Logit-normal timestep sampling (SD3-style) focusing capacity on trajectory formation while covering tails.
        tau = torch.sigmoid(torch.randn(bsz * k_samples, 1, 1, device=target.device, dtype=torch.float32))
        tau = tau.clamp(1e-3, 1.0 - 1e-3)
        noise = torch.randn_like(target)
        x_tau = (1.0 - tau) * noise + tau * target
        v_target = target - noise
        v_pred = self.predict_velocity(x_tau, tau.squeeze(-1), kv_rep, cond_rep)

        # Horizon-weighted Smooth-L1 (Huber) flow matching loss
        h_w = self.horizon_weights.view(1, self.horizon, 1)
        weights = valid_rep.float() * h_w
        flow_err = F.smooth_l1_loss(v_pred, v_target, beta=0.1, reduction="none")
        weights_exp = weights.expand_as(flow_err)
        flow_loss = ((flow_err * weights_exp).sum((-2, -1)) / weights_exp.sum((-2, -1)).clamp_min(1.0)).mean()

        if self.vel_loss_weight <= 0.0 or self.horizon < 2:
            return flow_loss

        # Auxiliary velocity/smoothness consistency on implied clean trajectory a_hat = x_tau + (1 - tau) * v_pred
        a_hat = x_tau + (1.0 - tau) * v_pred
        vel_err = ((a_hat[:, 1:] - a_hat[:, :-1]) - (target[:, 1:] - target[:, :-1])).abs()
        vel_valid = (valid_rep[:, 1:] & valid_rep[:, :-1]).float() * tau
        vel_valid_exp = vel_valid.expand_as(vel_err)
        vel_loss = ((vel_err * vel_valid_exp).sum((-2, -1)) / vel_valid_exp.sum((-2, -1)).clamp_min(1.0)).mean()
        return flow_loss + self.vel_loss_weight * vel_loss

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
        views: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Fast KV-cached ODE integration from tau=0 -> 1 (only 16 tokens denoised per step)."""
        kv_cache, base_act_cond = self.encode_context(
            ext_layers, wrist_layers, task_id, state, belt_speed, prompt_tokens, prev_ext_layers,
            views=views, text_embed=text_embed,
        )
        steps = self.ode_steps if ode_steps is None else int(ode_steps)
        bsz = state.shape[0]
        if deterministic:
            x = torch.zeros(bsz, self.horizon, self.action_dim, device=state.device, dtype=torch.float32)
        else:
            x = torch.randn((bsz, self.horizon, self.action_dim), device=state.device, dtype=torch.float32,
                            generator=generator)
        # Slightly denser steps near tau -> 1 for crisp final joint positioning.
        u = torch.linspace(0.0, 1.0, steps + 1, device=state.device, dtype=torch.float32)
        schedule = 1.0 - (1.0 - u).pow(1.25)
        for i in range(steps):
            t0 = schedule[i]
            t1 = schedule[i + 1]
            dt = t1 - t0
            tau0 = torch.full((bsz, 1), float(t0), device=state.device, dtype=torch.float32)
            v0 = self.predict_velocity(x, tau0, kv_cache, base_act_cond)
            if i + 1 < steps:
                # 2nd-order Heun/midpoint refinement except on the final step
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
        views: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if actions is not None and valid is not None:
            return self.compute_flow_loss(
                ext_layers, wrist_layers, task_id, state, actions, valid,
                belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
                views=views, text_embed=text_embed,
            )
        return self.sample_actions(
            ext_layers, wrist_layers, task_id, state,
            belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
            views=views, text_embed=text_embed,
            ode_steps=ode_steps, generator=generator, deterministic=deterministic,
        )


class KineFlowFAR(nn.Module):
    """Full KineFlow-FAR model pairing a frozen visual encoder with SweepV2ActionHead."""

    def __init__(self, encoder: nn.Module, model_config: dict) -> None:
        super().__init__()
        self.head = SweepV2ActionHead(model_config)
        self.encoder = encoder.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> "KineFlowFAR":
        super().train(mode)
        self.encoder.eval()
        return self

    def _encode_views(
        self, views: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, num_views = views.shape[:2]
        flat = views.reshape(bsz * num_views, *views.shape[2:])
        with torch.no_grad(), torch.autocast(views.device.type, enabled=False):
            features = self.encoder(flat)
        # Stack into (B, V, L, N, D) once so torch.compile sees 2-3 tensors instead of 64-96 list entries.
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
        ode_steps: int | None = None,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        ext_layers, wrist_layers, prev_ext_layers = self._encode_views(views)
        return self.head(
            ext_layers, wrist_layers, task_id, state,
            actions=actions, valid=valid,
            belt_speed=belt_speed, prompt_tokens=prompt_tokens, prev_ext_layers=prev_ext_layers,
            views=(views if self.head.use_detail_branch else None),
            text_embed=text_embed,
            ode_steps=ode_steps, generator=generator, deterministic=deterministic,
        )
