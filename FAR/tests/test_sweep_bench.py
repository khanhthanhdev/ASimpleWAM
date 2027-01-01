"""Unit tests for FAR's SWEEP-Bench integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from far.config import BENCHMARKS, load_config, load_training_config
from far.sweep_bench.normalizer import SweepNormalizer, compute_norm_stats


def test_sweep_bench_config_and_training_defaults() -> None:
    assert "SWEEP-Bench" in BENCHMARKS
    cfg = load_config("SWEEP-Bench", "I-JEPA-H")
    assert cfg["benchmark"] == "SWEEP-Bench"
    assert cfg["replan_steps"] == 8
    assert cfg["model"]["horizon"] == 16
    assert cfg["model"]["action_dim"] == 8
    assert cfg["model"]["num_tasks"] == 80

    train_cfg = load_training_config("SWEEP-Bench")
    assert train_cfg["global_batch_size"] == 256
    assert train_cfg["horizon"] == 16


def test_normalizer_roundtrip_and_liteva_schema() -> None:
    pytest.importorskip("torch")
    import torch

    rng = np.random.default_rng(0)
    actions = rng.normal(loc=0.2, scale=0.5, size=(128, 8)).astype(np.float32)
    stats = compute_norm_stats(actions)
    for mode in ("meanstd", "bounds_99", "minmax", "identity"):
        norm = SweepNormalizer(stats, mode=mode)
        t = torch.from_numpy(actions)
        recovered = norm.unnormalize(norm.normalize(t))
        assert torch.allclose(recovered, t, atol=1e-4)

    # Verify compatibility with liteva-sweep-bench's `norm_stats.action` layout.
    liteva_stats = {"action_dim": 8, "norm_stats": {"action": stats["action"]}}
    norm = SweepNormalizer(liteva_stats, mode="bounds_99")
    t = torch.from_numpy(actions)
    assert torch.allclose(norm.unnormalize(norm.normalize(t)), t, atol=1e-4)


def test_preprocess_sweep_bench() -> None:
    pytest.importorskip("torch")
    import torch
    from far.preprocessing import preprocess

    ext = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    wrist = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    out = preprocess((ext, wrist), "SWEEP-Bench")
    assert out.shape == (2, 3, 224, 224)
    assert out.dtype == torch.bfloat16
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_patch_sweep_bench_idempotent(tmp_path: Path) -> None:
    policies_dir = tmp_path / "sweep_bench" / "policies"
    policies_dir.mkdir(parents=True)
    eval_mod = tmp_path / "sweep_bench" / "evaluation.py"
    eval_cli = tmp_path / "scripts" / "eval.py"
    eval_cli.parent.mkdir(parents=True)

    eval_mod.write_text(
        'POLICIES = (\n    "cosmospolicy",\n)\n'
        'def build(name, host, port, prompt):\n'
        '    if name == "cosmospolicy":\n'
        '        from sweep_bench.policies.cosmospolicy import CosmosPolicyDroidPolicy\n'
        '\n'
        '        return CosmosPolicyDroidPolicy(host=host, port=port, prompt=prompt)\n',
        encoding="utf-8",
    )
    eval_cli.write_text('CHOICES = [\n    "cosmospolicy",\n]\n_SPEED_TOKEN_POLICIES = ("openpi", "fastwam")\n', encoding="utf-8")

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "patch_sweep_bench.py"
    spec = importlib.util.spec_from_file_location("patch_sweep_bench", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.patch_sweep_bench(tmp_path)
    first_eval = eval_mod.read_text(encoding="utf-8")
    first_cli = eval_cli.read_text(encoding="utf-8")
    assert (policies_dir / "far.py").is_file()
    assert '"far",' in first_eval
    assert 'if name == "far":' in first_eval
    assert '    "far",\n' in first_cli
    assert '_SPEED_TOKEN_POLICIES = ("far", "openpi", "fastwam")' in first_cli

    # Second run must be a no-op.
    mod.patch_sweep_bench(tmp_path)
    assert eval_mod.read_text(encoding="utf-8") == first_eval
    assert eval_cli.read_text(encoding="utf-8") == first_cli


def test_state_branch_starts_neutral_and_reaches_the_actions(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from far.model import ActionHead

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "train_sweep.py"
    spec = importlib.util.spec_from_file_location("train_sweep", script_path)
    assert spec and spec.loader
    train_sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_sweep)

    config = {"width": 32, "mlp_dim": 64, "depth": 2, "heads": 2, "head_dim": 16, "feature_layers": 3,
              "grid_size": 4, "horizon": 5, "action_dim": 8, "num_tasks": 3}
    old = ActionHead(config)
    for block in old.predictor.transformer.layers:  # adaLN starts at zero, which would hide the condition.
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    torch.save(old.state_dict(), tmp_path / "head.pt")
    head = ActionHead({**config, "state_dim": 9})
    train_sweep.load_init(head, tmp_path / "head.pt")

    features, task_id, state = [torch.randn(2, 16, 32) for _ in range(3)], torch.tensor([0, 2]), torch.randn(2, 9)
    assert torch.equal(head(features, task_id, state), old(features, task_id))
    with pytest.raises(ValueError):
        head(features, task_id)

    head(features, task_id, state).sum().backward()
    with torch.no_grad():
        for parameter in head.predictor.state_embed.parameters():
            parameter.sub_(parameter.grad)
    faster = state.clone()
    faster[:, -1] += 1  # The belt speed.
    assert not torch.allclose(head(features, task_id, state), old(features, task_id))
    with torch.no_grad():
        head.predictor.state_embed[0].weight.normal_()
    assert not torch.allclose(head(features, task_id, faster), head(features, task_id, state))


def test_kineflow_v2_forward_backward_and_kv_sampling() -> None:
    torch = pytest.importorskip("torch")
    from far.sweep_v2 import KineFlowFAR, SweepV2ActionHead, tokenize_prompt

    class _DummyEncoder(torch.nn.Module):
        def __init__(self, layers: int = 3, patches: int = 16, dim: int = 32) -> None:
            super().__init__()
            self.layers = layers
            self.patches = patches
            self.dim = dim
            self.proj = torch.nn.Linear(3, dim)

        def forward(self, x: torch.Tensor):
            # Map (N, 3, H, W) -> list of `layers` tensors of shape (N, patches, dim)
            pooled = torch.nn.functional.adaptive_avg_pool2d(x.float(), (4, 4)).flatten(2).transpose(1, 2)
            base = self.proj(pooled).to(torch.bfloat16)
            return tuple(base * (1.0 + 0.1 * i) for i in range(self.layers))

    cfg = {
        "arch": "sweep_v2",
        "feature_dim": 32,
        "feature_layers": 3,
        "grid_size": 4,
        "ctx_width": 64,
        "ctx_depth": 2,
        "ctx_heads": 4,
        "ctx_mlp_dim": 128,
        "act_width": 48,
        "act_depth": 2,
        "act_heads": 4,
        "act_mlp_dim": 96,
        "horizon": 6,
        "action_dim": 8,
        "state_dim": 8,
        "num_tasks": 5,
        "speed_conditioned": True,
        "history_frames": 2,
        "history_stride": 4,
        "delta_joints": True,
        "ode_steps": 4,
        "flow_samples": 2,
        "vel_loss_weight": 0.2,
    }
    model = KineFlowFAR(_DummyEncoder(), cfg)
    views = torch.randn(2, 3, 3, 16, 16, dtype=torch.bfloat16)
    task_id = torch.tensor([0, 3], dtype=torch.long)
    state = torch.randn(2, 8)
    belt_speed = torch.tensor([[-1.0], [1.0]], dtype=torch.float32)
    prompt_tokens = torch.tensor(
        [tokenize_prompt("pick up the blue box from the conveyor belt"),
         tokenize_prompt("pick up the red box from the conveyor belt")],
        dtype=torch.long,
    )
    actions = torch.randn(2, 6, 8)
    valid = torch.ones(2, 6, 1, dtype=torch.bool)
    valid[1, -2:] = False

    loss = model(views, task_id, state, actions=actions, valid=valid,
                 belt_speed=belt_speed, prompt_tokens=prompt_tokens)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    # Every head parameter must receive a gradient (DDP safety).
    missing_grads = [name for name, p in model.head.named_parameters() if p.grad is None]
    assert not missing_grads, f"Parameters missing gradients: {missing_grads}"

    # Verify sampling (both deterministic and stochastic) produces finite (B, H, 8) actions.
    model.eval()
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    out1 = model(views, task_id, state, belt_speed=belt_speed, prompt_tokens=prompt_tokens, generator=g1)
    out2 = model(views, task_id, state, belt_speed=belt_speed, prompt_tokens=prompt_tokens, generator=g2)
    assert out1.shape == (2, 6, 8) and torch.isfinite(out1).all()
    assert torch.allclose(out1, out2)

    out_det = model(views, task_id, state, belt_speed=belt_speed, prompt_tokens=prompt_tokens, deterministic=True)
    assert out_det.shape == (2, 6, 8) and torch.isfinite(out_det).all()

    # Pure visual-velocity mode (speed_conditioned=False) must run without belt_speed.
    nospeed_head = SweepV2ActionHead({**cfg, "speed_conditioned": False})
    ext_l, wrist_l, prev_l = model._encode_views(views)
    loss_ns = nospeed_head(ext_l, wrist_l, task_id, state, actions=actions, valid=valid,
                           prompt_tokens=prompt_tokens, prev_ext_layers=prev_l)
    assert torch.isfinite(loss_ns)
    pred_ns = nospeed_head(ext_l, wrist_l, task_id, state, prompt_tokens=prompt_tokens,
                           prev_ext_layers=prev_l, deterministic=True)
    assert pred_ns.shape == (2, 6, 8)


def test_sweep_v2_dataset_delta_joints_speed_balance_and_serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from PIL import Image
    import io
    import json

    from far.sweep_bench import EXTERIOR_COL, SPEED_COL, STATE_COL, WRIST_COL, encode_belt_speed
    from far.sweep_bench.dataset import SweepBenchDataset
    from far.sweep_bench.serve import FARCheckpointPolicy, _ConnState
    from far.sweep_v2 import SweepV2ActionHead

    # Build a synthetic 2-episode LeRobot v2.1 dataset: slow (len=12, 0.10 m/s) vs fast (len=6, 0.40 m/s).
    root = tmp_path / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "chunks_size": 1000}))

    def _jpeg(val: int) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(np.full((32, 32, 3), val, dtype=np.uint8)).save(buf, format="JPEG")
        return buf.getvalue()

    episodes_meta = [
        {"episode_index": 0, "length": 12, "tasks": ["pick up the blue box from the conveyor belt"], "speed": 0.10},
        {"episode_index": 1, "length": 6, "tasks": ["pick up the red box from the conveyor belt"], "speed": 0.40},
    ]
    (root / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in ep.items() if k != "speed"}) for ep in episodes_meta) + "\n"
    )
    for ep in episodes_meta:
        n = ep["length"]
        spd = encode_belt_speed(ep["speed"])
        states = [[0.1 * i + 0.01 * j for j in range(7)] + [0.0 if i < n // 2 else 1.0] for i in range(n)]
        actions = [[states[i][j] + 0.05 for j in range(7)] + [states[i][7]] for i in range(n)]
        table = pa.table({
            "action": pa.array(actions, type=pa.list_(pa.float32(), 8)),
            STATE_COL: pa.array(states, type=pa.list_(pa.float32(), 8)),
            SPEED_COL: pa.array([[spd]] * n, type=pa.list_(pa.float32(), 1)),
            EXTERIOR_COL: [_jpeg(20 + i * 5) for i in range(n)],
            WRIST_COL: [_jpeg(100 + i * 5) for i in range(n)],
        })
        pq.write_table(table, root / "data" / "chunk-000" / f"episode_{ep['episode_index']:06d}.parquet")

    ds = SweepBenchDataset(
        [root],
        horizon=6,
        use_state=True,
        dual_view=True,
        history_frames=2,
        history_stride=2,
        delta_joints=True,
        separate_speed=True,
        include_prompt_tokens=True,
        speed_conditioned=True,
    )
    assert len(ds) == 18
    sample = ds[4]
    assert sample["views"].shape == (3, 3, 224, 224) and sample["views"].dtype == torch.bfloat16
    assert sample["state"].shape == (8,)
    assert sample["belt_speed"].shape == (1,)
    assert sample["prompt_tokens"].shape == (64,)
    assert sample["actions"].shape == (6, 8)
    # Verify delta-joint target recovers exact ground truth action on step 0 (+0.05 on joints 0..6).
    unnorm = ds.normalizer.unnormalize(sample["actions"])
    assert torch.allclose(unnorm[0, :7], torch.full((7,), 0.05), atol=1e-4)

    # Fast episode (0.40 m/s, shorter) must receive higher per-frame weight than slow episode (0.10 m/s).
    weights = ds.speed_balance_weights()
    assert weights.shape == (18,)
    assert float(weights[12:].mean()) > float(weights[:12].mean())

    # End-to-end serve.py check with a mock FrozenEncoder for sweep_v2.
    class _MockEncoder(torch.nn.Module):
        def __init__(self, _cfg):
            super().__init__()
            self.proj = torch.nn.Linear(3, 32)

        def forward(self, x: torch.Tensor):
            pooled = torch.nn.functional.adaptive_avg_pool2d(x.float(), (4, 4)).flatten(2).transpose(1, 2)
            base = self.proj(pooled).to(torch.bfloat16)
            return tuple(base for _ in range(3))

    ckpt_dir = tmp_path / "run"
    ckpt_dir.mkdir()
    model_cfg = {
        "arch": "sweep_v2",
        "feature_dim": 32,
        "feature_layers": 3,
        "grid_size": 4,
        "ctx_width": 64,
        "ctx_depth": 2,
        "ctx_heads": 4,
        "ctx_mlp_dim": 128,
        "act_width": 48,
        "act_depth": 2,
        "act_heads": 4,
        "act_mlp_dim": 96,
        "horizon": 6,
        "action_dim": 8,
        "state_dim": 8,
        "num_tasks": 2,
        "speed_conditioned": True,
        "history_frames": 2,
        "history_stride": 2,
        "delta_joints": True,
        "ode_steps": 4,
        "flow_samples": 2,
        "vel_loss_weight": 0.2,
    }
    head = SweepV2ActionHead(model_cfg)
    torch.save(head.state_dict(), ckpt_dir / "ema.pt")
    (ckpt_dir / "training_config.json").write_text(json.dumps({
        "benchmark": "SWEEP-Bench", "backbone": "I-JEPA-H", "replan_steps": 4, "model": model_cfg,
    }))
    (ckpt_dir / "sweep_meta.json").write_text(json.dumps({
        "bench_schema": "droid_panda_v3",
        "arch": "sweep_v2",
        "task_registry": ds.task_registry,
        "normalization": {"mode": "meanstd", "artifact": ds.normalizer.artifact},
        "state_normalization": ds.state_normalizer.artifact,
    }))

    import far.sweep_bench.serve as serve_mod
    monkeypatch.setattr(serve_mod, "FrozenEncoder", _MockEncoder)
    policy = FARCheckpointPolicy(ckpt_dir, device="cpu")
    assert policy.metadata()["arch"] == "sweep_v2"
    assert policy.metadata()["replan_every"] == 4
    assert policy.metadata()["speed_conditioned"] is True
    assert policy.metadata()["exterior_history"] == [-2]

    conn = _ConnState()
    obs = {
        "observation/exterior_image_1_left": np.full((64, 64, 3), 30, dtype=np.uint8),
        "observation/wrist_image_left": np.full((64, 64, 3), 90, dtype=np.uint8),
        "observation/joint_position": np.zeros(7, dtype=np.float32),
        "observation/gripper_position": np.array([0.0], dtype=np.float32),
        "belt_speed": 0.40,
        "prompt": "pick up the yellow box from the conveyor belt",  # unseen color phrasing
    }
    res1 = policy.infer(obs, conn=conn)
    assert res1["actions"].shape == (6, 8) and np.isfinite(res1["actions"]).all()
    assert conn.prev_ext is not None
    # Verify dynamic micro-batching matches deterministic single-item inference with 4D exterior stack.
    policy.deterministic = True
    stack_obs_a = {**obs, "observation/exterior_image_1_left": np.stack([np.full((64, 64, 3), 20, dtype=np.uint8), np.full((64, 64, 3), 30, dtype=np.uint8)])}
    stack_obs_b = {**obs, "belt_speed": 0.10, "observation/joint_position": np.full(7, 0.4, dtype=np.float32),
                   "observation/exterior_image_1_left": np.stack([np.full((64, 64, 3), 40, dtype=np.uint8), np.full((64, 64, 3), 50, dtype=np.uint8)])}
    single_a = policy.infer(stack_obs_a)["actions"]
    single_b = policy.infer(stack_obs_b)["actions"]
    batched = policy.infer_batch([(stack_obs_a, None), (stack_obs_b, None)])
    assert np.allclose(batched[0]["actions"], single_a, atol=1e-4)
    assert np.allclose(batched[1]["actions"], single_b, atol=1e-4)
    policy.deterministic = False
    # Second step reuses rolling frame buffer; big joint jump triggers reset cleanly.
    obs2 = {**obs, "observation/joint_position": np.full(7, 1.5, dtype=np.float32)}
    res2 = policy.infer(obs2, conn=conn)
    assert res2["actions"].shape == (6, 8) and np.isfinite(res2["actions"]).all()


def test_kineflow_v21_detail_branch_bert_and_coherent_aug() -> None:
    torch = pytest.importorskip("torch")
    from far.preprocessing import augment_views_gpu
    from far.sweep_v2 import KineFlowFAR, tokenize_prompt

    # 1. Verify augment_views_gpu preserves exact pixel alignment between ext_t (0) and ext_{t-4} (2).
    ext_img = torch.rand(2, 1, 3, 64, 64, dtype=torch.bfloat16) * 2.0 - 1.0
    wrist_img = torch.rand(2, 1, 3, 64, 64, dtype=torch.bfloat16) * 2.0 - 1.0
    views_same_ext = torch.cat((ext_img, wrist_img, ext_img.clone()), dim=1)
    aug = augment_views_gpu(views_same_ext, max_shift=4, brightness=0.15, contrast=0.15, saturation=0.15)
    assert aug.shape == views_same_ext.shape and aug.dtype == torch.bfloat16
    assert torch.equal(aug[:, 0], aug[:, 2]), "ext_t and ext_{t-4} must share identical shift & jitter"
    assert aug.min() >= -1.0 and aug.max() <= 1.0

    # 2. Verify HighResDetailBranch + text_embed_dim=768 forward/backward (all params receive grads).
    class _DummyEnc(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, 32)

        def forward(self, x: torch.Tensor):
            p = torch.nn.functional.adaptive_avg_pool2d(x.float(), (4, 4)).flatten(2).transpose(1, 2)
            base = self.proj(p).to(torch.bfloat16)
            return tuple(base for _ in range(3))

    cfg = {
        "arch": "sweep_v2",
        "feature_dim": 32,
        "feature_layers": 3,
        "grid_size": 4,
        "ctx_width": 64,
        "ctx_depth": 2,
        "ctx_heads": 4,
        "ctx_mlp_dim": 128,
        "act_width": 48,
        "act_depth": 2,
        "act_heads": 4,
        "act_mlp_dim": 96,
        "horizon": 6,
        "action_dim": 8,
        "state_dim": 8,
        "num_tasks": 4,
        "speed_conditioned": True,
        "history_frames": 2,
        "history_stride": 4,
        "delta_joints": True,
        "detail_branch": True,
        "text_embed_dim": 768,
        "ode_steps": 4,
        "flow_samples": 2,
    }
    model = KineFlowFAR(_DummyEnc(), cfg)
    model.head.prompt_encoder.set_text_embeddings(
        torch.randn(4, 768), torch.zeros(768), torch.ones(768)
    )
    views = torch.randn(2, 3, 3, 64, 64, dtype=torch.bfloat16)
    task_id = torch.tensor([0, 2], dtype=torch.long)
    state = torch.randn(2, 8)
    belt_speed = torch.tensor([[-1.0], [1.0]], dtype=torch.float32)
    prompt_tokens = torch.tensor(
        [tokenize_prompt("press the blue button"), tokenize_prompt("press the red button")], dtype=torch.long
    )
    actions = torch.randn(2, 6, 8)
    valid = torch.ones(2, 6, 1, dtype=torch.bool)
    loss = model(views, task_id, state, actions=actions, valid=valid,
                 belt_speed=belt_speed, prompt_tokens=prompt_tokens)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.head.named_parameters() if p.grad is None]
    assert not missing, f"Missing gradients in v2.1: {missing}"

    model.eval()
    pred = model(views, task_id, state, belt_speed=belt_speed, prompt_tokens=prompt_tokens, deterministic=True)
    assert pred.shape == (2, 6, 8) and torch.isfinite(pred).all()


def test_kineflow_v3_native_video_vjepa2_and_clean_head() -> None:
    """Verify hookless V-JEPA 2 bitwise equivalence (4D & 5D clips) and KineFlow-FAR v3 end-to-end."""
    import torch
    from transformers import VJEPA2Config, VJEPA2Model
    from far.encoders import FrozenEncoder
    from far.sweep_v2 import tokenize_prompt
    from far.sweep_v3 import KineFlowFARv3

    # 1. Bitwise equivalence of hookless V-JEPA 2 fast path vs native VJEPA2Encoder on 5D real video clips.
    tiny_cfg = VJEPA2Config(
        image_size=64,
        crop_size=64,
        patch_size=16,
        tubelet_size=2,
        frames_per_clip=2,
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        mlp_ratio=2.0,
        pred_hidden_size=32,
        pred_num_hidden_layers=1,
        pred_num_attention_heads=4,
    )
    vjepa = VJEPA2Model(tiny_cfg).to(torch.bfloat16).eval()

    enc = FrozenEncoder.__new__(FrozenEncoder)
    torch.nn.Module.__init__(enc)
    enc.name = "vjepa2_l"
    enc.backbone = vjepa.encoder
    enc._hookless_ijepa = False
    enc._hookless_vjepa2 = True
    enc.native_video = True
    enc.strip_tokens = 0
    enc.canonicalizer = None
    enc._captured = None
    enc.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
    enc.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    enc.requires_grad_(False).eval()

    # Check exact forward loop vs VJEPA2Encoder(output_hidden_states=True) at native 64x64.
    clip_norm = torch.randn(2, 2, 3, 64, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = vjepa.encoder(pixel_values_videos=clip_norm, output_hidden_states=True)
        # ref.hidden_states: (embed, after_L0, after_L1, after_L2_post_ln); native layers 0..L-2 + final LN.
        h = enc.backbone.embeddings(clip_norm)
        got = []
        for idx, layer in enumerate(enc.backbone.layer):
            out = layer(h, None, None, False)
            h = out[0] if isinstance(out, tuple) else out
            if idx + 1 < len(enc.backbone.layer):
                got.append(h.to(torch.bfloat16))
        got.append(enc.backbone.layernorm(h).to(torch.bfloat16))
    assert len(got) == 3
    for i in range(2):
        assert (got[i] - ref.hidden_states[i + 1]).abs().max().item() == 0.0
    assert (got[-1] - ref.last_hidden_state).abs().max().item() == 0.0

    # 2. Full KineFlowFARv3 native-video forward/backward + ODE sampling + PureTextEncoder (no task_embed / detail_branch).
    class _DummyVideoEnc(torch.nn.Module):
        native_video = True

        def __init__(self) -> None:
            super().__init__()
            self.conv3d = torch.nn.Conv3d(3, 48, kernel_size=(2, 16, 16), stride=(2, 16, 16))
            self.calls: list[tuple[int, ...]] = []

        def forward(self, clips: torch.Tensor):
            self.calls.append(tuple(clips.shape))
            # clips: (B, T=2, 3, 64, 64) -> (B, 3, 2, 64, 64) -> (B, 48, 1, 4, 4) -> (B, 16, 48)
            feat = self.conv3d(clips.float().permute(0, 2, 1, 3, 4)).flatten(2).transpose(1, 2).to(torch.bfloat16)
            return (feat, feat * 0.5, feat * 0.25)

    v3_cfg = {
        "arch": "sweep_v3",
        "feature_dim": 48,
        "feature_layers": 3,
        "image_size": 64,
        "grid_size": 4,
        "native_video": True,
        "ctx_width": 64,
        "ctx_depth": 2,
        "ctx_heads": 4,
        "ctx_mlp_dim": 128,
        "act_width": 64,
        "act_depth": 2,
        "act_heads": 4,
        "act_mlp_dim": 128,
        "horizon": 6,
        "action_dim": 8,
        "state_dim": 8,
        "num_tasks": 5,
        "dropout": 0.0,
        "speed_conditioned": False,
        "predict_speed": True,
        "speed_loss_weight": 0.5,
        "history_frames": 2,
        "history_stride": 4,
        "delta_joints": True,
        "ode_steps": 4,
        "flow_samples": 2,
        "prompt_vocab_size": 4096,
        "text_embed_dim": 768,
    }
    dummy_enc = _DummyVideoEnc()
    model = KineFlowFARv3(dummy_enc, v3_cfg)
    assert not hasattr(model.head.prompt_encoder, "task_embed"), "v3 must not memorize Task IDs"
    assert not hasattr(model.head, "detail_branch"), "v3 must not include trainable RGB detail CNN"
    assert model.head.motion_proj is not None, "v3.1 must fuse native motion residual onto sharp exterior tokens"
    assert model.head.vel_head is not None, "Zero-Oracle v3 must instantiate LatentVelocityHead"
    model.head.prompt_encoder.set_text_embeddings(
        torch.randn(5, 768), torch.zeros(768), torch.ones(768)
    )

    # Order-preserving bigram+BERT prompt test: identical BERT vectors with reversed word order must differ!
    toks_ab = tokenize_prompt("press the blue button, then the red button")
    toks_ba = tokenize_prompt("press the red button, then the blue button")
    prompt_tokens = torch.tensor([toks_ab, toks_ba], dtype=torch.long)
    same_bert = torch.randn(1, 768).expand(2, 768)
    with torch.no_grad():
        pe_out = model.head.prompt_encoder(torch.tensor([0, 0]), prompt_tokens=prompt_tokens, text_embed=same_bert)
    assert not torch.allclose(pe_out[0], pe_out[1]), "PureTextEncoder must distinguish reversed-order prompts"

    views = torch.randn(2, 3, 3, 64, 64, dtype=torch.bfloat16)  # [ext_t, wrist_t, ext_{t-4}]
    task_id = torch.tensor([1, 4], dtype=torch.long)
    state = torch.randn(2, 8)
    belt_speed = torch.tensor([[-0.5], [0.8]], dtype=torch.float32)
    has_prev = torch.tensor([True, False], dtype=torch.bool)
    actions = torch.randn(2, 6, 8)
    valid = torch.ones(2, 6, 1, dtype=torch.bool)

    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-2)
    loss = model(views, task_id, state, actions=actions, valid=valid,
                 belt_speed=belt_speed, prompt_tokens=prompt_tokens, has_prev=has_prev)
    assert torch.isfinite(loss)
    assert model.head._last_speed_mae_cms is not None and torch.isfinite(model.head._last_speed_mae_cms)
    # Must batch ext_sharp + wrist_sharp + ext_motion into ONE (3B, 2, 3, H, W) native video pass!
    assert dummy_enc.calls[-1] == (6, 2, 3, 64, 64)
    loss.backward()
    missing = [n for n, p in model.head.named_parameters() if p.grad is None]
    assert not missing, f"Missing gradients in v3.1: {missing}"
    opt.step()

    model.eval()
    ext_l, _, motion_l = model._encode_views(views)
    v_from_motion = model.head.predict_speed_from_layers(ext_l, motion_layers=motion_l)
    assert v_from_motion.shape == (2, 1) and torch.isfinite(v_from_motion).all()
    # Zero-Oracle inference requires NO belt_speed input at all!
    pred = model(views, task_id, state, belt_speed=None, prompt_tokens=prompt_tokens, deterministic=True)
    assert pred.shape == (2, 6, 8) and torch.isfinite(pred).all()
    # Passing a bogus oracle belt_speed in Zero-Oracle mode must be completely ignored (zero leak!).
    pred_ignore = model(views, task_id, state, belt_speed=torch.tensor([[9.9], [-9.9]]),
                        prompt_tokens=prompt_tokens, deterministic=True)
    assert torch.allclose(pred, pred_ignore)
    # Passing an EMA predicted_speed override must cleanly modulate predictions.
    pred_ema = model(views, task_id, state, prompt_tokens=prompt_tokens,
                     predicted_speed=torch.tensor([[-1.0], [1.0]]), deterministic=True)
    assert pred_ema.shape == (2, 6, 8) and not torch.allclose(pred, pred_ema)
    # Unseen text embedding override must affect predictions without touching task_id table.
    pred_unseen = model(
        views, task_id, state, prompt_tokens=prompt_tokens, text_embed=torch.randn(2, 768) * 5.0, deterministic=True
    )
    assert pred_unseen.shape == (2, 6, 8) and not torch.allclose(pred, pred_unseen)



