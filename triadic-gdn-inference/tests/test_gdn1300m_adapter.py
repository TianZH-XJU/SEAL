"""CPU-only tests for the G1B GDN-1.3B adapter (gdn1300m_adapter.py).

Covers: (1) key inventory count against the real checkpoint via lazy safe_open
metadata; (2) mapping plan completeness + shape spot-checks; (3) construction
glue (T7) correctness on CPU; (4) T8 identity conv equivalence; (5) T10 tied
lm_head; (6) build_state_dict on a synthetic mini fixture.

No GPU, no real-checkpoint weight loading in the round-trip fixture.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "triadic-gdn-inference"
sys.path.insert(0, str(REPO / "src" / "models"))

import gdn1300m_adapter as g1b  # noqa: E402

CKPT = REPO / "checkpoints" / "gdn1300m"


# ------------------------------------------------------------------------------------
# 1) Real checkpoint key inventory + plan completeness
# ------------------------------------------------------------------------------------

@pytest.mark.skipif(not (CKPT / "model.safetensors").exists(),
                    reason="GDN-1.3B checkpoint not present")
def test_real_ckpt_key_count():
    from safetensors import safe_open
    with safe_open(str(CKPT / "model.safetensors"), framework="pt", device="cpu") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    hf_cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    assert len(shapes) == 363, f"md section 0: 3 global + 24x15 per-layer, got {len(shapes)}"
    report = g1b.plan_gdn1300m_conversion(shapes, hf_cfg)
    assert report["counts"]["n_source"] == 363
    assert report["counts"]["n_layers"] == 24
    assert report["counts"]["n_drop"] == 24   # attn.D only (T4)
    assert report["counts"]["n_bridge"] == 24 # g_proj only (T3)
    # Every HF key accounted for.
    assert {e["source"] for e in report["entries"] if e["source"]} == set(shapes)


@pytest.mark.skipif(not (CKPT / "config.json").exists(), reason="GDN-1.3B config missing")
def test_real_ckpt_geometry():
    hf_cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    assert (cfg.n_embd, cfg.n_head, geom["head_dim"], cfg.ffn_intermediate_size) == \
        (2048, 4, 256, 5632)
    table = g1b.expected_target_shapes(cfg, geom)
    assert table["transformer.h.0.attn.qkv_proj.weight"] == (3072, 2048)
    # T8: qkv_conv1d is SYNTH (not in HF-loaded table).
    assert "transformer.h.0.attn.qkv_conv1d.weight" not in table
    assert table["transformer.h.0.attn.gate_proj.weight"] == (136, 2048)
    assert table["transformer.h.0.attn.o_norm.weight"] == (256,)
    assert table["transformer.h.0.attn.o_proj.weight"] == (2048, 1024)


# ------------------------------------------------------------------------------------
# 2) Construction glue (T7) on CPU
# ------------------------------------------------------------------------------------

def test_t7_construction_glue_shapes():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 2, "vocab_size": 32, "conv_size": 4,
        "max_position_embeddings": 64, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    gpt, mod = g1b._build_author_gpt(cfg, geom, device="cpu")
    assert mod.HEAD_DIM == 256
    # Per-block geometry after T7 rewrite.
    for block in gpt.transformer.h:
        attn = block.attn
        assert attn.n_head == 4, f"T7 rewrite failed: n_head={attn.n_head}"
        assert attn.E == 1
        assert attn.qkv_sizes == [1024, 1024, 1024], attn.qkv_sizes
        assert attn.gate_sizes == [4, 4, 128], attn.gate_sizes
        assert attn.qkv_proj.weight.shape == (3072, 2048)
        assert attn.qkv_conv1d.weight.shape == (3072, 1, 4)
        assert attn.gate_proj.weight.shape == (136, 2048)
        assert attn.A_log.shape == (4,)
        assert attn.decay_bias.shape == (4,)
        assert attn.gate_out.weight.shape == (1024, 128)
        assert attn.gate_out.bias.shape == (1024,)
        assert attn.o_proj.weight.shape == (2048, 1024)
        assert attn.o_norm.weight.shape == (256,)
    # T10 tied lm_head is applied in load_gdn1300m (after load_state_dict),
    # not in _build_author_gpt, because module-level sharing hides lm_head
    # from named_parameters() which breaks the state-dict checks.
    # Verify tie via load_gdn1300m instead.


def test_t7_forward_smoke():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 2, "vocab_size": 32, "conv_size": 4,
        "max_position_embeddings": 64, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    gpt, _ = g1b._build_author_gpt(cfg, geom, device="cpu")
    gpt.eval()
    ids = torch.randint(0, 32, (1, 8))
    sess = g1b.GDN1300MSession(gpt, device="cpu")
    out = sess.prefill(ids)
    assert out["logits"].shape == (1, 8, 32)
    assert len(out["states"]) == 2
    for st in out["states"]:
        assert tuple(st.shape) == (1, 4, 256, 256)
        assert st.dtype == torch.float32
        assert bool(torch.isfinite(st).all())


# ------------------------------------------------------------------------------------
# 3) T8 identity conv equivalence
# ------------------------------------------------------------------------------------

def test_t8_identity_conv_matches_silu():
    """synthetic identity conv [0,0,0,1] + full-width silu == silu(x) pointwise."""
    C, W = 16, 4
    conv_w = torch.zeros(C, W)
    conv_w[:, -1] = 1.0
    x = torch.randn(2, C, 8)
    y_conv = g1b._depthwise_causal_conv(x, conv_w)
    y_conv = g1b._conv_apply(y_conv, C)
    y_ref = F.silu(x.transpose(1, 2)).transpose(1, 2)
    assert torch.allclose(y_conv, y_ref, atol=1e-6)


# ------------------------------------------------------------------------------------
# 4) T10 tied lm_head
# ------------------------------------------------------------------------------------

def test_t10_tied_lm_head():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 1, "vocab_size": 32, "conv_size": 4,
        "max_position_embeddings": 64, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    # T10 tie is applied in load_gdn1300m AFTER load_state_dict (not in _build_author_gpt),
    # because module-level Parameter sharing hides lm_head from named_parameters().
    ckpt = _write_mini_ckpt(Path("/tmp") / "mini_g1b_t10")
    gpt, cfg = g1b.load_gdn1300m(ckpt)
    assert gpt.lm_head.weight.data_ptr() == gpt.transformer.wte.weight.data_ptr()
    with torch.no_grad():
        gpt.transformer.wte.weight[0, 0] = -999.0
    assert gpt.lm_head.weight[0, 0].item() == -999.0


# ------------------------------------------------------------------------------------
# 5) build_state_dict round-trip on a mini fixture
# ------------------------------------------------------------------------------------

def _mini_hf_config():
    return {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 32, "num_heads": 2, "head_dim": 16,
        "num_hidden_layers": 1, "vocab_size": 16, "conv_size": 4,
        "max_position_embeddings": 64, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 64, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 8,
    }


def _mini_hf_keys():
    """Mini-checkpoint tensors matching G1B key patterns (no conv, no up_proj)."""
    hf_cfg = _mini_hf_config()
    h = hf_cfg["hidden_size"]
    H = hf_cfg["num_heads"]
    D = hf_cfg["head_dim"]
    gr = hf_cfg["gate_rank"]
    ffn = hf_cfg["intermediate_size"]
    layer = lambda i: {  # noqa: E731
        f"model.layers.{i}.attn_norm.weight": torch.randn(h),
        f"model.layers.{i}.mlp_norm.weight": torch.randn(h),
        f"model.layers.{i}.attn.q_proj.weight": torch.randn(H * D, h),
        f"model.layers.{i}.attn.k_proj.weight": torch.randn(H * D, h),
        f"model.layers.{i}.attn.v_proj.weight": torch.randn(H * D, h),
        f"model.layers.{i}.attn.a_proj.weight": torch.randn(H * 1, h),
        f"model.layers.{i}.attn.b_proj.weight": torch.randn(H, h),
        f"model.layers.{i}.attn.A_log": torch.randn(H * 1),
        f"model.layers.{i}.attn.dt_bias": torch.randn(H * 1),
        f"model.layers.{i}.attn.D": torch.randn(H * 1),
        f"model.layers.{i}.attn.g_proj.weight": torch.randn(h, h),
        f"model.layers.{i}.attn.o_norm.weight": torch.randn(D),
        f"model.layers.{i}.attn.o_proj.weight": torch.randn(h, H * D),
        f"model.layers.{i}.mlp.gate_proj.weight": torch.randn(2 * ffn, h),
        f"model.layers.{i}.mlp.down_proj.weight": torch.randn(h, ffn),
    }
    g = torch.manual_seed(0)
    out = {
        "model.embeddings.weight": torch.randn(hf_cfg["vocab_size"], h, generator=g),
        "model.norm.weight": torch.randn(h, generator=g),
        "lm_head.weight": torch.randn(hf_cfg["vocab_size"], h, generator=g),
    }
    for i in range(hf_cfg["num_hidden_layers"]):
        out.update(layer(i))
    return out


def _write_mini_ckpt(dirpath: Path, tensors=None) -> Path:
    from safetensors.torch import save_file
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "config.json").write_text(json.dumps(_mini_hf_config()), encoding="utf-8")
    tensors = _mini_hf_keys() if tensors is None else tensors
    save_file(tensors, str(dirpath / "model.safetensors"))
    return dirpath


def test_mini_build_state_dict_round_trip(tmp_path: Path):
    ckpt = _write_mini_ckpt(tmp_path / "mini_g1b")
    sd, report = g1b.build_gdn1300m_state_dict(ckpt)
    hf_cfg = _mini_hf_config()
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    table = g1b.expected_target_shapes(cfg, geom)
    assert set(sd) == set(table) - {f"transformer.h.{i}.attn.gate_out.{s}"
                                    for i in range(1) for s in ("weight", "bias")}
    for k, want in table.items():
        if k in sd:
            assert tuple(sd[k].shape) == want, (k, tuple(sd[k].shape), want)
    # Note: lm_head and wte are separate tensors in the HF checkpoint (stored twice
    # even though byte-equal); T10 tying is enforced at the module level in
    # _build_author_gpt / _t10_tie_lm_head, not in the state dict.
    assert sd["lm_head.weight"].shape == sd["transformer.wte.weight"].shape
    # gate_out is zero-init at load time (load_gdn1300m), not in the state dict.
