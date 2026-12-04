"""CPU-only tests for the G1 GDN-340M adapter (gdn340m_adapter.py).

Covers: (1) mapping completeness against the real 1.5GB checkpoint via lazy
safe_open metadata + the static expectation table validated against a meta-built
author module; (2) conversion round-trip invariants on random/patterned mini
tensors (qkv order, conv order, gate_up order, ones branch, zero-init blocks);
(3) acceptance_check plumbing with stub runners (rel-L2, greedy match, state
shape logic) plus an end-to-end CPU cross-check of our converted module against
the official FLA model on a tiny random checkpoint.

No GPU, no model execution beyond tiny random tensors, no downloads.
"""
import json
import os
import sys
from pathlib import Path

import pytest
import torch

# G-run wrapper spec: explicit TRITON_DEFAULT_FP_FUSION=0 in tests. Pure-CPU mode
# never launches Triton so the flag is irrelevant here, but it is set as required.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "triadic-gdn-inference"
sys.path.insert(0, str(REPO / "src" / "models"))

import gdn340m_adapter as g1  # noqa: E402

CKPT = REPO / "checkpoints" / "gdn340m"

MINI = dict(hidden=16, n_head=2, head_dim=8, n_layer=2, ffn=24, gate_rank=4,
            vocab=32, conv=4, norm_eps=1e-6)


def _mini_hf_config() -> dict:
    m = MINI
    return {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": m["hidden"], "num_heads": m["n_head"], "head_dim": m["head_dim"],
        "num_hidden_layers": m["n_layer"], "vocab_size": m["vocab"],
        "intermediate_size": m["ffn"], "conv_size": m["conv"],
        "max_position_embeddings": 64, "norm_eps": m["norm_eps"], "hidden_ratio": 4,
        "expand_k": 1, "expand_v": 1, "tie_word_embeddings": False,
        "use_beta": True, "use_gate": True, "use_output_norm": True,
        "use_short_conv": True, "qk_activation": "silu", "qk_norm": "l2",
        # author-only knob (no HF counterpart); both sides default to 128 anyway
        "gate_rank": m["gate_rank"],
    }


def _mini_hf_keys() -> dict:
    """Source-key -> value for one hand-patterned layer + globals (constants in,
    constants out: lets the round-trip test assert exact concat/slice orders)."""
    m = MINI
    h, ffn, gr, w = m["hidden"], m["ffn"], m["gate_rank"], m["conv"]
    hd, H = m["head_dim"], m["n_head"]

    def layer(i: int) -> dict:
        p = f"model.layers.{i}."
        return {
            p + "attn_norm.weight": torch.full((h,), 1.25),
            p + "mlp_norm.weight": torch.full((h,), 1.75),
            p + "attn.q_proj.weight": torch.full((h, h), 1.0),
            p + "attn.k_proj.weight": torch.full((h, h), 2.0),
            p + "attn.v_proj.weight": torch.full((h, h), 3.0),
            p + "attn.q_conv1d.weight": torch.full((h, 1, w), 1.5),
            p + "attn.k_conv1d.weight": torch.full((h, 1, w), 2.5),
            p + "attn.v_conv1d.weight": torch.full((h, 1, w), 3.5),
            p + "attn.a_proj.weight": torch.full((H * 1, h), 4.0),   # E=1: H*E = H
            p + "attn.b_proj.weight": torch.full((H, h), 7.0),
            p + "attn.A_log": torch.arange(H, dtype=torch.float32) + 0.1,
            p + "attn.dt_bias": torch.arange(H, dtype=torch.float32) + 100.0,
            p + "attn.D": torch.arange(H, dtype=torch.float32) + 200.0,
            p + "attn.g_proj.weight": torch.full((h, h), 9.0),
            p + "attn.o_norm.weight": torch.arange(hd, dtype=torch.float32) + 0.5,
            p + "attn.o_proj.weight": torch.full((h, h), 6.0),
            p + "mlp.gate_proj.weight": torch.full((ffn, h), 8.0),
            p + "mlp.up_proj.weight": torch.full((ffn, h), 5.0),
            p + "mlp.down_proj.weight": torch.full((h, ffn), 2.0),
        }

    g = torch.manual_seed(0)
    out = {
        "model.embeddings.weight": torch.randn(m["vocab"], h, generator=g),
        "model.norm.weight": torch.randn(h, generator=g),
        "lm_head.weight": torch.randn(m["vocab"], h, generator=g),
    }
    for i in range(m["n_layer"]):
        out.update(layer(i))
    return out


def _write_mini_ckpt(dirpath: Path, tensors: dict | None = None) -> Path:
    from safetensors.torch import save_file
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "config.json").write_text(json.dumps(_mini_hf_config()), encoding="utf-8")
    tensors = _mini_hf_keys() if tensors is None else tensors
    save_file(tensors, str(dirpath / "model.safetensors"))
    return dirpath


def _mini_geometry():
    return g1.author_config_and_geometry(_mini_hf_config())


# ------------------------------------------------------------------------------------
# 1) Mapping completeness: real checkpoint (lazy metadata) + meta-built module
# ------------------------------------------------------------------------------------

@pytest.mark.skipif(not (CKPT / "model.safetensors").exists(),
                    reason="GDN-340M checkpoint not present")
def test_real_ckpt_mapping_plan_complete():
    from safetensors import safe_open

    with safe_open(str(CKPT / "model.safetensors"), framework="pt", device="cpu") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    hf_cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    assert len(shapes) == 459, "md section 0: 3 global + 24 x 19 per-layer keys"

    report = g1.plan_gdn340m_conversion(shapes, hf_cfg)
    counts = report["counts"]
    assert counts["n_source"] == 459
    assert counts["n_layers"] == 24
    assert counts["n_drop"] == 24            # attn.D only (T4)
    assert counts["n_bridge"] == 24          # g_proj only (T3)
    assert counts["n_target_only"] == 72     # 3 zero-init rows per layer (A.2 #11/#18)
    assert all(e["reason"] for e in report["entries"])

    # Every HF key has a target or an explicit DROP/BRIDGE -- no silent skips.
    assert {e["source"] for e in report["entries"] if e["source"]} == set(shapes)
    assert {e["source"] for e in report["entries"] if e["transform"] == "DROP"} == {
        f"model.layers.{i}.attn.D" for i in range(24)}
    assert {e["source"] for e in report["entries"] if e["transform"] == "BRIDGE"} == {
        f"model.layers.{i}.attn.g_proj.weight" for i in range(24)}

    # Actual source shapes match the md table row for row (geometry spot-check).
    cfg, geom = g1.author_config_and_geometry(hf_cfg)
    assert (cfg.n_embd, cfg.n_head, geom["head_dim"], cfg.ffn_intermediate_size) == \
        (1024, 4, 256, 2816)
    h, hd, ffn, H = 1024, 256, 2816, 4
    per_layer = {
        "attn_norm.weight": (h,), "mlp_norm.weight": (h,),
        "attn.q_proj.weight": (h, h), "attn.k_proj.weight": (h, h),
        "attn.v_proj.weight": (h, h),
        "attn.q_conv1d.weight": (h, 1, 4), "attn.k_conv1d.weight": (h, 1, 4),
        "attn.v_conv1d.weight": (h, 1, 4),
        "attn.a_proj.weight": (H, h), "attn.b_proj.weight": (H, h),
        "attn.A_log": (H,), "attn.dt_bias": (H,), "attn.D": (H,),
        "attn.g_proj.weight": (h, h), "attn.o_norm.weight": (hd,),
        "attn.o_proj.weight": (h, h),
        "mlp.gate_proj.weight": (ffn, h), "mlp.up_proj.weight": (ffn, h),
        "mlp.down_proj.weight": (h, ffn),
    }
    for i in range(24):
        for suf, want in per_layer.items():
            assert shapes[f"model.layers.{i}.{suf}"] == want, (i, suf)
    assert shapes["model.embeddings.weight"] == (32000, 1024)
    assert shapes["model.norm.weight"] == (1024,)
    assert shapes["lm_head.weight"] == (32000, 1024)

    # Every planned target shape equals the static expectation table (md section 0.1).
    table = g1.expected_target_shapes(cfg, geom)
    for e in report["entries"]:
        if e["target"] is not None:
            assert tuple(e["target_shape"]) == table[e["target"]]
    assert table["transformer.h.0.attn.qkv_proj.weight"] == (3072, 1024)
    assert table["transformer.h.0.attn.qkv_conv1d.weight"] == (3072, 4)
    assert table["transformer.h.0.attn.gate_proj.weight"] == (136, 1024)
    assert table["transformer.h.0.attn.o_norm.weight"] == (256,)
    assert table["transformer.h.0.mlp.gate_up_proj.weight"] == (5632, 1024)


@pytest.mark.skipif(not (CKPT / "config.json").exists(), reason="GDN-340M config missing")
def test_author_meta_module_shapes_match_table():
    """Validate the static expectation table against the real author module built on
    the meta device at GDN geometry (T1: HEAD_DIM=256, n_head=4, n_embd=1024)."""
    hf_cfg = json.loads((CKPT / "config.json").read_text(encoding="utf-8"))
    cfg, geom = g1.author_config_and_geometry(hf_cfg)
    table = g1.expected_target_shapes(cfg, geom)
    gpt, mod = g1._build_author_gpt(cfg, geom, device="meta")
    assert mod.HEAD_DIM == 256, "T1 module rebuild at D=256"
    got = {n: tuple(p.shape) for n, p in gpt.named_parameters()}
    assert got == table
    # meta build allocates no real memory
    assert all(p.device.type == "meta" for p in gpt.parameters())


def test_mini_plan_raises_on_unmapped_key():
    shapes = {k: tuple(v.shape) for k, v in _mini_hf_keys().items()}
    shapes["model.layers.0.attn.mystery.weight"] = (3,)
    with pytest.raises(KeyError, match="Unmapped HF key"):
        g1.plan_gdn340m_conversion(shapes, _mini_hf_config())


# ------------------------------------------------------------------------------------
# 2) Conversion round-trip on patterned mini tensors
# ------------------------------------------------------------------------------------

def test_mini_conversion_invariants(tmp_path):
    d = _write_mini_ckpt(tmp_path / "mini")
    sd, report = g1.build_gdn340m_state_dict(d)
    m, H, h, ffn, gr, w, hd = (MINI["n_layer"], MINI["n_head"], MINI["hidden"],
                               MINI["ffn"], MINI["gate_rank"], MINI["conv"],
                               MINI["head_dim"])
    counts = report["counts"]
    assert counts["n_source"] == 3 + m * 19
    assert counts["n_drop"] == m and counts["n_bridge"] == m

    p = "transformer.h.0."
    # qkv concat order q | k v, each H*D contiguous (B4)
    qkv = sd[p + "attn.qkv_proj.weight"]
    assert qkv.shape == (3 * H * hd, h)
    assert torch.all(qkv[:H * hd] == 1.0) and torch.all(qkv[H * hd:2 * H * hd] == 2.0) \
        and torch.all(qkv[2 * H * hd:] == 3.0)
    # conv: squeeze1 + row-concat in the same [q, k, v] order (B6)
    conv = sd[p + "attn.qkv_conv1d.weight"]
    assert conv.shape == (3 * H * hd, w)
    assert torch.all(conv[:H * hd] == 1.5) and torch.all(conv[H * hd:2 * H * hd] == 2.5) \
        and torch.all(conv[2 * H * hd:] == 3.5)
    # gate_proj: [decay a | beta b | gate_rank zeros] (A.2 #9-#11)
    gate = sd[p + "attn.gate_proj.weight"]
    assert gate.shape == (H + H + gr, h)
    assert torch.all(gate[:H] == 4.0) and torch.all(gate[H:2 * H] == 7.0)
    assert torch.all(gate[2 * H:] == 0.0)
    # gate_up: gate first, up second (B5)
    gu = sd[p + "mlp.gate_up_proj.weight"]
    assert gu.shape == (2 * ffn, h)
    assert torch.all(gu[:ffn] == 8.0) and torch.all(gu[ffn:] == 5.0)
    # renames / direct / bridge / DROP
    assert torch.equal(sd[p + "attn.decay_bias"], torch.arange(H) + 100.0)
    assert torch.equal(sd[p + "attn.A_log"], torch.arange(H) + 0.1)
    assert torch.all(sd[p + "attn.g_proj.weight"] == 9.0)
    assert torch.all(sd[p + "ln_1.weight"] == 1.25) and torch.all(sd[p + "ln_2.weight"] == 1.75)
    assert torch.all(sd[p + "attn.o_proj.weight"] == 6.0)
    assert not any(k.endswith("attn.D") for k in sd), "T4: D must be dropped"
    assert not any("gate_out" in k for k in sd), "gate_out has no HF source (zeroed at load)"
    # per-layer pattern applied identically to layer 1
    assert torch.all(sd["transformer.h.1.attn.qkv_proj.weight"][:H * hd] == 1.0)
    # coverage: produced == expectation table minus the zero-filled gate_out pair
    cfg, geom = _mini_geometry()
    table = g1.expected_target_shapes(cfg, geom)
    missing = set(table) - set(sd)
    assert missing == {f"transformer.h.{i}.attn.gate_out.{s}"
                       for i in range(m) for s in ("weight", "bias")}


def test_mini_load_and_forward_is_finite(tmp_path):
    d = _write_mini_ckpt(tmp_path / "mini")
    gpt, cfg = g1.load_gdn340m(d)
    assert cfg.n_embd == MINI["hidden"] and cfg.n_head == MINI["n_head"]
    # gate_out zero-filled (T3), all checkpoint tensors consumed
    for i in range(cfg.n_layer):
        b = gpt.transformer.h[i]
        assert torch.all(b.attn.gate_out.weight == 0) and torch.all(b.attn.gate_out.bias == 0)
        assert hasattr(b.attn, "g_proj")
    session = g1.GDN340MSession(gpt)
    ids = torch.randint(0, MINI["vocab"], (1, 6), generator=torch.Generator().manual_seed(1))
    out = session.prefill(ids)
    assert out["logits"].shape == (1, 6, MINI["vocab"])
    assert bool(torch.isfinite(out["logits"]).all())
    assert len(out["states"]) == cfg.n_layer
    # T6: E squeezed -> [B, H, K, V]
    assert out["states"][0].shape == (1, MINI["n_head"], MINI["head_dim"], MINI["head_dim"])
    assert out["states"][0].dtype == torch.float32
    assert bool(torch.isfinite(out["states"][0]).all())
    # stateful greedy continuation runs and stays in range
    toks = session.greedy(ids, 5)
    assert len(toks) == 5 and all(0 <= t < MINI["vocab"] for t in toks)


def test_second_keys_e1_branch():
    z = g1.second_keys(2, 5, 4, 1, torch.device("cpu"))
    assert z.shape == (2, 5, 4, 1) and z.dtype == torch.float32 and bool((z == 1).all())
    with pytest.raises(NotImplementedError):
        g1.second_keys(1, 3, 2, 4, torch.device("cpu"))


# ------------------------------------------------------------------------------------
# 2b) conv tap-order convention (md B6) and prefill/decode equivalence
# ------------------------------------------------------------------------------------

def test_conv_tap_order_matches_spec_formula():
    torch.manual_seed(3)
    b, c, t, w = 2, 5, 9, 4
    x = torch.randn(b, c, t)
    weight = torch.randn(c, w)
    y = g1._depthwise_causal_conv(x, weight)
    ref = torch.zeros_like(y)
    for ti in range(t):
        for j in range(w):
            s = ti - (w - 1 - j)          # y[t] = sum_j w[j] * x[t - (W-1-j)]
            if s >= 0:
                ref[:, :, ti] += weight[:, j] * x[:, :, s]
    torch.testing.assert_close(y, ref, rtol=0, atol=1e-6)
    # decode form: oldest-first hist joined with the new tap gives the same last output
    hist = torch.stack([x[:, :, t - w + j] for j in range(w)], dim=1)   # [b, w, c]
    y_last = (hist * weight.T.unsqueeze(0)).sum(dim=1)                  # [b, c]
    torch.testing.assert_close(y_last, y[:, :, -1], rtol=0, atol=1e-6)


# ------------------------------------------------------------------------------------
# 3) Acceptance plumbing with stub runners + tiny end-to-end CPU cross-check
# ------------------------------------------------------------------------------------

class _StubSession:
    def __init__(self, logits, tokens, states, step_logits=None):
        self.logits, self.tokens, self.states = logits, tokens, states
        # CA B1: decode-step comparison path needs decode_one; stub returns this
        # logits row so the decode-step rel-L2 equals the prefill rel-L2.
        self.step_logits = logits[:, -1:, :] if step_logits is None else step_logits
        self.decode_mode = "stub"

    def prefill(self, input_ids):
        assert input_ids.shape[1] == self.logits.shape[1]
        return {"logits": self.logits, "states": self.states}

    def decode_one(self, token_id):
        return {"logits": self.step_logits}

    def greedy(self, prompt_ids, n):
        return self.tokens[:n]


def _good_stub_pair():
    torch.manual_seed(7)
    base = torch.randn(1, 8, 17)
    states = [torch.randn(1, 4, 256, 256) for _ in range(2)]
    fla = _StubSession(base, list(range(10, 20)), states)
    ours = _StubSession(base * 1.0005, list(range(10, 20)),
                        [s.clone() for s in states])
    return ours, fla


def test_acceptance_check_plumbing_pass():
    ours, fla = _good_stub_pair()
    payload = g1.acceptance_check(None, seq_len=8, greedy_tokens=10, vocab_size=17,
                                  ours=ours, fla=fla)
    c = payload["criteria"]
    assert c["a_logits_rel_l2"]["verdict"] == "PASS"
    assert c["a_logits_rel_l2"]["value"] == pytest.approx(5e-4, rel=1e-3)
    assert c["b_greedy_match_rate"]["verdict"] == "PASS"
    assert c["b_greedy_match_rate"]["value"] == 1.0
    assert c["c_state_finite_shape"]["verdict"] == "PASS"
    assert c["c_state_finite_shape"]["ours_shapes"][0] == [1, 4, 256, 256]
    assert payload["overall"] == "PASS"
    assert payload["env"]["TRITON_DEFAULT_FP_FUSION"] == "0"
    assert payload["deviations"] == g1._deviations() and payload["deviations"]


def test_acceptance_check_plumbing_fail():
    torch.manual_seed(8)
    base = torch.randn(1, 8, 17)
    states = [torch.randn(1, 4, 256, 256) for _ in range(2)]
    fla = _StubSession(base, list(range(10, 20)), states)
    # rel-L2 = ||2*base||/||base|| = 2.0 (way over 1e-2); 2/10 greedy mismatches;
    # states not E-squeezed (still [1,4,1,256,256]) -> all three criteria fail.
    ours = _StubSession(base * 3.0, list(range(10, 18)) + [99, 99],
                        [s.unsqueeze(2) for s in states])
    payload = g1.acceptance_check(None, seq_len=8, greedy_tokens=10, vocab_size=17,
                                  ours=ours, fla=fla)
    c = payload["criteria"]
    assert c["a_logits_rel_l2"]["verdict"] == "FAIL"
    assert c["a_logits_rel_l2"]["value"] == pytest.approx(2.0, rel=1e-5)
    assert c["b_greedy_match_rate"]["verdict"] == "FAIL"
    assert c["b_greedy_match_rate"]["value"] == pytest.approx(0.8)
    assert c["c_state_finite_shape"]["verdict"] == "FAIL"
    assert payload["overall"] == "FAIL"


def test_rel_l2_metric_definition():
    fla = torch.ones(1, 4, 8)
    assert g1.mean_positional_rel_l2(fla.clone(), fla) == pytest.approx(0.0, abs=1e-7)
    # ours = 3 * fla -> per-position rel = ||2*fla|| / ||fla|| = 2, mean = 2
    assert g1.mean_positional_rel_l2(fla * 3.0, fla) == pytest.approx(2.0, rel=1e-6)
    with pytest.raises(ValueError):
        g1.mean_positional_rel_l2(torch.zeros(1, 4, 5), fla)


def test_greedy_match_rate_metric():
    assert g1.greedy_match_rate([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert g1.greedy_match_rate([1, 2, 9, 4], [1, 2, 3, 4]) == 0.75
    with pytest.raises(ValueError):
        g1.greedy_match_rate([1], [1, 2])
    with pytest.raises(ValueError):
        g1.greedy_match_rate([], [])


def test_state_criterion_logic():
    good = [torch.zeros(1, 4, 256, 256) for _ in range(3)]
    assert g1.state_criterion(good, good)["verdict"] == "PASS"
    # not E-squeezed (T6 missing)
    bad_shape = [torch.zeros(1, 4, 1, 256, 256)]
    assert g1.state_criterion(bad_shape, [torch.zeros(1, 4, 256, 256)])["verdict"] == "FAIL"
    # non-finite
    nf = [torch.full((1, 4, 256, 256), float("nan"))]
    verdict = g1.state_criterion(nf, [torch.zeros(1, 4, 256, 256)])
    assert verdict["verdict"] == "FAIL" and not verdict["all_finite"]
    # wrong dtype
    bf = [torch.zeros(1, 4, 256, 256, dtype=torch.bfloat16)]
    assert g1.state_criterion(bf, [torch.zeros(1, 4, 256, 256)])["verdict"] == "FAIL"
    # layer count mismatch / missing official states
    assert g1.state_criterion(good, good[:2])["verdict"] == "FAIL"
    assert g1.state_criterion([], [])["verdict"] == "FAIL"


def test_refuse_overwrite_writer(tmp_path):
    p = tmp_path / "sub" / "acc.json"
    payload = {"overall": "PASS"}
    assert g1.write_acceptance_result(p, payload) == p
    assert json.loads(p.read_text(encoding="utf-8")) == payload
    with pytest.raises(FileExistsError, match="refuse-overwrite"):
        g1.write_acceptance_result(p, {"overall": "FAIL"})


def test_cli_sizes_and_smoke_flag():
    args = g1._parse_args([])
    assert g1._resolve_sizes(args) == (512, 200, "cpu")
    args = g1._parse_args(["--cpu-smoke"])
    assert g1._resolve_sizes(args) == (32, 8, "cpu")
    args = g1._parse_args(["--seq-len", "64", "--greedy-tokens", "7"])
    assert g1._resolve_sizes(args) == (64, 7, "cpu")


def test_triton_env_assert_only(monkeypatch):
    # set by this test module; the assertion only fires when a GPU path is touched
    assert os.environ.get("TRITON_DEFAULT_FP_FUSION") == "0"
    g1._assert_triton_env()
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION")
    with pytest.raises(AssertionError, match="TRITON_DEFAULT_FP_FUSION"):
        g1._assert_triton_env()


def test_docstring_deviations_recorded():
    devs = g1._deviations()
    assert len(devs) >= 6
    joined = " ".join(devs)
    assert "eps" in joined and "1e-6" in joined      # F.normalize 1e-12 nit recorded
    assert "HEAD_DIM" in joined or "T1" in joined


# ------------------------------------------------------------------------------------
# 4) End-to-end CPU cross-check: converted author module vs official FLA model
#    on the same tiny random weights (validates mapping + both CPU paths).
# ------------------------------------------------------------------------------------

def _save_tiny_fla_model(dirpath: Path) -> Path:
    from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
    torch.manual_seed(42)
    cfg = GatedDeltaNetConfig(
        hidden_size=MINI["hidden"], head_dim=MINI["head_dim"], num_heads=MINI["n_head"],
        vocab_size=MINI["vocab"], num_hidden_layers=MINI["n_layer"],
        intermediate_size=MINI["ffn"], conv_size=MINI["conv"],
        max_position_embeddings=64, norm_eps=MINI["norm_eps"], hidden_ratio=4,
        expand_k=1, expand_v=1)   # match the GDN-340M checkpoint geometry (FLA default is 2.0)
    model = GatedDeltaNetForCausalLM(cfg).eval()
    dirpath.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dirpath))
    assert (dirpath / "model.safetensors").exists()
    return dirpath


def test_fla_reference_cpu_cross_check(tmp_path):
    d = _save_tiny_fla_model(tmp_path / "tiny_fla")
    ids = torch.randint(0, MINI["vocab"], (1, 6),
                        generator=torch.Generator().manual_seed(5))

    fla_logits = g1.fla_reference_logits(d, ids)
    assert fla_logits.shape == (1, 6, MINI["vocab"])
    assert fla_logits.dtype == torch.float32 and bool(torch.isfinite(fla_logits).all())

    gpt, cfg = g1.load_gdn340m(d)
    ours_session = g1.GDN340MSession(gpt)
    ours_out = ours_session.prefill(ids)
    rel = g1.mean_positional_rel_l2(ours_out["logits"], fla_logits)
    assert rel < 1e-3, f"converted author module diverges from official FLA: rel={rel}"

    # greedy parity between the two implementations
    fla_session = g1.load_fla_reference(d)
    ours_tok = ours_session.greedy(ids, 6)
    fla_tok = fla_session.greedy(ids, 6)
    rate = g1.greedy_match_rate(ours_tok, fla_tok)
    assert rate >= 0.95, f"greedy divergence ours={ours_tok} fla={fla_tok}"

    # official recurrent-state extraction (c plumbing): [N, HV, V, K] fp32, finite
    fla_states = fla_session.prefill(ids)["states"]
    assert len(fla_states) == cfg.n_layer
    assert fla_states[0].shape == (1, MINI["n_head"], MINI["head_dim"], MINI["head_dim"])
    assert fla_states[0].dtype == torch.float32 and bool(torch.isfinite(fla_states[0]).all())
    # ours matches official state shapes after the T6 squeeze
    verdict = g1.state_criterion(ours_out["states"], fla_states,
                                 official_shape=tuple(fla_states[0].shape))
    assert verdict["verdict"] == "PASS"

def test_official_bundle_session_replay(tmp_path):
    """Plan Auditor G1 fix: npz official bundle replay (no second model in memory)."""
    import numpy as np
    import torch
    import gdn340m_adapter as g1

    vocab, seq, greedy, n_layers = 11, 4, 3, 2
    rng = np.random.default_rng(0)
    payload = {
        "prefill_logits": rng.normal(size=(1, seq, vocab)).astype("float32"),
        "greedy_tokens": np.asarray([5, 6, 7], dtype="int64"),
        "step_logits": rng.normal(size=(greedy, vocab)).astype("float32"),
        "n_layers": np.asarray(n_layers),
    }
    for i in range(n_layers):
        payload[f"state_{i}"] = rng.normal(size=(1, 2, 8, 8)).astype("float32")
    p = tmp_path / "bundle.npz"
    np.savez_compressed(str(p), **payload)

    sess = g1.OfficialBundleSession(p)
    pref = sess.prefill(torch.zeros(1, seq, dtype=torch.long))
    assert pref["logits"].shape == (1, seq, vocab)
    assert len(pref["states"]) == n_layers
    assert sess.greedy(None, 99) == [5, 6, 7]
    for i, tok in enumerate([5, 6, 7]):
        out = sess.decode_one(tok)
        assert out["logits"].shape == (1, 1, vocab)
        assert torch.allclose(out["logits"][0, 0],
                              torch.from_numpy(payload["step_logits"][i]))
    import pytest
    with pytest.raises(RuntimeError):
        sess.decode_one(5)  # exhausted

def test_max_rel_l2_catches_single_outlier():
    """CA B2 regression: a mean over 512 positions can hide one 2.0 outlier."""
    import torch
    import gdn340m_adapter as g1
    fla = torch.zeros(1, 512, 8)
    fla[..., 0] = 1.0  # ||fla[t]|| = 1
    ours = fla.clone()
    ours[0, 300, 0] = -1.0  # only dim0 differs: rel L2 = 2.0 at that position
    mean = g1.mean_positional_rel_l2(ours, fla)
    mx = g1.max_positional_rel_l2(ours, fla)
    assert 0 < mean < 0.01, mean
    assert abs(mx - 2.0) < 1e-6, mx


def test_acceptance_decode_step_path_runs_and_fails_on_outlier():
    """CA B1 regression: the decode-step comparison must actually execute and
    propagate a step-logit outlier into criterion (a)."""
    import torch
    import gdn340m_adapter as g1

    seq, vocab, steps = 8, 17, 4
    torch.manual_seed(11)
    base = torch.randn(1, seq, vocab)
    states = [torch.randn(1, 4, 256, 256) for _ in range(2)]
    good = _StubSession(base * 1.0005, list(range(10, 20)),
                        [x.clone() for x in states])
    fla = _StubSession(base, list(range(10, 20)), states)
    payload = g1.acceptance_check(None, seq_len=seq, greedy_tokens=steps,
                                  vocab_size=vocab, ours=good, fla=fla)
    assert payload["criteria"]["a_logits_rel_l2"]["decode_steps_n"] == steps
    assert payload["criteria"]["a_logits_rel_l2"]["verdict"] == "PASS"

    bad = _StubSession(base * 1.0005, list(range(10, 20)),
                       [x.clone() for x in states],
                       step_logits=base[:, -1:, :] * 3.0)  # decode rel L2 = 2.0
    payload2 = g1.acceptance_check(None, seq_len=seq, greedy_tokens=steps,
                                   vocab_size=vocab, ours=bad, fla=fla)
    c = payload2["criteria"]["a_logits_rel_l2"]
    assert c["decode_steps_max"] > 1.9, c
    assert c["verdict"] == "FAIL", c

