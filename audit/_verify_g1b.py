"""Adversarial verification of G1B adapter v2 against CA-passed weight map and plan."""
import sys, os, json, traceback
sys.path.insert(0, r"D:\experiment-tzh\triadic-gdn-inference\src\models")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch
import gdn1300m_adapter as g1b

REPO = r"D:\experiment-tzh\triadic-gdn-inference"
CKPT = os.path.join(REPO, "checkpoints", "gdn1300m")
results = {}
errors = []

def check(name, fn):
    try:
        ok = fn()
        results[name] = "PASS" if ok else "FAIL"
    except Exception as e:
        results[name] = f"ERROR: {e}"
        errors.append(f"[{name}] {traceback.format_exc()}")

# -----------------------------------------------------------------------
# T7: construction glue — assert bypass + ALL shape-dependent attrs
# -----------------------------------------------------------------------
def t7_check():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 24, "vocab_size": 32000, "conv_size": 4,
        "max_position_embeddings": 4096, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    gpt, mod = g1b._build_author_gpt(cfg, geom, device="cpu")

    n_blocks = len(gpt.transformer.h)
    all_n_head4 = all(b.attn.n_head == 4 for b in gpt.transformer.h)
    all_qkv_1024 = all(b.attn.qkv_sizes == [1024, 1024, 1024] for b in gpt.transformer.h)
    all_gate_sizes = all(b.attn.gate_sizes == [4, 4, 128] for b in gpt.transformer.h)

    g_proj_ok = True
    for i, block in enumerate(gpt.transformer.h):
        a = block.attn
        if a.qkv_proj.weight.shape != (3072, 2048):
            print(f"  T7 FAIL layer {i}: qkv_proj shape={tuple(a.qkv_proj.weight.shape)}")
            return False
        if a.qkv_conv1d.weight.shape != (3072, 4):
            print(f"  T7 FAIL layer {i}: qkv_conv1d shape={tuple(a.qkv_conv1d.weight.shape)}")
            return False
        if a.gate_proj.weight.shape != (136, 2048):
            print(f"  T7 FAIL layer {i}: gate_proj shape={tuple(a.gate_proj.weight.shape)}")
            return False
        if a.A_log.shape != (4,):
            print(f"  T7 FAIL layer {i}: A_log shape={tuple(a.A_log.shape)}")
            return False
        if a.decay_bias.shape != (4,):
            print(f"  T7 FAIL layer {i}: decay_bias shape={tuple(a.decay_bias.shape)}")
            return False
        if a.gate_out.weight.shape != (1024, 128):
            print(f"  T7 FAIL layer {i}: gate_out weight shape={tuple(a.gate_out.weight.shape)}")
            return False
        if a.gate_out.bias.shape != (1024,):
            print(f"  T7 FAIL layer {i}: gate_out bias shape={tuple(a.gate_out.bias.shape)}")
            return False
        if a.o_proj.weight.shape != (2048, 1024):
            print(f"  T7 FAIL layer {i}: o_proj shape={tuple(a.o_proj.weight.shape)}")
            return False
        if hasattr(a, "g_proj"):
            if a.g_proj.out_features != 1024:
                print(f"  T7 FAIL layer {i}: g_proj.out_features={a.g_proj.out_features} (expected 1024)")
                g_proj_ok = False
        else:
            print(f"  T7 FAIL layer {i}: g_proj missing")
            g_proj_ok = False

    if not (all_n_head4 and all_qkv_1024 and all_gate_sizes and g_proj_ok and n_blocks == 24):
        print(f"  T7 FAIL: n_blocks={n_blocks}, all_n_head4={all_n_head4}, all_qkv={all_qkv_1024}, gate_sizes={all_gate_sizes}, g_proj_ok={g_proj_ok}")
        return False

    # Forward pass smoke test
    gpt.eval()
    ids = torch.randint(0, 32000, (1, 8))
    sess = g1b.GDN1300MSession(gpt, device="cpu")
    out = sess.prefill(ids)
    logits_ok = out["logits"].shape == (1, 8, 32000)
    states_ok = len(out["states"]) == 24 and all(tuple(s.shape) == (1, 4, 256, 256) for s in out["states"])
    finite_ok = all(bool(s.isfinite().all()) for s in out["states"])
    if not (logits_ok and states_ok and finite_ok):
        print(f"  T7 FAIL forward: logits_shape={out['logits'].shape}, states_ok={states_ok}, finite={finite_ok}")
        return False
    print("  T7 PASS: n_head=4 post-construction, all 24 layers, g_proj.out_features=1024, forward pass OK")
    return True

# -----------------------------------------------------------------------
# T8: identity conv applied to ALL 24 layers
# -----------------------------------------------------------------------
def t8_check():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 24, "vocab_size": 32000, "conv_size": 4,
        "max_position_embeddings": 4096, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    gpt, _ = g1b._build_author_gpt(cfg, geom, device="cpu")

    all_identity = True
    for i, block in enumerate(gpt.transformer.h):
        w = block.attn.qkv_conv1d.weight.detach()
        expected = torch.zeros(3072, 4)
        expected[:, -1] = 1.0
        if not torch.allclose(w, expected, atol=1e-7):
            print(f"  T8 FAIL layer {i}: conv weight not identity [0,0,0,1]")
            all_identity = False

    if not all_identity:
        return False
    print("  T8 PASS: identity [0,0,0,1] applied to all 24 layers")
    return True

# -----------------------------------------------------------------------
# T10: tied lm_head — true Parameter share (data_ptr equal)
# -----------------------------------------------------------------------
def t10_check():
    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 2048, "num_heads": 4, "head_dim": 256,
        "num_hidden_layers": 1, "vocab_size": 32000, "conv_size": 4,
        "max_position_embeddings": 4096, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 5632, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 128,
    }
    cfg, geom = g1b.author_config_and_geometry(hf_cfg)
    gpt, _ = g1b._build_author_gpt(cfg, geom, device="cpu")

    wte_ptr = gpt.transformer.wte.weight.data_ptr()
    lm_ptr = gpt.lm_head.weight.data_ptr()
    ptr_ok = (wte_ptr == lm_ptr)

    with torch.no_grad():
        gpt.transformer.wte.weight[0, 0] = -999.0
    mutation_ok = (gpt.lm_head.weight[0, 0].item() == -999.0)

    if not (ptr_ok and mutation_ok):
        print(f"  T10 FAIL: ptr match={ptr_ok}, mutation={mutation_ok}")
        return False
    print(f"  T10 PASS: true Parameter share (data_ptr={wte_ptr}), mutation propagates")
    return True

# -----------------------------------------------------------------------
# Conversion function
# -----------------------------------------------------------------------
def conversion_check():
    import tempfile, json as json_mod
    from safetensors.torch import save_file

    hf_cfg = {
        "model_type": "gated_deltanet",
        "architectures": ["GatedDeltaNetForCausalLM"],
        "hidden_size": 32, "num_heads": 2, "head_dim": 16,
        "num_hidden_layers": 1, "vocab_size": 16, "conv_size": 4,
        "max_position_embeddings": 64, "norm_eps": 1e-6, "hidden_ratio": 4,
        "intermediate_size": 64, "expand_k": 1, "expand_v": 1,
        "tie_word_embeddings": True, "use_short_conv": False,
        "use_gate": True, "gate_rank": 8,
    }
    h = 32; H = 2; D = 16; gr = 8; ffn = 64; V = 16
    tensors = {
        "model.embeddings.weight": torch.randn(V, h),
        "model.norm.weight": torch.randn(h),
        "lm_head.weight": torch.randn(V, h),
        "model.layers.0.attn_norm.weight": torch.randn(h),
        "model.layers.0.mlp_norm.weight": torch.randn(h),
        "model.layers.0.attn.q_proj.weight": torch.randn(H*D, h),
        "model.layers.0.attn.k_proj.weight": torch.randn(H*D, h),
        "model.layers.0.attn.v_proj.weight": torch.randn(H*D, h),
        "model.layers.0.attn.a_proj.weight": torch.randn(H*1, h),
        "model.layers.0.attn.b_proj.weight": torch.randn(H, h),
        "model.layers.0.attn.A_log": torch.randn(H*1),
        "model.layers.0.attn.dt_bias": torch.randn(H*1),
        "model.layers.0.attn.D": torch.randn(H*1),
        "model.layers.0.attn.g_proj.weight": torch.randn(h, h),
        "model.layers.0.attn.o_norm.weight": torch.randn(D),
        "model.layers.0.attn.o_proj.weight": torch.randn(h, H*D),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(2*ffn, h),
        "model.layers.0.mlp.down_proj.weight": torch.randn(h, ffn),
    }
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = os.path.join(td, "ckpt")
        os.makedirs(ckpt_dir)
        save_file(tensors, os.path.join(ckpt_dir, "model.safetensors"))
        with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
            json_mod.dump(hf_cfg, f)
        sd, report = g1b.build_gdn1300m_state_dict(ckpt_dir)

    qkv_shape = tuple(sd.get("transformer.h.0.attn.qkv_proj.weight", torch.tensor([])).shape)
    gate_shape = tuple(sd.get("transformer.h.0.attn.gate_proj.weight", torch.tensor([])).shape)
    qkv_ok = qkv_shape == (3*H*D, h)
    gate_ok = gate_shape == (H*1 + H + gr, h)
    no_conv = not any("qkv_conv1d" in k for k in sd)
    no_gate_out = not any("gate_out" in k for k in sd)

    if not (qkv_ok and gate_ok and no_conv and no_gate_out):
        print(f"  CONVERSION FAIL: qkv_shape={qkv_shape} (expected {(3*H*D,h)}), "
              f"gate_shape={gate_shape} (expected {(H*1+H+gr,h)}), "
              f"no_conv={no_conv}, no_gate_out={no_gate_out}")
        return False
    print(f"  CONVERSION PASS: qkv shape={qkv_shape}, gate_proj shape={gate_shape}, "
          f"no qkv_conv1d={no_conv}, no gate_out={no_gate_out}")
    return True

# -----------------------------------------------------------------------
# NLL gate + swap-probe (implementation check)
# -----------------------------------------------------------------------
def nll_gate_check():
    import inspect
    src = inspect.getsource(g1b.nll_gate_g1b)
    one_shot = "if our_nll > NLL_GATE_THRESHOLD and swap_probe:" in src
    dual_disc = "swap_probe_done" in src and "swap_nll" in src and "swap_verdict" in src
    # Verify it runs without error
    try:
        res = g1b.nll_gate_g1b(CKPT, device="cpu", swap_probe=True)
        verdict_ok = res.get("verdict") in ("PASS", "ABORT_FLOOR", "ORDER_SWAP_FLOOR")
        has_fields = all(k in res for k in ("nll", "threshold", "verdict", "swap_probe_done"))
        if not verdict_ok:
            print(f"  NLL_GATE FAIL: unexpected verdict={res.get('verdict')}")
            return False
        print(f"  NLL_GATE PASS: one_shot={one_shot}, dual_disc={dual_disc}, verdict={res['verdict']}, fields_ok={has_fields}")
        return True
    except Exception as e:
        print(f"  NLL_GATE ERROR: {e}")
        return False

# -----------------------------------------------------------------------
# A3 export-bundle
# -----------------------------------------------------------------------
def a3_check():
    has_session = hasattr(g1b, "OfficialBundleSession")
    has_export = hasattr(g1b, "export_official_bundle")
    session_ok = False
    if has_session:
        import tempfile, numpy as np
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            np.savez(f.name,
                     prefill_logits=np.zeros((1, 8, 32000), dtype=np.float32),
                     n_layers=np.int64(1),
                     state_0=np.zeros((1, 4, 256, 256), dtype=np.float32),
                     greedy_tokens=np.array([1, 2, 3], dtype=np.int64),
                     step_logits=np.zeros((3, 1, 32000), dtype=np.float32),
                     meta_n_head=np.int64(4),
                     meta_head_dim=np.int64(256))
            try:
                sess = g1b.OfficialBundleSession(f.name, device="cpu")
                session_ok = (hasattr(sess, "prefill") and hasattr(sess, "greedy") and
                              hasattr(sess, "decode_one"))
            except Exception as e:
                print(f"  A3 session instantiate error: {e}")
    export_ok = has_export and callable(getattr(g1b, "export_official_bundle"))
    if not (has_session and has_export and session_ok and export_ok):
        print(f"  A3 FAIL: has_session={has_session}, has_export={has_export}, session_ok={session_ok}")
        return False
    print(f"  A3 PASS: OfficialBundleSession + export_official_bundle exist, session has prefill/greedy/decode_one")
    return True

# -----------------------------------------------------------------------
# Run all checks
# -----------------------------------------------------------------------
check("T7_construction_glue", t7_check)
check("T8_identity_conv", t8_check)
check("T10_tied_lm_head", t10_check)
check("CONVERSION_shapes", conversion_check)
check("NLL_gate_swap_probe", nll_gate_check)
check("A3_export_bundle", a3_check)

print("\n=== VERIFICATION RESULTS ===")
for k, v in results.items():
    status = "PASS" if v == "PASS" else "FAIL"
    print(f"  [{status}] {k}: {v}")

if errors:
    print("\n=== ERRORS ===")
    for e in errors:
        print(e)

all_pass = all(v == "PASS" for v in results.values())
print(f"\nAll checks passed: {all_pass}")
sys.exit(0 if all_pass else 1)
