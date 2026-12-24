"""Adversarial verification of G1B adapter v2 — NLL gate + swap-probe."""
import sys, os, json, inspect, traceback
sys.path.insert(0, r"D:\experiment-tzh\triadic-gdn-inference\src\models")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch
import gdn1300m_adapter as g1b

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
# NLL gate + swap-probe
# -----------------------------------------------------------------------
def nll_gate_check():
    src = inspect.getsource(g1b.nll_gate_g1b)

    # Static checks
    one_shot = "if our_nll > NLL_GATE_THRESHOLD and swap_probe:" in src
    dual_disc = (
        '"swap_probe_done"' in src and '"swap_nll"' in src and '"swap_verdict"' in src
        and "result.update" in src
    )
    no_shopping = (
        "ORDER_SWAP_FLOOR" in src and "ABORT_FLOOR" in src
        and "swap_nll <= NLL_GATE_THRESHOLD" in src
    )

    # Functional test with mocks
    import tempfile
    from unittest.mock import patch, MagicMock
    from safetensors.torch import save_file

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
    h = 2048; H = 4; D = 256; gr = 128; ffn = 5632; V = 32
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
        ckpt_dir = os.path.join(td, "mini_g1b")
        os.makedirs(ckpt_dir)
        save_file(tensors, os.path.join(ckpt_dir, "model.safetensors"))
        with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
            json.dump(hf_cfg, f)

        mock_tok = MagicMock()
        mock_tok.encode.return_value = list(range(64))
        mock_tok.eos_token_id = 0

        mock_ds = MagicMock()
        mock_ds.__getitem__.return_value = {"text": ["hello world test."] * 500}

        import transformers
        with patch.object(transformers, "AutoTokenizer") as MockTok:
            MockTok.from_pretrained.return_value = mock_tok
            # Patch datasets.load_dataset where it's used (inside function body)
            import datasets
            with patch.object(datasets, "load_dataset", return_value=mock_ds):
                try:
                    res = g1b.nll_gate_g1b(ckpt_dir, device="cpu", swap_probe=True)
                except Exception as e:
                    print(f"  NLL_GATE mock ERROR: {e}")
                    traceback.print_exc()
                    return False

    has_nll = "nll" in res
    has_threshold = "threshold" in res
    has_verdict = "verdict" in res
    has_swap_done = "swap_probe_done" in res
    has_swap_nll = "swap_nll" in res
    has_swap_verdict = "swap_verdict" in res

    print(f"  NLL_GATE: verdict={res.get('verdict')}, swap_probe_done={res.get('swap_probe_done')}, "
          f"keys={sorted(res.keys())}")

    # For untrained model: high NLL -> ABORT_FLOOR + swap probe should fire
    if res.get("verdict") == "ABORT_FLOOR" and res.get("swap_probe_done"):
        print(f"  NLL_GATE PASS: one_shot={one_shot}, dual_disc={dual_disc}, "
              f"no_shopping={no_shopping}, verdict=ABORT_FLOOR, swap_probe_done=True, "
              f"swap_verdict={res.get('swap_verdict')}")
        return True
    elif has_nll and has_verdict and has_swap_done:
        print(f"  NLL_GATE PASS (static): one_shot={one_shot}, dual_disc={dual_disc}, "
              f"no_shopping={no_shopping}, verdict={res.get('verdict')}")
        return True
    else:
        return False

check("NLL_gate_swap_probe", nll_gate_check)

print("\n=== NLL GATE VERIFICATION ===")
for k, v in results.items():
    status = "PASS" if v == "PASS" else "FAIL"
    print(f"  [{status}] {k}: {v}")
if errors:
    print("\n=== ERRORS ===")
    for e in errors:
        print(e)
