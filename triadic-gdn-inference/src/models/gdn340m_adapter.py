"""G1 adapter: HF GDN-340M (m-a-p/340M-20B-GatedDeltaNet-pure-baseline) -> author E4 GPT module.

Implements the CA-PASS'd weight map ``src/models/gdn340m_weight_map.md`` (mapping table
+ tricks T1-T6, reviewed in ``audit/CA_gdn340m_weight_map_review.md``) and the
pre-registered G1 acceptance criteria (a)-(c) of ``PHASE_G_PLAN.md`` G1.

Public API:
  build_gdn340m_state_dict(ckpt_path)   -> (state_dict_for_author_GPT, mapping_report)
  load_gdn340m(model_dir)               -> (author_gpt_module, cfg)          [CPU, fp32]
  fla_reference_logits(model_dir, ids)  -> official FLA logits               [CPU, fp32]
  acceptance_check(model_dir, ...)      -> per-criterion PASS/FAIL verdicts (+ CLI --cpu-smoke)

T1 (HEAD_DIM 128 -> 256): the author ``GPTConfig`` does NOT infer head geometry.
``third_party/TriadicLinearAttention/model.py:19`` hard-codes ``HEAD_DIM = 128`` and
``model.py:205`` asserts ``n_head * HEAD_DIM == n_embd`` against that global, so
``n_head=4`` alone would fail (4*128 != 1024). Verified against model.py: the simplest
correct route is the md T1 module rebuild: patch the module globals ``HEAD_DIM=256``
(and ``NORM_EPS`` 1e-5 -> 1e-6 per md B8) at runtime before construction. third_party
files are never modified.

DEVIATION: T1/T5 applied by runtime patch of author module globals (HEAD_DIM, NORM_EPS)
in _configure_author_module(); no third_party file is edited.
DEVIATION: L2-normalization epsilon follows the spec table value 1e-6 (author model.py:43,
FLA fused_recurrent.py:119-120), NOT the F.normalize default 1e-12 that the current
src/models/triadic_gdn_decode.py bridge code happens to use (CA review finding 7 nit);
recorded here for the CA diff.
DEVIATION: the short conv is executed by a pure-PyTorch depthwise causal conv
(_depthwise_causal_conv, tap order y[t]=sum_j w[j]*x[t-(W-1-j)] verified source-identical
between conv_split_act.py:49 and FLA causal_conv1d/ops.py:108 per md B6, unit-tested)
instead of the author's CUDA-only conv_split_act custom op (device_types="cuda").
Bridge-glue only; no state/kernel math change. Required for CPU execution.
DEVIATION: the G1 forward (prefill/decode/logits) lives in this adapter, not in
src/models/triadic_gdn_decode.py, which is left untouched: that bridge now derives D
per layer from qkv_sizes[0] // n_head but remains E4-only (arena K/V and FLA prefill are
not ported to D=256) and uses the E4 in-module sigmoid gate instead
of the T3 full-rank g_proj/silu output gate. The CUDA path here mirrors the bridge's
dtype discipline (bf16 cast of q/k/v at the kernel boundary, persistent fp32 state) and
its fused/two_pass/reference decode dispatch; the CPU path uses FLA's official pure-torch
naive_recurrent_triadic_gdn (identical algebra at E=1).
DEVIATION: on CPU the official FLA reference model runs through a runtime-only shim
(fla_cpu_shim, restored on exit) because FLA's Triton kernels cannot execute on CPU
("Pointer argument cannot be accessed from Triton (cpu tensor?)"): recurrent op ->
official naive recurrence with the exact fused_recurrent.py:114-161 algebra (l2 eps 1e-6,
sigmoid beta, decay -exp(A_log)*softplus(g+dt_bias)), ShortConvolution/causal_conv1d ->
torch ports of the same tap convention, FusedRMSNormGated/swiglu -> math-identical torch
ports, and config fuse_norm=False (nn.RMSNorm; block residual algebra provably identical,
modeling_gated_deltanet.py:137-148). GPU runs use unshimmed official code. Consequently
the CPU acceptance run validates weight mapping + bridge glue end-to-end; the
kernel-vs-kernel (fused/two_pass vs official fused_recurrent) comparison is the GPU run.
DEVIATION: g_proj is loaded as an adapter-registered bridge parameter
``transformer.h.i.attn.g_proj`` (T3; md A.2 #15); gate_out.{weight,bias} and the
gate_proj gate_rank block are zero-filled (T3; md A.2 #11/#18, B7); attn.D is DROP'd
(T4; md A.2 #14). All three are explicit entries in mapping_report.

TRITON_DEFAULT_FP_FUSION=0: assert-only when a GPU/CUDA path is touched
(acceptance_check / forward with device != cpu). Pure-CPU mode never launches Triton,
so the flag is irrelevant there; tests still set it per the G-run wrapper spec.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]          # .../triadic-gdn-inference
THIRD_PARTY = ROOT / "third_party"
FLA_PATH = THIRD_PARTY / "flash-linear-attention"
CUTE_PATH = THIRD_PARTY / "cute-triadic-gdn"
AUTHOR_PATH = THIRD_PARTY / "TriadicLinearAttention" / "model.py"
KERNELS_PATH = ROOT / "src" / "kernels"

DEFAULT_MODEL_DIR = ROOT / "checkpoints" / "gdn340m"
DEFAULT_OUT = ROOT / "results" / "end_to_end" / "opt_g1_acceptance.json"

A_MAX_REL_L2 = 1e-2        # PHASE_G_PLAN.md:24 (a)
B_MIN_GREEDY = 0.95        # PHASE_G_PLAN.md:24 (b)
OFFICIAL_STATE_SHAPE = (1, 4, 256, 256)   # md D / fused_recurrent.py:224-225 (state_v_first)
ACCEPTANCE_SEED = 20261201  # fixed seeded acceptance sequence (deterministic)

L2_EPS = 1e-6              # spec-table value (see DEVIATION: not F.normalize's 1e-12)
O_NORM_EPS = 1e-6          # official config norm_eps (md B8)


def _ensure_paths() -> None:
    for p in (FLA_PATH, CUTE_PATH, KERNELS_PATH):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_paths()


def _deviations() -> list[str]:
    """Extract DEVIATION: lines from the module docstring (single source of truth)."""
    doc = __doc__ or ""
    return [ln.removeprefix("DEVIATION: ").strip() for ln in doc.splitlines()
            if ln.startswith("DEVIATION:")]


# --------------------------------------------------------------------------------------
# Author module import (T1 geometry patch)
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _author_model_module():
    """Import third_party/TriadicLinearAttention/model.py under a private module name."""
    import importlib.util

    _ensure_paths()
    spec = importlib.util.spec_from_file_location("g1_author_model", AUTHOR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g1_author_model"] = mod   # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


def _configure_author_module(head_dim: int, norm_eps: float):
    """Patch author module globals before construction (tricks T1 + T5-optional).

    HEAD_DIM is read at runtime from module globals by TriadicGDN.__init__
    (model.py:146), Attention, and the GPT assert (model.py:205); NORM_EPS by
    nn.RMSNorm construction (model.py:190/192/212). No third_party file is edited.
    """
    mod = _author_model_module()
    mod.HEAD_DIM = int(head_dim)
    mod.NORM_EPS = float(norm_eps)
    return mod


# --------------------------------------------------------------------------------------
# Config / geometry / static expectation table (derived from model.py formulas)
# --------------------------------------------------------------------------------------

class GDN340MGeometry(dict):
    """Geometry side-channel of the author GPTConfig: head_dim/conv/norm eps."""


def author_config_and_geometry(hf_cfg: dict):
    """HF GDN config.json -> (author GPTConfig, geometry dict), md section 0.1."""
    mod = _author_model_module()
    hidden = int(hf_cfg["hidden_size"])
    n_head = int(hf_cfg["num_heads"])
    head_dim = int(hf_cfg["head_dim"])
    if hidden != n_head * head_dim:
        raise ValueError(f"geometry: hidden_size {hidden} != n_head*head_dim "
                         f"{n_head}*{head_dim} (author assert model.py:205)")
    e = int(hf_cfg.get("second_key_dim", 1))       # T2: G1 is the E=1 Gated DeltaNet case
    if e != 1:
        raise ValueError(f"G1 requires second_key_dim=1 (trick T2), got {e}")
    # The author module has no expand knob: v (and g/o) must be H*D, i.e. FLA expand 1
    # (m-a-p config.json reads expand_k=1, expand_v=1; FLA's own default is expand_v=2.0).
    for k in ("expand_k", "expand_v"):
        if float(hf_cfg.get(k, 1)) != 1.0:
            raise ValueError(f"G1 mapping requires {k}=1 (v/g/o_proj = H*D), "
                             f"got {hf_cfg.get(k)}")
    inter = hf_cfg.get("intermediate_size")
    if inter is None:
        # FLA GatedMLP rule (fla/modules/mlp.py:45-50): 2/3*hidden*ratio rounded up to 256.
        ratio = int(hf_cfg.get("hidden_ratio", 4))
        inter = int(hidden * ratio * 2 / 3)
        inter = 256 * ((inter + 255) // 256)
    cfg = mod.GPTConfig(
        block_size=int(hf_cfg.get("max_position_embeddings", 4096)),
        vocab_size=int(hf_cfg["vocab_size"]),
        n_layer=int(hf_cfg["num_hidden_layers"]),
        n_embd=hidden,
        ffn_intermediate_size=int(inter),
        mixer="gdn",
        second_key_dim=e,
        n_head=n_head,
        gate_rank=int(hf_cfg.get("gate_rank", 128)),   # author-only param; no HF counterpart
    )
    geom = GDN340MGeometry(
        head_dim=head_dim,
        conv_size=int(hf_cfg.get("conv_size", 4)),
        norm_eps=float(hf_cfg.get("norm_eps", O_NORM_EPS)),
        hidden_ratio=int(hf_cfg.get("hidden_ratio", 4)),
    )
    return cfg, geom


def expected_target_shapes(cfg, geom) -> dict[str, tuple]:
    """Static expectation table for every author-module parameter (md section 0.1).

    Derived from model.py formulas with H=cfg.n_head, D=geom['head_dim'],
    E=cfg.second_key_dim: qkv_sizes=[H*D]*3 (+[H*E]*2 when E>1, model.py:148),
    gate_sizes=[H*E, H, gate_rank] (model.py:149), gate_up=2*ffn (model.py:179).
    """
    hidden, vocab = cfg.n_embd, cfg.vocab_size
    H, E, D = cfg.n_head, cfg.second_key_dim, geom["head_dim"]
    W, gr, ffn = geom["conv_size"], cfg.gate_rank, cfg.ffn_intermediate_size
    qkv_rows = 3 * H * D + (2 * H * E if E > 1 else 0)
    gate_rows = H * E + H + gr
    shapes = {
        "transformer.wte.weight": (vocab, hidden),
        "transformer.ln_f.weight": (hidden,),
        "lm_head.weight": (vocab, hidden),
    }
    for i in range(cfg.n_layer):
        p = f"transformer.h.{i}."
        shapes.update({
            p + "ln_1.weight": (hidden,),
            p + "ln_2.weight": (hidden,),
            p + "attn.qkv_proj.weight": (qkv_rows, hidden),
            p + "attn.qkv_conv1d.weight": (qkv_rows, W),
            p + "attn.gate_proj.weight": (gate_rows, hidden),
            p + "attn.A_log": (H * E,),
            p + "attn.decay_bias": (H * E,),
            p + "attn.gate_out.weight": (H * D, gr),   # zero-init, unused (T3, A.2 #18)
            p + "attn.gate_out.bias": (H * D,),
            p + "attn.g_proj.weight": (hidden, hidden),  # bridge tensor (T3, A.2 #15)
            p + "attn.o_norm.weight": (D,),
            p + "attn.o_proj.weight": (hidden, H * D),
            p + "mlp.gate_up_proj.weight": (2 * ffn, hidden),
            p + "mlp.down_proj.weight": (hidden, ffn),
        })
    return shapes


# --------------------------------------------------------------------------------------
# Mapping plan (pure function over key -> shape) and conversion
# --------------------------------------------------------------------------------------

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GLOBAL_KEYS = {
    "model.embeddings.weight": ("transformer.wte.weight", "direct",
                                "author embedding (model.py:210); HF tie_word_embeddings=false, "
                                "independent lm_head (md A.1)"),
    "model.norm.weight": ("transformer.ln_f.weight", "direct",
                          "final RMSNorm (model.py:212 <-> FLA modeling:231)"),
    "lm_head.weight": ("lm_head.weight", "direct",
                       "author lm_head is never tied (model.py:214, md A.1)"),
}


def _layer_suffix_rules(H: int, D: int, E: int, ffn: int, gr: int) -> dict[str, tuple]:
    """suffix -> (transform, target_suffix_or_None, rows_or_None, reason); md A.2 rows 1-19."""
    return {
        "attn_norm.weight": ("direct", "ln_1.weight", None,
                             "md A.2 #1: FLA attn_norm == author ln_1 (model.py:190)"),
        "mlp_norm.weight": ("direct", "ln_2.weight", None,
                            "md A.2 #2: FLA mlp_norm == author ln_2 (model.py:192)"),
        "attn.q_proj.weight": ("rowslice", "attn.qkv_proj.weight", (0, H * D),
                               "md A.2 #3: author split order q,k,v (model.py:148,162); "
                               "row-concat keeps q block contiguous for reshape(B,T,H,D)"),
        "attn.k_proj.weight": ("rowslice", "attn.qkv_proj.weight", (H * D, 2 * H * D),
                               "md A.2 #4: k block second"),
        "attn.v_proj.weight": ("rowslice", "attn.qkv_proj.weight", (2 * H * D, 3 * H * D),
                               "md A.2 #5: v block third"),
        "attn.q_conv1d.weight": ("squeeze1+rowslice", "attn.qkv_conv1d.weight", (0, H * D),
                                 "md A.2 #6: (C,1,W)->(C,W) then q rows; channel order aligned "
                                 "with qkv_proj (no conv bias on either side, B6)"),
        "attn.k_conv1d.weight": ("squeeze1+rowslice", "attn.qkv_conv1d.weight",
                                 (H * D, 2 * H * D), "md A.2 #7"),
        "attn.v_conv1d.weight": ("squeeze1+rowslice", "attn.qkv_conv1d.weight",
                                 (2 * H * D, 3 * H * D), "md A.2 #8"),
        "attn.a_proj.weight": ("rowslice", "attn.gate_proj.weight", (0, H * E),
                               "md A.2 #9: gate_sizes[0]=H*E decay block first (model.py:149); "
                               "feeds log_alpha <-> FLA g=a_proj"),
        "attn.b_proj.weight": ("rowslice", "attn.gate_proj.weight", (H * E, H * E + H),
                               "md A.2 #10: beta block second; beta_in.sigmoid() (model.py:171) "
                               "<-> FLA use_beta_sigmoid_in_kernel"),
        "attn.A_log": ("direct", "attn.A_log", None,
                       "md A.2 #12: H*E, same init formula both sides"),
        "attn.dt_bias": ("RENAME", "attn.decay_bias", None,
                         "md A.2 #13: identical algebra -exp(A_log)*softplus(g+dt_bias) "
                         "(fused_recurrent.py:134-137 vs model.py:169)"),
        "attn.D": ("DROP", None, None,
                   "md A.2 #14, trick T4: vendored official FLA layer defines no D and passes "
                   "none to the kernel; official logits are D-free"),
        "attn.g_proj.weight": ("BRIDGE", "attn.g_proj.weight", None,
                               "md A.2 #15, trick T3: full-rank output gate applied post-kernel "
                               "by this adapter; adapter registers attn.g_proj on the module"),
        "attn.o_norm.weight": ("direct", "attn.o_norm.weight", None,
                               "md A.2 #16: GatedRMSNorm weight, D=head_dim (model.py:156)"),
        "attn.o_proj.weight": ("direct", "attn.o_proj.weight", None, "md A.2 #17"),
        "mlp.gate_proj.weight": ("concat-gate-first", "mlp.gate_up_proj.weight", (0, ffn),
                                 "md A.2 #19: author gate,up=chunk(2) (model.py:183) <-> FLA "
                                 "swiglu(gate,up) (mlp.py:71,78) => gate first"),
        "mlp.up_proj.weight": ("concat-up-second", "mlp.gate_up_proj.weight", (ffn, 2 * ffn),
                               "md A.2: up second"),
        "mlp.down_proj.weight": ("direct", "mlp.down_proj.weight", None, "md A.2: direct"),
    }


def plan_gdn340m_conversion(hf_shapes: dict[str, tuple], hf_cfg: dict) -> dict:
    """Plan every HF key -> target key / DROP, with reason. Raises on any unaccounted key.

    Pure function over key names + shapes (no tensor reads); used by
    build_gdn340m_state_dict and by the mapping-completeness test.
    """
    cfg, geom = author_config_and_geometry(hf_cfg)
    H, E, D = cfg.n_head, cfg.second_key_dim, geom["head_dim"]
    ffn, gr = cfg.ffn_intermediate_size, cfg.gate_rank
    table = expected_target_shapes(cfg, geom)
    rules = _layer_suffix_rules(H, D, E, ffn, gr)
    entries: list[dict] = []
    seen_layers: set[int] = set()

    def _entry(source, source_shape, transform, target_key, target_rows, reason):
        target_shape = None
        if target_key is not None:
            if target_key not in table:
                raise AssertionError(f"internal: target {target_key} not in expectation table")
            target_shape = table[target_key]
        entries.append({
            "source": source,
            "source_shape": list(source_shape) if source_shape is not None else None,
            "target": target_key,
            "target_shape": list(target_shape) if target_shape is not None else None,
            "target_rows": list(target_rows) if target_rows is not None else None,
            "transform": transform,
            "reason": reason,
        })

    for key in hf_shapes:
        if key in _GLOBAL_KEYS:
            target, transform, reason = _GLOBAL_KEYS[key]
            _entry(key, hf_shapes[key], transform, target, None, reason)
            continue
        m = _LAYER_KEY_RE.match(key)
        if m is None:
            raise KeyError(f"Unmapped HF key (hard error, no silent skip): {key}")
        idx, suffix = int(m.group(1)), m.group(2)
        if not 0 <= idx < cfg.n_layer:
            raise KeyError(f"HF key layer index {idx} outside n_layer={cfg.n_layer}: {key}")
        if suffix not in rules:
            raise KeyError(f"Unmapped HF key (hard error, no silent skip): {key}")
        seen_layers.add(idx)
        transform, target_suffix, rows, reason = rules[suffix]
        target = None if target_suffix is None else f"transformer.h.{idx}.{target_suffix}"
        _entry(key, hf_shapes[key], transform, target, rows, reason)

    # E4-only targets with no HF source: explicit zero-init entries (md A.2 #11/#18, B7).
    for idx in range(cfg.n_layer):
        p = f"transformer.h.{idx}."
        _entry(None, None, "ZERO_INIT", p + "attn.gate_proj.weight", (H * E + H, H * E + H + gr),
               "no HF counterpart: gate_rank block unread by the G1 bridge (T3, md A.2 #11/B7)")
        _entry(None, None, "ZERO_INIT", p + "attn.gate_out.weight", None,
               "no HF counterpart: bypassed by the g_proj bridge (T3, md A.2 #18/B7)")
        _entry(None, None, "ZERO_INIT", p + "attn.gate_out.bias", None,
               "no HF counterpart: bypassed by the g_proj bridge (T3, md A.2 #18/B7)")

    # Handle HF tie_word_embeddings=true: lm_head.weight may be absent from checkpoint.
    # The author module always has an untied lm_head, so we copy embeddings to lm_head.
    if "lm_head.weight" not in hf_shapes and "model.embeddings.weight" in hf_shapes:
        _entry(None, None, "TIED_COPY", "lm_head.weight", None,
               "HF tie_word_embeddings=true: lm_head.weight copied from model.embeddings.weight")

    # Coverage accounting: every source key present exactly once, table fully covered.
    srcs = [e["source"] for e in entries if e["source"] is not None]
    if len(srcs) != len(set(srcs)):
        raise AssertionError("duplicate source keys in plan")
    if set(srcs) != set(hf_shapes):
        missing = set(hf_shapes) - set(srcs)
        raise AssertionError(f"unaccounted HF keys (hard error): {sorted(missing)}")
    covered = {e["target"] for e in entries if e["target"] is not None}
    if covered != set(table):
        raise AssertionError(
            f"expectation table mismatch: uncovered={sorted(set(table) - covered)} "
            f"extra={sorted(covered - set(table))}")

    n_drop = sum(1 for e in entries if e["transform"] == "DROP")
    n_bridge = sum(1 for e in entries if e["transform"] == "BRIDGE")
    n_src = len(srcs)
    report = {
        "entries": entries,
        "counts": {
            "n_source": n_src,
            "n_mapped": n_src - n_drop,
            "n_drop": n_drop,
            "n_bridge": n_bridge,
            "n_target_only": sum(1 for e in entries if e["source"] is None),
            "n_targets": len(covered),
            "n_layers": cfg.n_layer,
        },
        "geometry": {"n_head": H, "head_dim": D, "second_key_dim": E,
                     "ffn_intermediate": ffn, "gate_rank": gr,
                     "conv_size": geom["conv_size"], "norm_eps": geom["norm_eps"]},
        "deviations": _deviations(),
    }
    return report


def _resolve_ckpt(ckpt_path: str | Path) -> tuple[Path, dict]:
    """Accept a directory (model.safetensors + config.json) or a safetensors file."""
    p = Path(ckpt_path)
    if p.is_dir():
        st = p / "model.safetensors"
        cfg_path = p / "config.json"
        if not st.exists():
            candidates = sorted(p.glob("*.safetensors"))
            candidates = [c for c in candidates if not c.name.endswith(".index.json")]
            if len(candidates) != 1:
                raise FileNotFoundError(f"no unique model.safetensors under {p}")
            st = candidates[0]
    else:
        st = p
        cfg_path = p.parent / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found next to checkpoint: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        hf_cfg = json.load(fh)
    return st, hf_cfg


def build_gdn340m_state_dict(ckpt_path: str | Path) -> tuple[dict, dict]:
    """Convert all HF GDN-340M keys to the author module layout (md mapping table).

    Returns (state_dict_for_author_GPT, mapping_report). mapping_report lists every
    source key -> target key (or DROP / ZERO_INIT target-only rows) with transform and
    reason. Raises KeyError/ValueError/AssertionError on any unaccounted key or shape
    mismatch -- hard error, never a silent skip.
    """
    st_path, hf_cfg = _resolve_ckpt(ckpt_path)
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        hf_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        report = plan_gdn340m_conversion(hf_shapes, hf_cfg)
        cfg, geom = author_config_and_geometry(hf_cfg)
        table = expected_target_shapes(cfg, geom)
        out: dict[str, torch.Tensor] = {}

        def _put(target_key: str, tensor: torch.Tensor, source: str) -> None:
            want = table[target_key]
            if tuple(tensor.shape) != want:
                raise ValueError(
                    f"shape mismatch for {target_key} from {source}: "
                    f"got {tuple(tensor.shape)}, expected {want}")
            if target_key in out:
                raise AssertionError(f"duplicate target key {target_key} (collision)")
            out[target_key] = tensor

        concat_targets = {
            "rowslice", "squeeze1+rowslice", "concat-gate-first", "concat-up-second",
        }
        # 1) keys that map 1:1 to one parameter (direct/RENAME/BRIDGE).
        for e in report["entries"]:
            if e["source"] is None or e["transform"] == "DROP":
                continue
            if e["transform"] in concat_targets:
                continue          # row-concat targets assembled below
            if e["transform"] not in ("direct", "RENAME", "BRIDGE"):
                raise AssertionError(f"unexpected transform {e['transform']}")
            _put(e["target"], f.get_tensor(e["source"]), e["source"])

        # 2) row-concat targets, assembled from all contributing sources in md order.
        for idx in range(report["counts"]["n_layers"]):
            p = f"model.layers.{idx}."
            qkv = torch.cat([f.get_tensor(p + s) for s in
                             ("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight")], dim=0)
            _put(f"transformer.h.{idx}.attn.qkv_proj.weight", qkv, p + "attn.{q,k,v}_proj")
            conv = torch.cat([f.get_tensor(p + s).squeeze(1) for s in
                              ("attn.q_conv1d.weight", "attn.k_conv1d.weight",
                               "attn.v_conv1d.weight")], dim=0)
            _put(f"transformer.h.{idx}.attn.qkv_conv1d.weight", conv, p + "attn.{q,k,v}_conv1d")
            a = f.get_tensor(p + "attn.a_proj.weight")
            b = f.get_tensor(p + "attn.b_proj.weight")
            gate = torch.cat([a, b, a.new_zeros(cfg.gate_rank, cfg.n_embd)], dim=0)
            _put(f"transformer.h.{idx}.attn.gate_proj.weight", gate, p + "attn.{a,b}_proj+zero")
            gate_up = torch.cat([f.get_tensor(p + "mlp.gate_proj.weight"),
                                 f.get_tensor(p + "mlp.up_proj.weight")], dim=0)
            _put(f"transformer.h.{idx}.mlp.gate_up_proj.weight", gate_up, p + "mlp.{gate,up}_proj")

    # Handle TIED_COPY entries (e.g., HF tie_word_embeddings=true: lm_head from embeddings).
    for e in report["entries"]:
        if e["transform"] == "TIED_COPY":
            target = e["target"]
            if target == "lm_head.weight":
                src_tensor = out["transformer.wte.weight"]
                _put(target, src_tensor.clone(), "TIED_COPY:model.embeddings.weight")
            else:
                raise AssertionError(f"unsupported TIED_COPY target: {target}")

    produced = set(out)
    expected_missing = {f"transformer.h.{i}.attn.gate_out.{s}"
                        for i in range(report["counts"]["n_layers"])
                        for s in ("weight", "bias")}
    if produced != set(table) - expected_missing:
        raise AssertionError(
            f"conversion coverage mismatch: missing={sorted(set(table) - expected_missing - produced)} "
            f"unexpected={sorted(produced - (set(table) - expected_missing))}")
    return out, report


# --------------------------------------------------------------------------------------
# Author module construction + weight loading
# --------------------------------------------------------------------------------------

def _register_bridge_modules(gpt, cfg) -> None:
    """T3: register the per-layer bridge output-gate linear ``attn.g_proj`` (A.2 #15)."""
    for block in gpt.transformer.h:
        if not hasattr(block.attn, "g_proj"):
            block.attn.g_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)


def _build_author_gpt(cfg, geom, device: str = "cpu"):
    """Construct the author GPT at the GDN geometry (T1 via module-global patch)."""
    mod = _configure_author_module(geom["head_dim"], geom["norm_eps"])
    if cfg.n_embd != cfg.n_head * geom["head_dim"]:
        raise ValueError("geometry: n_embd must equal n_head*head_dim")
    if device == "meta":
        orig_init = mod.GPT.init_weights
        mod.GPT.init_weights = lambda self: None   # meta tensors cannot be materialised
        try:
            with torch.device("meta"):
                gpt = mod.GPT(cfg)
                _register_bridge_modules(gpt, cfg)
        finally:
            mod.GPT.init_weights = orig_init
    else:
        gpt = mod.GPT(cfg)
        _register_bridge_modules(gpt, cfg)
    gpt.gdn_cfg = cfg
    gpt.gdn_geom = geom
    return gpt, mod


def load_gdn340m(model_dir: str | Path):
    """Build the author GPT at GDN-340M geometry (H=4, D=256, E=1) and load converted
    weights on CPU (fp32). Returns (gpt_module, cfg) with cfg = author GPTConfig
    (geometry side-channel on cfg.gdn_geom). Missing-vs-checkpoint keys are hard errors
    except gate_out.{weight,bias}, which are zero-filled (T3, md A.2 #18).
    """
    st_path, hf_cfg = _resolve_ckpt(model_dir)
    cfg, geom = author_config_and_geometry(hf_cfg)
    gpt, _ = _build_author_gpt(cfg, geom, device="cpu")
    sd, report = build_gdn340m_state_dict(st_path)
    params = dict(gpt.named_parameters())
    unexpected = sorted(set(sd) - set(params))
    if unexpected:
        raise AssertionError(f"converted keys not present in author module: {unexpected}")
    missing = set(params) - set(sd)
    allowed_missing = {f"transformer.h.{i}.attn.gate_out.{s}"
                       for i in range(cfg.n_layer) for s in ("weight", "bias")}
    if missing - allowed_missing:
        raise AssertionError(f"author parameters with no checkpoint source: "
                             f"{sorted(missing - allowed_missing)}")
    with torch.no_grad():
        gpt.load_state_dict(sd, strict=False)
        for name in allowed_missing:
            if name in params:
                params[name].zero_()          # gate_out zero-init, unused (T3)
    gpt.eval()
    gpt.gdn_mapping_report = report
    return gpt, cfg


# --------------------------------------------------------------------------------------
# Shared math: l2norm (spec eps), T3 gated norm, pure-torch causal depthwise conv
# --------------------------------------------------------------------------------------

def _l2norm(t: torch.Tensor, eps: float = L2_EPS) -> torch.Tensor:
    """L2 normalise the last dim in fp32 with the spec-table eps (model.py:43)."""
    tf = t.float()
    return tf * torch.rsqrt((tf * tf).sum(-1, keepdim=True) + eps)


def _gated_norm_gated(o: torch.Tensor, weight: torch.Tensor, g: torch.Tensor,
                      eps: float = O_NORM_EPS) -> torch.Tensor:
    """T3: official o_norm math -- RMSNorm(o) * w * silu(g) (fused_norm_gate swish gate,
    computed inline because the author GatedRMSNorm applies sigmoid(g) instead).
    """
    of = o.float()
    r = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
    y = r * weight.float() * F.silu(g.float())
    return y.to(o.dtype)


def _depthwise_causal_conv(x_bct: torch.Tensor, weight_cw: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv, FLA/author tap convention (md B6, source-identical code):
    y[t] = sum_j w[j] * x[t - (W-1-j)] (weight[0] multiplies the oldest tap).
    torch.conv1d is cross-correlation, so out[o] = sum_j w[j] * x[o-(W-1-j)] directly
    with the unflipped weight and left padding W-1.
    x: [B, C, T], weight: [C, W] -> [B, C, T].
    """
    w, c = weight_cw.shape[-1], x_bct.shape[1]
    kernel = weight_cw.reshape(c, 1, w)
    y = F.conv1d(x_bct, kernel, padding=w - 1, groups=c)
    return y[:, :, : x_bct.shape[-1]]


def second_keys(b: int, t: int, h: int, e: int, device, dtype=torch.float32) -> torch.Tensor:
    """T2 E=1 branch: k2 = q2 = ones(B, T, H, 1) (model.py:167-168)."""
    if e != 1:
        raise NotImplementedError(f"G1 adapter targets E=1 only (trick T2), got E={e}")
    return torch.ones(b, t, h, 1, device=device, dtype=dtype)


# --------------------------------------------------------------------------------------
# G1 forward: prefill + one-token decode with explicit cache (T3/T4/T6 applied)
# --------------------------------------------------------------------------------------

def _conv_apply(conv: torch.Tensor, act_channels: int) -> torch.Tensor:
    conv[..., :act_channels] = F.silu(conv[..., :act_channels])
    return conv


def _layer_gate_parts(attn, x_ln1, b: int, t: int):
    """log_alpha [B,T,H,E], beta (post-sigmoid) [B,T,H] -- identical algebra both sides."""
    H, E = attn.n_head, attn.E
    decay_in, beta_in, gate_in = attn.gate_proj(x_ln1).split(attn.gate_sizes, dim=-1)
    log_alpha = -(attn.A_log.float().exp().view(H, E)
                  * F.softplus(decay_in.float().view(b, t, H, E)
                               + attn.decay_bias.float().view(H, E)))
    return log_alpha, beta_in.sigmoid().float(), gate_in


def _attn_prefill(attn, x_ln1: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, dict]:
    """One layer's attention over T>1 tokens. CUDA: FLA chunk_triadic_gdn (bf16 q/k/v at
    the kernel boundary, fp32 state -- same dtype discipline as the E4 bridge). CPU:
    official pure-torch naive_recurrent_triadic_gdn (identical algebra at E=1).
    """
    b, t, _ = x_ln1.shape
    H, E = attn.n_head, attn.E
    D = attn.qkv_sizes[0] // H
    proj = attn.qkv_proj(x_ln1)
    conv = _depthwise_causal_conv(proj.transpose(1, 2), attn.qkv_conv1d.weight).transpose(1, 2)
    conv = _conv_apply(conv, 3 * H * D)
    q, k, v = conv.split(attn.qkv_sizes, dim=-1)
    q, k, v = (z.reshape(b, t, H, D) for z in (q, k, v))
    qn, kn = _l2norm(q), _l2norm(k)
    k2 = q2 = second_keys(b, t, H, E, x_ln1.device)
    log_alpha, beta, gate_in = _layer_gate_parts(attn, x_ln1, b, t)
    if device.type == "cuda":
        from fla.ops.triadic_gdn import chunk_triadic_gdn
        o, S = chunk_triadic_gdn(qn.to(torch.bfloat16), kn.to(torch.bfloat16),
                                 v.to(torch.bfloat16), k2, q2, log_alpha, beta,
                                 scale=D ** -0.5, output_final_state=True, cu_seqlens=None)
        o = o.float()
    else:
        from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn
        o, S = naive_recurrent_triadic_gdn(qn, kn, v, k2, q2, log_alpha, beta,
                                           scale=D ** -0.5, output_final_state=True)
    g = attn.g_proj(x_ln1).view(b, t, H, D)              # T3 bridge gate (FLA g_proj)
    o = _gated_norm_gated(o, attn.o_norm.weight, g)      # official swish-gated norm
    out = attn.o_proj(o.reshape(b, t, H * D))
    w = attn.qkv_conv1d.weight.shape[-1]
    return out, {"S": S.detach(), "hist": proj[:, -(w - 1):, :].detach().clone()}


def _attn_decode(attn, x_ln1: torch.Tensor, st: dict, decode_mode: str,
                 device: torch.device,
                 kernel_dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, dict]:
    """One layer's attention for a single token (T=1) given cache state.

    kernel_dtype: bf16 = production boundary (E4 discipline); fp32 = G1 stepwise
    prefill option (cuts per-step quantization drift vs official fp32, disclosed)."""
    b, t, _ = x_ln1.shape
    assert t == 1, f"decode expects one token, got T={t}"
    H, E = attn.n_head, attn.E
    D = attn.qkv_sizes[0] // H
    proj = attn.qkv_proj(x_ln1)                                        # [B,1,C]
    hist = torch.cat([st["hist"], proj], dim=1)                        # [B,W,C], oldest first
    conv = (hist * attn.qkv_conv1d.weight.T.to(hist.dtype)).sum(dim=1)  # [B,C]
    conv = _conv_apply(conv.view(b, 1, -1), 3 * H * D)                 # [B,1,C], silu on q,k,v
    q, k, v = conv.split(attn.qkv_sizes, dim=-1)
    q, k, v = (z.reshape(b, t, H, D) for z in (q, k, v))
    qn, kn = _l2norm(q), _l2norm(k)
    k2 = q2 = second_keys(b, t, H, E, x_ln1.device)
    log_alpha, beta, gate_in = _layer_gate_parts(attn, x_ln1, b, t)
    S = st["S"]
    if device.type == "cuda" and decode_mode in ("fused", "two_pass"):
        if decode_mode == "fused":
            from triadic_decode_fused import triadic_decode_fused
            o, S = triadic_decode_fused(qn[:, 0].to(kernel_dtype), kn[:, 0].to(kernel_dtype),
                                        v[:, 0].to(kernel_dtype), q2[:, 0], k2[:, 0],
                                        log_alpha[:, 0], beta[:, 0], S,
                                        scale=D ** -0.5, block_v=16, num_warps=8)
        else:
            from triadic_decode_two_pass import triadic_decode_two_pass
            o, S = triadic_decode_two_pass(qn[:, 0].to(kernel_dtype), kn[:, 0].to(kernel_dtype),
                                           v[:, 0].to(kernel_dtype), q2[:, 0], k2[:, 0],
                                           log_alpha[:, 0], beta[:, 0], S,
                                           scale=D ** -0.5, block_v=8, num_warps=4)
        o = o.float().unsqueeze(1)                                    # [B,1,H,D]
    else:
        from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn
        o, S = naive_recurrent_triadic_gdn(qn, kn, v, k2, q2, log_alpha, beta,
                                           scale=D ** -0.5, initial_state=S,
                                           output_final_state=True)
    g = attn.g_proj(x_ln1).view(b, t, H, D)
    o = _gated_norm_gated(o, attn.o_norm.weight, g)
    out = attn.o_proj(o.reshape(b, t, H * D))
    new_st = {"S": S.detach(), "hist": hist[:, 1:, :].detach().clone()}
    return out, new_st


class GDN340MSession:
    """Our-side runner: full-position logits (prefill) + stateful greedy decode (T=1)."""

    def __init__(self, gpt, device: str = "cpu", decode_mode: str = "fused"):
        if decode_mode not in ("fused", "two_pass", "reference"):
            raise ValueError(decode_mode)
        self.device = torch.device(device)
        if device != "cpu":
            _assert_triton_env()
        self.gpt = gpt.to(self.device).eval()
        self.decode_mode = "reference" if self.device.type == "cpu" else decode_mode
        self._cache: list[dict] | None = None

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> dict:
        ids = input_ids.reshape(1, -1).to(self.device)
        x_seq = self.gpt.transformer.wte(ids)
        cache: list[dict] = []
        try:
            for block in self.gpt.transformer.h:
                x_ln1 = block.ln_1(x_seq)
                attn_out, st = _attn_prefill(block.attn, x_ln1, self.device)
                cache.append(st)
                x_seq = x_seq + attn_out
                x_seq = x_seq + block.mlp(block.ln_2(x_seq))
            self._prefill_impl = ("chunk" if self.device.type == "cuda"
                                  else "naive_recurrent_cpu")
        except Exception as exc:            # RTX 3050 Ti SMEM cap: FLA chunk at D=256 needs 132612B > 101376B
            # (G1 runtime finding, 2026-12-01). Fallback: stepwise prefill using OUR
            # decode kernels over all T tokens — the same algebra, full-sequence
            # coverage of our kernels; disclosed as prefill_impl in the payload.
            if "OutOfResources" not in type(exc).__name__ and "shared memory" not in str(exc):
                raise
            self._prefill_impl = f"stepwise_fp32_{self.decode_mode}"
            cache = []
            for block in self.gpt.transformer.h:
                H_, E_ = block.attn.n_head, block.attn.E
                D_ = block.attn.qkv_sizes[0] // H_
                W_ = block.attn.qkv_conv1d.weight.shape[-1]
                Cproj = block.attn.qkv_proj.weight.shape[0]
                cache.append({
                    "S": torch.zeros(1, H_, E_, D_, D_, dtype=torch.float32,
                                     device=self.device),
                    "hist": torch.zeros(1, W_ - 1, Cproj, dtype=x_seq.dtype,
                                        device=self.device)})
            logits_cols = []
            T = x_seq.shape[1]
            for t in range(T):
                x = x_seq[:, t:t + 1]
                for i, block in enumerate(self.gpt.transformer.h):
                    x_ln1 = block.ln_1(x)
                    attn_out, cache[i] = _attn_decode(
                        block.attn, x_ln1, cache[i], self.decode_mode, self.device,
                        kernel_dtype=torch.float32)  # G1: fp32 stepwise prefill (drift cut)
                    x = x + attn_out
                    x = x + block.mlp(block.ln_2(x))
                x_f = self.gpt.transformer.ln_f(x)
                logits_cols.append(self.gpt.lm_head(x_f))
            logits = torch.cat(logits_cols, dim=1)
            self._cache = cache
            return {"logits": logits.float(),
                    "states": [st["S"].squeeze(2).clone() for st in cache],
                    "prefill_impl": self._prefill_impl}
        self._cache = cache
        x_seq = self.gpt.transformer.ln_f(x_seq)
        logits = self.gpt.lm_head(x_seq)
        # T6: squeeze E -> [B, H, K, V], shape-equal to official (1,4,256,256) fp32 (md D).
        states = [st["S"].squeeze(2).clone() for st in cache]
        return {"logits": logits.float(), "states": states,
                "prefill_impl": self._prefill_impl}

    @torch.no_grad()
    def decode_one(self, token_id: int) -> dict:
        if self._cache is None:
            raise RuntimeError("decode_one before prefill: no recurrent state")
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        x = self.gpt.transformer.wte(ids)
        for block, st in zip(self.gpt.transformer.h, self._cache):
            x_ln1 = block.ln_1(x)
            attn_out, st_new = _attn_decode(block.attn, x_ln1, st, self.decode_mode, self.device)
            st.update(st_new)
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        x = self.gpt.transformer.ln_f(x)
        return {"logits": self.gpt.lm_head(x).float()}

    def greedy(self, prompt_ids: torch.Tensor, n: int) -> list[int]:
        out = self.prefill(prompt_ids)
        nxt = int(out["logits"][0, -1].argmax())
        tokens: list[int] = []
        for _ in range(n):
            tokens.append(nxt)
            out = self.decode_one(nxt)
            nxt = int(out["logits"][0, -1].argmax())
        return tokens


# --------------------------------------------------------------------------------------
# Official FLA reference (CPU shim -> pure-torch official algebra; GPU unshimmed)
# --------------------------------------------------------------------------------------

def _cpu_recurrent(q, k, v, g=None, gk=None, gv=None, beta=None, scale=None,
                   initial_state=None, output_final_state=False,
                   use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                   A_log=None, dt_bias=None, use_beta_sigmoid_in_kernel=False,
                   allow_neg_eigval=False, state_v_first=False, cu_seqlens=None, **kw):
    """Official fused_recurrent_gated_delta_rule semantics on CPU at E=1.

    Re-derives exactly the kernel's internal algebra (fused_recurrent.py:114-161):
    l2 eps 1e-6 (:119-120), sigmoid beta, x2 if allow_neg_eigval (:126-129),
    decay log_alpha = -exp(A_log)*softplus(g+dt_bias) (:133-137), then the E=1
    recurrence via FLA's own official naive_recurrent_triadic_gdn reference.
    """
    if cu_seqlens is not None:
        raise NotImplementedError("CPU reference shim: cu_seqlens/varlen not supported")
    if gk is not None or gv is not None:
        raise NotImplementedError("CPU reference shim: gk/gv decay variants unsupported")
    from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn

    b, t, h = q.shape[0], q.shape[1], q.shape[2]
    q32, k32, v32 = (z.float() for z in (q, k, v))
    if use_qk_l2norm_in_kernel:
        # fused_recurrent.py:119-120  b / sqrt(sum(b^2) + 1e-6)
        q32 = q32 * torch.rsqrt((q32 * q32).sum(-1, keepdim=True) + 1e-6)
        k32 = k32 * torch.rsqrt((k32 * k32).sum(-1, keepdim=True) + 1e-6)
    beta32 = torch.ones_like(v32[..., 0]) if beta is None else beta.float()
    if use_beta_sigmoid_in_kernel:
        beta32 = torch.sigmoid(beta32)
        if allow_neg_eigval:
            beta32 = beta32 * 2
    if use_gate_in_kernel:
        if A_log is None or dt_bias is None:
            raise ValueError("use_gate_in_kernel requires A_log and dt_bias")
        log_alpha = -(A_log.float().exp() * F.softplus(g.float() + dt_bias.float()))
    else:
        log_alpha = g.float()
    log_alpha = log_alpha.view(b, t, h, 1)               # E=1 slice
    k2 = q2 = torch.ones(b, t, h, 1, device=q.device, dtype=torch.float32)
    S0 = None
    if initial_state is not None:
        S0 = initial_state.float().transpose(-1, -2).unsqueeze(2)   # [N,H,V,K] -> [B,H,1,K,V]
    o, S = naive_recurrent_triadic_gdn(q32, k32, v32, k2, q2, log_alpha, beta32,
                                       scale=scale, initial_state=S0,
                                       output_final_state=output_final_state)
    if output_final_state:
        S = S.squeeze(2)                                   # [B,H,K,V]
        if state_v_first:
            S = S.transpose(-1, -2)                        # official layout [N,H,V,K]
    return o.to(v.dtype), S


def _cpu_fused_qkv_conv(x, weight, bias=None, activation=None, cu_seqlens=None,
                        output_final_state=False, **kw):
    """FLA causal_conv1d fused-qkv path (layer line 261-267) as a torch port."""
    if cu_seqlens is not None:
        raise NotImplementedError("CPU reference shim: cu_seqlens not supported")
    y = _depthwise_causal_conv(x.transpose(1, 2), weight).transpose(1, 2)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    if bias is not None:
        y = y + bias
    return y, None


class _CPUShortConvolution(nn.Module):
    """Torch port of FLA ShortConvolution (same param name/shape: weight (C,1,W)),
    including the recurrent conv-state cache contract used with use_cache decode."""

    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **kw):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.activation = activation
        self.backend = "cpu_eager"      # attrs read by GatedDeltaNet._use_fused_qkv_conv
        self.weight = nn.Parameter(torch.empty((hidden_size, 1, kernel_size)))
        if bias:
            self.bias = nn.Parameter(torch.empty(hidden_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None):
        if cu_seqlens is not None:
            raise NotImplementedError("CPU reference shim: cu_seqlens not supported")
        w = self.weight.squeeze(1)                                  # [C, W]
        c, kw = w.shape
        if cache is None:
            y = _depthwise_causal_conv(x.transpose(1, 2), w)          # [B, C, T]
            final = x[:, -(kw - 1):, :].transpose(1, 2).contiguous() if output_final_state else None
        else:
            # x: [B, T, C], cache: [B, C, W-1] (oldest first); conv over the joined window.
            hist = torch.cat([cache, x.transpose(1, 2)], dim=-1)      # [B, C, W-1+T]
            y_full = _depthwise_causal_conv(hist, w)                  # [B, C, W-1+T]
            y = y_full[:, :, -(x.shape[1]):]
            final = hist[:, :, -(kw - 1):].contiguous() if output_final_state else None
        if self.activation in ("silu", "swish"):
            y = F.silu(y)
        if self.bias is not None:
            y = y + self.bias
        return y.transpose(1, 2), final

    def reset_parameters(self):
        nn.init.uniform_(self.weight, -1.0 / (self.kernel_size ** 0.5),
                         1.0 / (self.kernel_size ** 0.5))


class _CPUFusedRMSNormGated(nn.Module):
    """Torch port of FLA FusedRMSNormGated: y = RMSNorm(x) * weight * act(g) (fp32)."""

    def __init__(self, hidden_size, elementwise_affine=True, eps=1e-5,
                 activation="swish", **kw):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size))
            nn.init.ones_(self.weight)
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        xf = x.float()
        r = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.activation in ("swish", "silu"):
            gate = F.silu(g.float())
        else:
            gate = torch.sigmoid(g.float())
        w = self.weight.float() if self.weight is not None else 1.0
        return (r * w * gate).to(x.dtype)


def _cpu_swiglu_fwd(x, y, output_contiguous=False):
    z = F.silu(x) * y
    return z.contiguous() if output_contiguous else z


@contextlib.contextmanager
def fla_cpu_shim():
    """Runtime-only (restored on exit) CPU fallback for official FLA GatedDeltaNet.

    FLA's official recurrent/conv/norm/swiglu kernels are Triton-only and refuse CPU
    tensors; this shim substitutes math-identical pure-torch implementations while the
    official module structure, weights, and block algebra stay untouched.
    """
    import fla.layers.gated_deltanet as L
    import fla.modules.activations.ops as AOP

    names_L = ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
               "causal_conv1d", "ShortConvolution", "FusedRMSNormGated")
    saved = {n: getattr(L, n) for n in names_L}
    saved_swiglu = AOP.swiglu_fwd
    try:
        L.chunk_gated_delta_rule = _cpu_recurrent
        L.fused_recurrent_gated_delta_rule = _cpu_recurrent
        L.causal_conv1d = _cpu_fused_qkv_conv
        L.ShortConvolution = _CPUShortConvolution
        L.FusedRMSNormGated = _CPUFusedRMSNormGated
        AOP.swiglu_fwd = _cpu_swiglu_fwd
        yield
    finally:
        for n, val in saved.items():
            setattr(L, n, val)
        AOP.swiglu_fwd = saved_swiglu


def _assert_triton_env() -> None:
    """Assert-only TRITON_DEFAULT_FP_FUSION=0 whenever a GPU/Triton path is touched."""
    assert os.environ.get("TRITON_DEFAULT_FP_FUSION") == "0", (
        "TRITON_DEFAULT_FP_FUSION must be set to 0 for GPU/Triton runs "
        "(PHASE_G_PLAN.md unified run wrapper); set it before launching.")


def _fla_cpu_context(device: torch.device):
    return fla_cpu_shim() if device.type == "cpu" else contextlib.nullcontext()


class FLAReferenceSession:
    """Official GatedDeltaNetForCausalLM runner with the same (prefill/greedy/states)
    protocol as GDN340MSession, fp32, CPU (shimmed) or CUDA (unshimmed official)."""

    def __init__(self, model, device: str = "cpu"):
        self.device = torch.device(device)
        if self.device.type != "cpu":
            _assert_triton_env()
        self.model = model.to(self.device).eval()
        self._pkv = None

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> dict:
        ids = input_ids.reshape(1, -1).to(self.device)
        with _fla_cpu_context(self.device):
            out = self.model(input_ids=ids, use_cache=True)
            logits = out.logits.float()
            pkv = out.past_key_values
        self._pkv = pkv
        return {"logits": logits, "states": _fla_states(pkv)}

    @torch.no_grad()
    def decode_one(self, token_id: int) -> dict:
        if self._pkv is None:
            raise RuntimeError("decode_one before prefill: no recurrent state")
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        with _fla_cpu_context(self.device):
            out = self.model(input_ids=ids, past_key_values=self._pkv, use_cache=True)
            self._pkv = out.past_key_values
            return {"logits": out.logits.float()}

    def greedy(self, prompt_ids: torch.Tensor, n: int) -> list[int]:
        out = self.prefill(prompt_ids)
        nxt = int(out["logits"][0, -1].argmax())
        tokens: list[int] = []
        for _ in range(n):
            tokens.append(nxt)
            out = self.decode_one(nxt)
            nxt = int(out["logits"][0, -1].argmax())
        return tokens


def _fla_states(pkv) -> list[torch.Tensor]:
    """Extract per-layer recurrent states [N, HV, V, K] fp32 from the official FLA Cache."""
    states: list[torch.Tensor] = []
    if pkv is None:
        return states
    layers = getattr(pkv, "layers", None)
    if layers is None:
        return states
    for layer in layers:
        state = getattr(layer, "state", None)
        rs = state.get("recurrent_state") if isinstance(state, dict) else None
        if rs is not None:
            states.append(rs)
    return states


def load_fla_reference(model_dir: str | Path, device: str = "cpu",
                       attn_mode: str = "chunk") -> FLAReferenceSession:
    """Load the official FLA GatedDeltaNetForCausalLM from a local HF directory.

    CA B1: the pre-registered acceptance path requires the official side to run
    attn_mode='fused_recurrent' (the official fused_recurrent kernel) so that the
    comparison exercises fused/two_pass vs fused_recurrent, not chunk-vs-chunk."""
    from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

    st_path, _ = _resolve_ckpt(model_dir)
    dev = torch.device(device)
    with _fla_cpu_context(dev):
        cfg = GatedDeltaNetConfig.from_pretrained(str(st_path.parent))
        cfg.attn_mode = attn_mode  # CA B1: pre-registered official reference mode
        if dev.type == "cpu":
            # FLA's fused RMSNorm is Triton-only; nn.RMSNorm is math-identical in the
            # block algebra (modeling_gated_deltanet.py:137-148), keys unchanged.
            cfg.fuse_norm = False
        model = GatedDeltaNetForCausalLM(cfg)
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        # T4 (CA-passed weight map): checkpoint carries per-layer `attn.D`, but the
        # official FLA layer never defines or uses it (verified: zero "D" tokens in
        # fla/layers/gated_deltanet.py). Drop exactly those keys; anything else
        # unexpected is still a hard error.
        drop_D = [k for k in sd if k.endswith(".attn.D")]
        for k in drop_D:
            sd.pop(k)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise AssertionError(f"official FLA model: unexpected checkpoint keys {unexpected}")
        # Handle HF tie_word_embeddings=true: lm_head.weight may be absent from checkpoint.
        if "lm_head.weight" in missing and "model.embeddings.weight" in sd:
            with torch.no_grad():
                model.lm_head.weight.copy_(sd["model.embeddings.weight"])
            missing.remove("lm_head.weight")
        if missing:
            raise AssertionError(f"official FLA model: missing checkpoint keys {missing}")
        model.eval()
        if dev.type != "cpu":
            model.to(dev)
    return FLAReferenceSession(model, device=device)


def fla_reference_logits(model_dir: str | Path, input_ids: torch.Tensor) -> torch.Tensor:
    """Official FLA logits for acceptance (a): [1, T, vocab] float32, CPU by default."""
    session = load_fla_reference(model_dir, device="cpu")
    return session.prefill(input_ids)["logits"]


# --------------------------------------------------------------------------------------
# Acceptance criteria (a)-(c)
# --------------------------------------------------------------------------------------

def mean_positional_rel_l2(ours: torch.Tensor, fla: torch.Tensor) -> float:
    """(a) mean over positions t of ||l_ours[t] - l_fla[t]||_2 / ||l_fla[t]||_2."""
    num, den = _rel_l2_parts(ours, fla)
    return float((num / den).mean())


def max_positional_rel_l2(ours: torch.Tensor, fla: torch.Tensor) -> float:
    """(a) CA B2: per-position criterion is enforced on the MAX, not the mean —
    a single 2.0 outlier can no longer hide behind 511 small values."""
    num, den = _rel_l2_parts(ours, fla)
    return float((num / den).max())


def _rel_l2_parts(ours: torch.Tensor, fla: torch.Tensor):
    a = ours.reshape(-1, ours.shape[-1]).float()
    b = fla.reshape(-1, fla.shape[-1]).float()
    if a.shape != b.shape:
        raise ValueError(f"logit shape mismatch: ours {tuple(a.shape)} vs fla {tuple(b.shape)}")
    num = (a - b).norm(dim=-1)
    den = b.norm(dim=-1).clamp_min(1e-12)
    return num, den


def greedy_match_rate(ours_tokens, fla_tokens) -> float:
    """(b) per-token match rate of the two greedy continuations."""
    a, b = list(map(int, ours_tokens)), list(map(int, fla_tokens))
    if len(a) != len(b):
        raise ValueError(f"greedy length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("empty greedy sequences")
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def state_criterion(ours_states, fla_states,
                    official_shape=OFFICIAL_STATE_SHAPE) -> dict:
    """(c) finite + shape equality: ours (T6 E-squeeze) == official (1,4,256,256) fp32."""
    reasons: list[str] = []
    official_shape = tuple(official_shape)
    if not ours_states:
        return {"verdict": "FAIL", "reason": "no recurrent states from our side"}
    for tag, states in (("ours", ours_states), ("official", fla_states)):
        if not states:
            reasons.append(f"no recurrent states from {tag}")
            continue
        for i, s in enumerate(states):
            st = s.detach()
            if st.dtype != torch.float32:
                reasons.append(f"{tag}[{i}] dtype {st.dtype} != float32")
            if not bool(torch.isfinite(st).all()):
                reasons.append(f"{tag}[{i}] non-finite values")
            if tuple(st.shape) != official_shape:
                reasons.append(f"{tag}[{i}] shape {tuple(st.shape)} != {official_shape}")
    if len(ours_states) != len(fla_states):
        reasons.append(f"layer count mismatch: ours {len(ours_states)} vs official {len(fla_states)}")
    return {
        "verdict": "FAIL" if reasons else "PASS",
        "ours_shapes": [list(s.shape) for s in ours_states],
        "official_shapes": [list(s.shape) for s in fla_states],
        "official_shape_expected": list(official_shape),
        "all_finite": not any("non-finite" in r for r in reasons),
        "reasons": reasons,
    }


class OfficialBundleSession:
    """Plan Auditor G1 fix: replay an exported official-FLA computation bundle so the
    acceptance run loads ONLY our model (two fp32 340M models ≈ 3.3GB + context would
    OOM a 4GB card). Export happens in a separate process that loads only official."""

    def __init__(self, bundle_path: str | Path, device: str = "cpu"):
        import numpy as np
        d = np.load(str(bundle_path))
        dev = torch.device(device)
        self.device = dev
        self.logits = torch.from_numpy(d["prefill_logits"]).to(dev)
        n_layers = int(d["n_layers"])
        self.states = [torch.from_numpy(d[f"state_{i}"]).to(dev) for i in range(n_layers)]
        self.tokens = [int(x) for x in d["greedy_tokens"]]
        self.step_logits = torch.from_numpy(d["step_logits"]).to(dev)
        self.meta = {k: d[k].item() if d[k].shape == () else d[k].tolist()
                     for k in d.files if k.startswith("meta_")}
        self._ptr = 0

    def prefill(self, input_ids):
        return {"logits": self.logits, "states": self.states}

    def greedy(self, prompt_ids, n):
        return self.tokens[:n]

    def decode_one(self, token_id):
        if self._ptr >= len(self.tokens):
            raise RuntimeError("bundle exhausted")
        expected = self.tokens[self._ptr]
        if int(token_id) != expected:
            raise RuntimeError(f"bundle replay token mismatch: {token_id} != {expected}")
        lg = self.step_logits[self._ptr:self._ptr + 1].unsqueeze(0)  # [1,1,vocab]
        self._ptr += 1
        return {"logits": lg}


def export_official_bundle(model_dir: str | Path, out_path: str | Path,
                           seq_len: int = 512, greedy_tokens: int = 200,
                           seed: int = ACCEPTANCE_SEED, device: str = "cuda",
                           attn_mode: str = "fused_recurrent") -> Path:
    """One-shot official-side computation (prefill logits/states + greedy path logits),
    saved to .npz. Memory: one model only. Refuse-overwrite."""
    import numpy as np
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")
    fla = load_fla_reference(model_dir, device=device, attn_mode=attn_mode)
    gen = torch.Generator().manual_seed(seed)
    # vocab size from config quickly
    st_path, _ = _resolve_ckpt(model_dir)
    cfg = json.loads((st_path.parent / "config.json").read_text(encoding="utf-8"))
    prompt = torch.randint(0, cfg["vocab_size"], (1, seq_len), generator=gen,
                           dtype=torch.long)
    pref = fla.prefill(prompt)
    logits = pref["logits"].detach().cpu().numpy().astype("float32")
    states = [s.detach().cpu().numpy().astype("float32") for s in pref["states"]]
    tokens, step_logits = [], []
    prev = int(pref["logits"][0, -1].argmax())
    for _ in range(greedy_tokens):
        tokens.append(prev)
        o = fla.decode_one(prev)
        step_logits.append(o["logits"][0, -1].detach().cpu().numpy().astype("float32"))
        prev = int(o["logits"][0, -1].argmax())
    payload = {"prefill_logits": logits,
               "greedy_tokens": np.asarray(tokens, dtype="int64"),
               "step_logits": np.stack(step_logits),
               "n_layers": np.asarray(len(states)),
               "meta_attn_mode": np.asarray(attn_mode),
               "meta_device": np.asarray(device),
               "meta_seq_len": np.asarray(seq_len),
               "meta_greedy_tokens": np.asarray(greedy_tokens),
               "meta_seed": np.asarray(seed),
               "meta_vocab_size": np.asarray(cfg["vocab_size"])}
    for i, s in enumerate(states):
        payload[f"state_{i}"] = s
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out), **payload)
    return out


def acceptance_check(model_dir: str | Path | None = None, seq_len: int = 512,
                     greedy_tokens: int = 200, *, device: str = "cpu",
                     decode_mode: str = "fused", seed: int = ACCEPTANCE_SEED,
                     fla_attn_mode: str = "fused_recurrent",
                     vocab_size: int | None = None,
                     ours: "GDN340MSession | None" = None,
                     fla: "FLAReferenceSession | None" = None) -> dict:
    """Pre-registered G1 acceptance (PHASE_G_PLAN.md G1, md section D).

    (a) logits: MAX per-position rel-L2 <= 1e-2 (CA B2: max, not mean) on the
        512-token sequence, PLUS max per-position rel-L2 over the 200 decode
        steps — the latter is the pre-registered fused/two_pass vs official
        fused_recurrent comparison (CA B1; official side runs attn_mode=
        fla_attn_mode, default fused_recurrent);
    (b) greedy match rate >= 0.95 over greedy_tokens generated tokens;
    (c) states finite + ours (T6-squeezed) shape == official (1,4,256,256) fp32.
    `ours`/`fla` accept injected runners (stub-tested); otherwise real runners are built
    from model_dir. Returns a JSON-serializable dict with per-criterion verdicts.
    """
    if device != "cpu":
        _assert_triton_env()               # assert-only when the GPU path is touched
        if fla is None:
            raise RuntimeError(
                "GPU acceptance requires an exported official bundle "
                "(--official-bundle): loading official FLA and our model in one "
                "process needs ~3.9-4.4GB and OOMs a 4GB card (Plan Auditor G1).")
    if ours is None or fla is None:
        if model_dir is None:
            raise ValueError("model_dir required when runners are not injected")
        if ours is None:
            gpt, cfg = load_gdn340m(model_dir)
            vocab_size = vocab_size or cfg.vocab_size
            ours = GDN340MSession(gpt, device=device, decode_mode=decode_mode)
        if fla is None:
            fla = load_fla_reference(model_dir, device=device, attn_mode=fla_attn_mode)
    if vocab_size is None:
        raise ValueError("vocab_size required when runners are injected")

    gen = torch.Generator().manual_seed(seed)
    prompt = torch.randint(0, vocab_size, (1, seq_len), generator=gen, dtype=torch.long)

    ours_pref = ours.prefill(prompt)
    fla_pref = fla.prefill(prompt)

    rel_mean = mean_positional_rel_l2(ours_pref["logits"], fla_pref["logits"])
    rel_max = max_positional_rel_l2(ours_pref["logits"], fla_pref["logits"])

    ours_tok = ours.greedy(prompt, greedy_tokens)
    fla_tok = fla.greedy(prompt, greedy_tokens)
    rate = greedy_match_rate(ours_tok, fla_tok)

    # CA B1: decode-step comparison — feed the OFFICIAL greedy path to both
    # sessions, our side executes the fused/two_pass decode kernel, the official
    # side executes attn_mode=fla_attn_mode (fused_recurrent). Compare max
    # per-position rel-L2 across all decode steps.
    ours_d = ours.prefill(prompt)
    fla_d = fla.prefill(prompt)
    step_rels = []
    prev = int(fla_d["logits"][0, -1].argmax())
    for _ in range(greedy_tokens):
        o_out = ours.decode_one(prev)
        f_out = fla.decode_one(prev)
        step_rels.append(max_positional_rel_l2(o_out["logits"], f_out["logits"]))
        prev = int(f_out["logits"][0, -1].argmax())
    decode_rel_max = max(step_rels) if step_rels else float("nan")

    a_verdict = ("PASS" if (rel_max <= A_MAX_REL_L2 and decode_rel_max <= A_MAX_REL_L2)
                 else "FAIL")
    b_verdict = "PASS" if rate >= B_MIN_GREEDY else "FAIL"

    c = state_criterion(ours_pref.get("states", []), fla_pref.get("states", []))

    criteria = {
        "a_logits_rel_l2": {
            "criterion": "(a) per-position logits relative L2 vs official FLA — "
                         "max over positions (prefill) and max over decode steps "
                         "(fused/two_pass vs official fused_recurrent)",
            "metric": "max_t ||l_ours[t]-l_fla[t]||_2 / ||l_fla[t]||_2",
            "operator": "<=", "limit": A_MAX_REL_L2,
            "value": max(rel_max, decode_rel_max),
            "prefill_max": rel_max, "prefill_mean": rel_mean,
            "decode_steps_max": decode_rel_max, "decode_steps_n": len(step_rels),
            "official_attn_mode": fla_attn_mode,
            "seq_len": seq_len, "verdict": a_verdict,
        },
        "b_greedy_match_rate": {
            "criterion": "(b) greedy decode token match rate vs official FLA",
            "metric": "matches / greedy_tokens", "operator": ">=",
            "limit": B_MIN_GREEDY, "value": rate, "n_tokens": greedy_tokens,
            "ours_tokens": ours_tok, "official_tokens": fla_tok, "verdict": b_verdict,
        },
        "c_state_finite_shape": {
            "criterion": "(c) finite states + shape == official (1,4,256,256) fp32",
            **c,
        },
    }
    overall = "PASS" if all(cr["verdict"] == "PASS" for cr in criteria.values()) else "FAIL"
    payload = {
        "overall": overall,
        "criteria": criteria,
        "config": {"model_dir": str(model_dir), "seq_len": seq_len,
                   "greedy_tokens": greedy_tokens, "device": device,
                   "decode_mode": ours.decode_mode if hasattr(ours, "decode_mode") else decode_mode,
                   "fla_attn_mode": fla_attn_mode,
                   "prefill_impl": getattr(ours, "_prefill_impl", None),
                   "seed": seed, "vocab_size": vocab_size,
                   "thresholds": {"a": A_MAX_REL_L2, "b": B_MIN_GREEDY,
                                  "official_state_shape": list(OFFICIAL_STATE_SHAPE)}},
        "env": {"TRITON_DEFAULT_FP_FUSION": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
                "triton_flag_note": "irrelevant for pure-CPU mode (no Triton kernel is "
                                    "launched); asserted to be 0 when device != cpu",
                "cuda_available": torch.cuda.is_available(),
                "torch": torch.__version__},
        "deviations": _deviations(),
    }
    report = getattr(ours, "gpt", None)
    if report is not None and hasattr(report, "gdn_mapping_report"):
        payload["weight_map"] = report.gdn_mapping_report["counts"]
    return payload


def write_acceptance_result(path: str | Path, payload: dict) -> Path:
    """Refuse-overwrite writer (never clobber results/)."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"refuse-overwrite: {p} already exists; not writing")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=list)
    return p


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="G1 GDN-340M adapter acceptance")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--greedy-tokens", type=int, default=200)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--decode-mode", default="fused",
                    choices=("fused", "two_pass", "reference"))
    ap.add_argument("--seed", type=int, default=ACCEPTANCE_SEED)
    ap.add_argument("--fla-attn-mode", default="fused_recurrent",
                    choices=("chunk", "fused_recurrent"),
                    help="official FLA attn_mode for the reference side "
                         "(pre-registered: fused_recurrent; CA B1)")
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="tiny wiring check: seq_len=32, greedy_tokens=8, device=cpu")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="JSON output path; refuses to overwrite an existing file")
    ap.add_argument("--export-official", default=None, metavar="NPZ",
                    help="Plan Auditor G1 fix: run ONLY the official model once, export "
                         "prefill logits/states + greedy path logits to NPZ, exit")
    ap.add_argument("--official-bundle", default=None, metavar="NPZ",
                    help="replay an exported official bundle so this process loads only "
                         "our model (4GB card OOM avoidance)")
    ap.add_argument("--no-write", action="store_true", help="stdout only")
    return ap.parse_args(argv)


def _resolve_sizes(args: argparse.Namespace) -> tuple[int, int, str]:
    """Apply --cpu-smoke (tiny wiring sizes) on top of the plain size flags."""
    if args.cpu_smoke:
        return 32, 8, "cpu"
    return args.seq_len, args.greedy_tokens, args.device


def main(argv=None) -> int:
    args = _parse_args(argv)
    seq_len, greedy, device = _resolve_sizes(args)
    if args.export_official:
        out = export_official_bundle(args.model_dir, args.export_official,
                                     seq_len=seq_len, greedy_tokens=greedy,
                                     seed=args.seed, device=device,
                                     attn_mode=args.fla_attn_mode)
        print(json.dumps({"official_bundle": str(out)}, indent=2))
        return 0
    fla_injected = None
    if args.official_bundle:
        fla_injected = OfficialBundleSession(args.official_bundle, device=device)
        # CA B3: validate bundle provenance against the current run's expectations
        meta = fla_injected.meta
        checks = {"meta_seq_len": seq_len, "meta_greedy_tokens": greedy,
                  "meta_seed": args.seed, "meta_attn_mode": args.fla_attn_mode}
        for k, expected in checks.items():
            if meta.get(k) not in (None, expected):
                raise SystemExit(f"official bundle provenance mismatch: {k}="
                                 f"{meta.get(k)} != {expected}")
    payload = acceptance_check(args.model_dir, seq_len=seq_len, greedy_tokens=greedy,
                               device=device, decode_mode=args.decode_mode,
                               seed=args.seed, fla_attn_mode=args.fla_attn_mode,
                               fla=fla_injected)
    print(json.dumps(payload, indent=2, default=list))
    if not args.no_write:
        try:
            write_acceptance_result(args.out, payload)
            print(f"[gdn340m_adapter] wrote {args.out}", file=sys.stderr)
        except FileExistsError as exc:
            print(f"[gdn340m_adapter] {exc}", file=sys.stderr)
            return 2
    return 0 if payload["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
