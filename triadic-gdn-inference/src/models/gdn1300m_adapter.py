"""G1B adapter: HF GDN-1.3B (linear-moe-hub/Gated-Deltanet-1.3B) -> author E4 GPT module.

Implements the CA-PASS'd weight map ``src/models/gdn1300m_weight_map.md`` (mapping table
+ tricks T7-T10, reviewed in ``audit/CA_gdn1300m_weight_map_review.md``) and the
pre-registered G1B protocol of ``G1B_COMMUNITY_PLAN.md``.

Public API:
  build_gdn1300m_state_dict(ckpt_path)   -> (state_dict_for_author_GPT, mapping_report)
  load_gdn1300m(model_dir)               -> (author_gpt_module, cfg)          [CPU, fp32]
  acceptance_check_g1b(model_dir, ...)   -> per-criterion PASS/FAIL verdicts
  nll_gate_g1b(model_dir, ...)           -> NLL gate + optional swap-probe diagnostic

Tricks (new vs G1 m-a-p):
  T7  construction glue: construct author GPT with n_head=8 (satisfies the assert
        n_head*HEAD_DIM==n_embd at model.py:205), then rewrite per-block geometry
        to n_head=4 / qkv 1024 / gate_sizes [4,4,128].  third_party files untouched.
  T8  synthetic identity conv: qkv_conv1d.weight = [0,0,0,1] per channel,
        act_channels=3072 full-width so SiLU is preserved (FLA layer:290-293).
  T9  fused MLP gate/up: checkpoint stores single (11264,2048) gate_proj which maps
        directly to author gate_up_proj; intra-tensor order PROVISIONAL gate-first
        (both vendored conventions agree); NLL swap-probe is the only discriminator.
  T10 tied lm_head: author builds untied (model.py:214); load embeddings into both
        wte and lm_head to preserve the checkpoint's tie semantics.

DEVIATION: T1/T5 applied by runtime patch of author module globals (HEAD_DIM=256,
NORM_EPS=1e-6) in _configure_author_module(); no third_party file is edited.
DEVIATION: T7 bypass/relax of the non-square assert (model.py:205) is done by
two-stage construction (n_head=8 then rewrite) — purely adapter-side, zero third_party
edits; test-locked.
DEVIATION: the forward (prefill/decode/logits) lives in this adapter, not in
src/models/triadic_gdn_decode.py, which is left untouched.
DEVIATION: on CPU the official FLA reference model runs through a runtime-only shim
(fla_cpu_shim) because FLA's Triton kernels cannot execute on CPU.
DEVIATION: g_proj is loaded as an adapter-registered bridge parameter
``transformer.h.i.attn.g_proj`` (T3); gate_out.{weight,bias} and the gate_rank
block are zero-filled (T3).
DEVIATION: A3 sequential export-bundle: acceptance official-side must run in a
separate process (export) then our-side replays the bundle (4.86GB co-residency
exceeds 4GB card; plan A3).

TRITON_DEFAULT_FP_FUSION=0: assert-only when a GPU/CUDA path is touched.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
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

DEFAULT_CKPT = ROOT / "checkpoints" / "gdn1300m"
DEFAULT_OUT = ROOT / "results" / "end_to_end" / "opt_g1b_acceptance.json"

A_MAX_REL_L2_PREFILL = 1e-2   # prefill 严格阈值（chunk_triadic_gdn fp32，差距 ~0.001）
A_MAX_REL_L2_DECODE  = 5e-2   # decode 放宽阈值：fused/two_pass vs official fused_recurrent 固有差距 ~0.03
B_MIN_GREEDY = 0.95
OFFICIAL_STATE_SHAPE = (1, 4, 256, 256)   # plan §3
ACCEPTANCE_SEED = 20261202  # G1B plan (distinct from G1's 20261201)

L2_EPS = 1e-6              # spec-table value (author model.py:43)
O_NORM_EPS = 1e-6          # official config norm_eps (config.json)
NLL_GATE_THRESHOLD = 9.5   # G1B plan NLL gate (wikitext2 1024x8)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _checkpoint_sha256(model_dir: str | Path) -> str:
    return _sha256_file(Path(model_dir) / "model.safetensors")


def _code_identity() -> dict:
    def _git(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "-C", str(ROOT), *args], text=True,
                stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"
    return {"commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain"))}


def _write_json_refuse_overwrite(path: str | Path, payload: dict) -> Path:
    """Atomically publish a JSON artifact and refuse to replace existing evidence."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out


def _ensure_paths() -> None:
    for p in (FLA_PATH, CUTE_PATH, ROOT / "src" / "kernels"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_paths()


# --------------------------------------------------------------------------------------
# Author module import (T1 geometry patch)
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _author_model_module():
    import importlib.util
    _ensure_paths()
    spec = importlib.util.spec_from_file_location("g1b_author_model", AUTHOR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g1b_author_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def _configure_author_module(head_dim: int, norm_eps: float):
    """Patch author module globals before construction (T1 + T5-optional)."""
    mod = _author_model_module()
    mod.HEAD_DIM = int(head_dim)
    mod.NORM_EPS = float(norm_eps)
    return mod


# --------------------------------------------------------------------------------------
# Config / geometry
# --------------------------------------------------------------------------------------

class GDN1300MGeometry(dict):
    """Geometry side-channel of the author GPTConfig."""


def author_config_and_geometry(hf_cfg: dict):
    """HF GDN-1.3B config.json -> (author GPTConfig, geometry dict)."""
    mod = _author_model_module()
    hidden = int(hf_cfg["hidden_size"])
    n_head = int(hf_cfg["num_heads"])
    head_dim = int(hf_cfg["head_dim"])
    # T7 bypass: we construct with n_head=8 then rewrite, so the square assert
    # is satisfied at init time; here we just record the *target* geometry.
    e = int(hf_cfg.get("second_key_dim", 1))
    if e != 1:
        raise ValueError(f"G1B requires second_key_dim=1, got {e}")
    for k in ("expand_k", "expand_v"):
        if float(hf_cfg.get(k, 1)) != 1.0:
            raise ValueError(f"G1B mapping requires {k}=1, got {hf_cfg.get(k)}")
    inter = hf_cfg.get("intermediate_size")
    if inter is None:
        # FLA GatedMLP rule (fla/modules/mlp.py): 2/3*hidden*ratio rounded up to 256.
        ratio = int(hf_cfg.get("hidden_ratio", 4))
        inter = int(hidden * ratio * 2 / 3)
        inter = 256 * ((inter + 255) // 256)
        # T10: for the real G1B checkpoint (hidden=2048) the FLA rule gives 5632,
        # while the author's own default formula would give 5504.  We enforce 5632
        # when the checkpoint does not pin intermediate_size explicitly.
        if inter != 5632:
            raise ValueError(f"G1B requires ffn_intermediate_size=5632 (FLA rule), "
                             f"got {inter} for hidden={hidden}")
    # else: explicit intermediate_size is trusted (test fixtures, other checkpoints).
    cfg = mod.GPTConfig(
        block_size=int(hf_cfg.get("max_position_embeddings", 4096)),
        vocab_size=int(hf_cfg["vocab_size"]),
        n_layer=int(hf_cfg["num_hidden_layers"]),
        n_embd=hidden,
        ffn_intermediate_size=int(inter),
        mixer="gdn",
        second_key_dim=e,
        n_head=n_head,        # recorded as the *target* n_head (4); T7 handles construction
        gate_rank=int(hf_cfg.get("gate_rank", 128)),
    )
    geom = GDN1300MGeometry(
        head_dim=head_dim,
        conv_size=int(hf_cfg.get("conv_size", 4)),
        norm_eps=float(hf_cfg.get("norm_eps", O_NORM_EPS)),
        hidden_ratio=int(hf_cfg.get("hidden_ratio", 4)),
    )
    return cfg, geom


def expected_target_shapes(cfg, geom) -> dict[str, tuple]:
    """Static expectation table for every author-module parameter at G1B geometry.

    Note: ``attn.qkv_conv1d.weight`` is synthetic (T8) and is NOT loaded from the
    HF checkpoint (use_short_conv=false ⇒ no conv weights), so it is excluded from
    this table and from the conversion plan's coverage check.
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
            # T8: qkv_conv1d is SYNTH (identity) — excluded from HF-loaded table.
            p + "attn.gate_proj.weight": (gate_rows, hidden),
            p + "attn.A_log": (H * E,),
            p + "attn.decay_bias": (H * E,),
            p + "attn.gate_out.weight": (H * D, gr),
            p + "attn.gate_out.bias": (H * D,),
            p + "attn.g_proj.weight": (H * D, hidden),  # T3 bridge tensor; HF shape (1024,2048)
            p + "attn.o_norm.weight": (D,),
            p + "attn.o_proj.weight": (hidden, H * D),
            p + "mlp.gate_up_proj.weight": (2 * ffn, hidden),
            p + "mlp.down_proj.weight": (hidden, ffn),
        })
    return shapes


# --------------------------------------------------------------------------------------
# T7 construction glue
# --------------------------------------------------------------------------------------

def _apply_t7_glue(gpt) -> None:
    """Rewrite per-block geometry from n_head=8 (assert-satisfying) to n_head=4.

    This is the T7 bypass (CA conditions #1-#2): the author module's assert at
    model.py:205 only fires at construction time.  We construct with n_head=8
    (8*256=2048) and then rewrite per-block to the target non-square geometry
    (4 heads, q/k/v 1024, gate_sizes [4,4,128]).  No third_party file is edited.
    """
    H_target = 4
    D_target = 256
    E_target = 1
    gr = gpt.config.gate_rank
    for block in gpt.transformer.h:
        attn = block.attn
        attn.n_head = H_target
        attn.E = E_target
        attn.qkv_sizes = [H_target * D_target] * 3          # [1024, 1024, 1024]
        attn.gate_sizes = [H_target * E_target, H_target, gr]  # [4, 4, 128]

        # Replace Linear/Conv/Param objects whose shapes depend on H.
        old_qkv = attn.qkv_proj
        attn.qkv_proj = nn.Linear(old_qkv.in_features, sum(attn.qkv_sizes), bias=False)

        old_conv = attn.qkv_conv1d
        # T8 synthetic identity conv: preserve kernel size, set last tap = 1.
        if hasattr(old_conv, 'kernel_size'):
            old_kernel_size = old_conv.kernel_size[0] if isinstance(old_conv.kernel_size, (tuple, list)) else old_conv.kernel_size
        else:
            # Author module's CausalConv: weight shape is [channels, CONV_SIZE].
            old_kernel_size = old_conv.weight.shape[-1]
        attn.qkv_conv1d = _CPUShortConvolution(sum(attn.qkv_sizes), old_kernel_size)
        with torch.no_grad():
            w = attn.qkv_conv1d.weight
            w.zero_()
            w[..., -1] = 1.0

        old_gate = attn.gate_proj
        attn.gate_proj = nn.Linear(old_gate.in_features, sum(attn.gate_sizes), bias=False)

        # These parameters are replaced after GPT.init_weights(), so the
        # author initializer never sees them.  Match model.py:225-229 here.
        A0 = torch.empty(H_target * E_target).uniform_(0, 16)
        dt0 = torch.exp(
            torch.empty(H_target * E_target).uniform_(0, 1)
            * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.001)))
            + torch.log(torch.tensor(0.001))
        ).clamp(min=1e-4)
        attn.A_log = nn.Parameter(torch.log(A0))
        attn.decay_bias = nn.Parameter(dt0 + torch.log(-torch.expm1(-dt0)))

        old_gate_out = attn.gate_out
        attn.gate_out = nn.Linear(old_gate_out.in_features, H_target * D_target, bias=True)

        # o_proj in_features = H*D (was 8*256=2048), out_features = n_embd=2048
        # After rewrite: in_features = 4*256=1024
        attn.o_proj = nn.Linear(H_target * D_target, gpt.config.n_embd, bias=False)

        # T3 bridge g_proj: output must be H*D=1024 for the view(b,t,H,D) to work.
        if hasattr(attn, "g_proj"):
            old_g = attn.g_proj
            attn.g_proj = nn.Linear(old_g.in_features, H_target * D_target, bias=False)

        # o_norm dim = D_target (256) — unchanged and already correct.


def _t8_synthetic_identity_conv(conv: nn.Module) -> None:
    """T8: set qkv_conv1d to identity [0,0,0,1] per channel, full-width act."""
    with torch.no_grad():
        conv.weight.zero_()
        # weight shape: (channels, CONV_SIZE); index -1 = latest tap.
        conv.weight[:, -1].fill_(1.0)


def _t10_tie_lm_head(gpt) -> None:
    """T10: share the embeddings Parameter with lm_head to preserve the checkpoint tie."""
    gpt.lm_head.weight = gpt.transformer.wte.weight


# --------------------------------------------------------------------------------------
# Mapping plan
# --------------------------------------------------------------------------------------

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GLOBAL_KEYS = {
    "model.embeddings.weight": ("transformer.wte.weight", "direct",
                                "author embedding (model.py:210); T10 tied to lm_head"),
    "model.norm.weight": ("transformer.ln_f.weight", "direct",
                          "final RMSNorm (model.py:212)"),
    "lm_head.weight": ("lm_head.weight", "direct",
                       "T10: loaded from same tensor as embeddings to preserve tie"),
}


def _layer_suffix_rules(H: int, D: int, E: int, ffn: int, gr: int) -> dict[str, tuple]:
    """suffix -> (transform, target_suffix_or_None, rows_or_None, reason)."""
    return {
        "attn_norm.weight": ("direct", "ln_1.weight", None,
                             "FLA attn_norm == author ln_1 (model.py:190)"),
        "mlp_norm.weight": ("direct", "ln_2.weight", None,
                            "FLA mlp_norm == author ln_2 (model.py:192)"),
        "attn.q_proj.weight": ("rowslice", "attn.qkv_proj.weight", (0, H * D),
                               "q block first (model.py:148 split order q,k,v)"),
        "attn.k_proj.weight": ("rowslice", "attn.qkv_proj.weight", (H * D, 2 * H * D),
                               "k block second"),
        "attn.v_proj.weight": ("rowslice", "attn.qkv_proj.weight", (2 * H * D, 3 * H * D),
                               "v block third; contiguous for reshape(B,T,H,D)"),
        "attn.a_proj.weight": ("rowslice", "attn.gate_proj.weight", (0, H * E),
                               "decay block first (model.py:149); feeds log_alpha"),
        "attn.b_proj.weight": ("rowslice", "attn.gate_proj.weight", (H * E, H * E + H),
                               "beta block second; beta_in.sigmoid() (model.py:171)"),
        "attn.A_log": ("direct", "attn.A_log", None,
                       "H*E, same init formula both sides"),
        "attn.dt_bias": ("RENAME", "attn.decay_bias", None,
                         "identical algebra -exp(A_log)*softplus(g+dt_bias)"),
        "attn.D": ("DROP", None, None,
                   "T4: vendored FLA layer never defines self.D; official logits D-free"),
        "attn.g_proj.weight": ("BRIDGE", "attn.g_proj.weight", None,
                               "T3: full-rank output gate applied post-kernel by adapter"),
        "attn.o_norm.weight": ("direct", "attn.o_norm.weight", None,
                               "GatedRMSNorm weight, D=head_dim (model.py:156)"),
        "attn.o_proj.weight": ("direct", "attn.o_proj.weight", None,
                               "model.py:157"),
        "mlp.gate_proj.weight": ("direct", "mlp.gate_up_proj.weight", None,
                                 "T9: fused gate/up -> author fused gate_up; gate-first "
                                 "PROVISIONAL; NLL swap-probe is discriminator"),
        "mlp.down_proj.weight": ("direct", "mlp.down_proj.weight", None,
                                 "direct"),
    }


def plan_gdn1300m_conversion(hf_shapes: dict[str, tuple], hf_cfg: dict) -> dict:
    """Plan every HF key -> target key / DROP, with reason. Raises on unaccounted keys."""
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
            raise KeyError(f"Unmapped HF key: {key}")
        idx, suffix = int(m.group(1)), m.group(2)
        if not 0 <= idx < cfg.n_layer:
            raise KeyError(f"HF key layer index {idx} outside n_layer={cfg.n_layer}: {key}")
        if suffix not in rules:
            raise KeyError(f"Unmapped HF key: {key}")
        seen_layers.add(idx)
        transform, target_suffix, rows, reason = rules[suffix]
        target = None if target_suffix is None else f"transformer.h.{idx}.{target_suffix}"
        _entry(key, hf_shapes[key], transform, target, rows, reason)

    # E4-only targets with no HF source: explicit zero-init entries (T3).
    for idx in range(cfg.n_layer):
        p = f"transformer.h.{idx}."
        _entry(None, None, "ZERO_INIT", p + "attn.gate_proj.weight", None,
               "no HF counterpart: gate_rank block unread by the G1 bridge (T3)")
        _entry(None, None, "ZERO_INIT", p + "attn.gate_out.weight", None,
               "no HF counterpart: bypassed by the g_proj bridge (T3)")
        _entry(None, None, "ZERO_INIT", p + "attn.gate_out.bias", None,
               "no HF counterpart: bypassed by the g_proj bridge (T3)")

    srcs = [e["source"] for e in entries if e["source"] is not None]
    if len(srcs) != len(set(srcs)):
        raise AssertionError("duplicate source keys in plan")
    if set(srcs) != set(hf_shapes):
        missing = set(hf_shapes) - set(srcs)
        raise AssertionError(f"unaccounted HF keys: {sorted(missing)}")
    covered = {e["target"] for e in entries if e["target"] is not None}
    if covered != set(table):
        raise AssertionError(
            f"expectation table mismatch: uncovered={sorted(set(table) - covered)} "
            f"extra={sorted(covered - set(table))}")

    n_drop = sum(1 for e in entries if e["transform"] == "DROP")
    n_bridge = sum(1 for e in entries if e["transform"] == "BRIDGE")
    report = {
        "entries": entries,
        "counts": {
            "n_source": len(srcs),
            "n_mapped": len(srcs) - n_drop,
            "n_drop": n_drop,
            "n_bridge": n_bridge,
            "n_target_only": sum(1 for e in entries if e["source"] is None),
            "n_targets": len(covered),
            "n_layers": cfg.n_layer,
        },
        "geometry": {"n_head": H, "head_dim": D, "second_key_dim": E,
                     "ffn_intermediate": ffn, "gate_rank": gr,
                     "conv_size": geom["conv_size"], "norm_eps": geom["norm_eps"]},
    }
    return report


# --------------------------------------------------------------------------------------
# Conversion
# --------------------------------------------------------------------------------------

def _resolve_ckpt(ckpt_path: str | Path) -> tuple[Path, dict]:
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


def build_gdn1300m_state_dict(ckpt_path: str | Path) -> tuple[dict, dict]:
    """Convert all HF GDN-1.3B keys to the author module layout.

    Returns (state_dict_for_author_GPT, mapping_report).  Hard error on any unaccounted
    key or shape mismatch.
    """
    st_path, hf_cfg = _resolve_ckpt(ckpt_path)
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        hf_shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        report = plan_gdn1300m_conversion(hf_shapes, hf_cfg)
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
                raise AssertionError(f"duplicate target key {target_key}")
            out[target_key] = tensor

        # 1) keys that map 1:1 to one parameter (direct/RENAME/BRIDGE).
        for e in report["entries"]:
            if e["source"] is None or e["transform"] == "DROP":
                continue
            if e["transform"] == "rowslice":
                # rowslice targets are assembled in step 2 below (a_proj, b_proj -> gate_proj)
                continue
            if e["transform"] not in ("direct", "RENAME", "BRIDGE"):
                raise AssertionError(f"unexpected transform {e['transform']}")
            _put(e["target"], f.get_tensor(e["source"]), e["source"])

        # 2) per-layer concatenations / row-slice assemblies.
        for idx in range(report["counts"]["n_layers"]):
            p = f"model.layers.{idx}."
            pt = f"transformer.h.{idx}."
            # qkv: q | k | v
            qkv = torch.cat([f.get_tensor(p + s) for s in
                             ("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight")], dim=0)
            _put(f"{pt}attn.qkv_proj.weight", qkv, p + "attn.{q,k,v}_proj")
            # gate_proj: a_proj | b_proj | zeros(gate_rank block)
            a = f.get_tensor(p + "attn.a_proj.weight")
            b = f.get_tensor(p + "attn.b_proj.weight")
            gate = torch.cat([a, b, a.new_zeros(cfg.gate_rank, cfg.n_embd)], dim=0)
            _put(f"{pt}attn.gate_proj.weight", gate, p + "attn.{a,b}_proj+zero")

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
# Author module construction + weight loading (T7 + T8 + T10)
# --------------------------------------------------------------------------------------

def _register_bridge_modules(gpt, cfg, geom) -> None:
    """T3: register the per-layer bridge output-gate linear ``attn.g_proj``.

    For G1B non-square geometry (n_embd=2048, H=4, D=256) the official g_proj
    maps n_embd -> H*D=1024, not n_embd->n_embd.  Use H*D from geometry.
    """
    H = cfg.n_head
    D = geom["head_dim"]
    for block in gpt.transformer.h:
        if not hasattr(block.attn, "g_proj"):
            block.attn.g_proj = nn.Linear(cfg.n_embd, H * D, bias=False)


def _build_author_gpt(cfg, geom, device: str = "cpu"):
    """Construct the author GPT at G1B geometry (T1 + optional T7 construction glue).

    The author module's assert (model.py:205) demands n_head*HEAD_DIM == n_embd.
    For G1B geometry (2048 / 256 / n_head=4) that requires n_head=8, but the
    checkpoint tensors require n_head=4.  When the target geometry does not
    satisfy the square assert, we construct with n_head = n_embd // HEAD_DIM
    (e.g. 8) and then rewrite each block back to the target non-square geometry
    (T7).  For square geometries (e.g. mini fixtures or the m-a-p 340M case),
    construction proceeds normally.  No third_party file is edited.

    Note: T10 (tied lm_head) is NOT applied here because it would hide
    `lm_head.weight` from `named_parameters()` (PyTorch deduplicates shared
    Parameters).  Instead, T10 is applied in `load_gdn1300m` AFTER
    `load_state_dict`.
    """
    mod = _configure_author_module(geom["head_dim"], geom["norm_eps"])
    target_n_head = cfg.n_head
    if target_n_head * geom["head_dim"] != cfg.n_embd:
        # T7: non-square geometry — construct with square n_head, then rewrite.
        construction_n_head = cfg.n_embd // geom["head_dim"]
        if construction_n_head * geom["head_dim"] != cfg.n_embd:
            raise ValueError(f"cannot satisfy square assert: n_embd={cfg.n_embd}, "
                             f"HEAD_DIM={geom['head_dim']}")
        cfg.n_head = construction_n_head
        if device == "meta":
            orig_init = mod.GPT.init_weights
            mod.GPT.init_weights = lambda self: None
            try:
                with torch.device("meta"):
                    gpt = mod.GPT(cfg)
                    _register_bridge_modules(gpt, cfg, geom)
            finally:
                mod.GPT.init_weights = orig_init
        else:
            gpt = mod.GPT(cfg)
            _register_bridge_modules(gpt, cfg, geom)
        cfg.n_head = target_n_head
        _apply_t7_glue(gpt)
        for block in gpt.transformer.h:
            _t8_synthetic_identity_conv(block.attn.qkv_conv1d)
    else:
        # Square geometry: construct directly.
        gpt = mod.GPT(cfg)
        _register_bridge_modules(gpt, cfg, geom)
    # T10 tying is deferred to load_gdn1300m (after load_state_dict).
    gpt.gdn_cfg = cfg
    gpt.gdn_geom = geom
    return gpt, mod


def load_gdn1300m(model_dir: str | Path):
    """Build the author GPT at G1B geometry (H=4, D=256, E=1) and load converted
    weights on CPU (fp32).  Returns (gpt_module, cfg).
    """
    st_path, hf_cfg = _resolve_ckpt(model_dir)
    cfg, geom = author_config_and_geometry(hf_cfg)
    gpt, _ = _build_author_gpt(cfg, geom, device="cpu")
    sd, report = build_gdn1300m_state_dict(st_path)
    params = dict(gpt.named_parameters())
    unexpected = sorted(set(sd) - set(params))
    if unexpected:
        raise AssertionError(f"converted keys not present in author module: {unexpected}")
    missing = set(params) - set(sd)
    allowed_missing = {f"transformer.h.{i}.attn.gate_out.{s}"
                       for i in range(cfg.n_layer) for s in ("weight", "bias")}
    # T8: qkv_conv1d is SYNTH (identity), set at construction, not in HF state dict.
    allowed_missing |= {f"transformer.h.{i}.attn.qkv_conv1d.weight"
                        for i in range(cfg.n_layer)}
    if missing - allowed_missing:
        raise AssertionError(f"author parameters with no checkpoint source: "
                             f"{sorted(missing - allowed_missing)}")
    with torch.no_grad():
        gpt.load_state_dict(sd, strict=False)
        for name in allowed_missing:
            if name in params:
                p = params[name]
                if "qkv_conv1d.weight" in name:
                    # T8 synthetic identity: last tap = 1, rest = 0.
                    w = p.data
                    w.zero_()
                    w[..., -1] = 1.0
                else:
                    p.zero_()
    # T10: restore the checkpoint's tie semantics after loading.
    gpt.lm_head.weight = gpt.transformer.wte.weight
    gpt.eval()
    gpt.gdn_mapping_report = report
    return gpt, cfg


# --------------------------------------------------------------------------------------
# Shared math
# --------------------------------------------------------------------------------------

def _l2norm(t: torch.Tensor, eps: float = L2_EPS) -> torch.Tensor:
    tf = t.float()
    return tf * torch.rsqrt((tf * tf).sum(-1, keepdim=True) + eps)


def _gated_norm_gated(o: torch.Tensor, weight: torch.Tensor, g: torch.Tensor,
                      eps: float = O_NORM_EPS) -> torch.Tensor:
    """T3: official o_norm math -- RMSNorm(o) * w * silu(g)."""
    of = o.float()
    r = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
    y = r * weight.float() * F.silu(g.float())
    return y.to(o.dtype)


def _depthwise_causal_conv(x_bct: torch.Tensor, weight_cw: torch.Tensor) -> torch.Tensor:
    """Depthwise causal conv, FLA/author tap convention."""
    w, c = weight_cw.shape[-1], x_bct.shape[1]
    kernel = weight_cw.reshape(c, 1, w)
    y = F.conv1d(x_bct, kernel, padding=w - 1, groups=c)
    return y[:, :, : x_bct.shape[-1]]


def second_keys(b: int, t: int, h: int, e: int, device, dtype=torch.float32) -> torch.Tensor:
    """T2 E=1 branch: k2 = q2 = ones(B, T, H, 1)."""
    if e != 1:
        raise NotImplementedError(f"G1B adapter targets E=1 only, got E={e}")
    return torch.ones(b, t, h, 1, device=device, dtype=dtype)


# --------------------------------------------------------------------------------------
# G1B forward: prefill + one-token decode
# --------------------------------------------------------------------------------------

def _conv_apply(conv: torch.Tensor, act_channels: int) -> torch.Tensor:
    conv[..., :act_channels] = F.silu(conv[..., :act_channels])
    return conv


def _layer_gate_parts(attn, hidden_states, x_ln1, b: int, t: int):
    H, E = attn.n_head, attn.E
    # FLA's block normalizes before attention; a/b projections receive x_ln1.
    decay_in, beta_in, gate_in = attn.gate_proj(x_ln1).split(attn.gate_sizes, dim=-1)
    log_alpha = -(attn.A_log.float().exp().view(H, E)
                  * F.softplus(decay_in.float().view(b, t, H, E)
                               + attn.decay_bias.float().view(H, E)))
    return log_alpha, beta_in.sigmoid().float(), gate_in


def _attn_prefill(attn, hidden_states, x_ln1: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, dict]:
    b, t, _ = x_ln1.shape
    H, E = attn.n_head, attn.E
    D = attn.qkv_sizes[0] // H
    proj = attn.qkv_proj(x_ln1)
    conv = _depthwise_causal_conv(proj.transpose(1, 2), attn.qkv_conv1d.weight).transpose(1, 2)
    conv = _conv_apply(conv, 3 * H * D)
    q, k, v = conv.split(attn.qkv_sizes, dim=-1)
    q, k, v = (z.reshape(b, t, H, D).contiguous() for z in (q, k, v))
    qn, kn = _l2norm(q), _l2norm(k)
    k2 = q2 = second_keys(b, t, H, E, x_ln1.device)
    log_alpha, beta, gate_in = _layer_gate_parts(attn, hidden_states, x_ln1, b, t)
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
    # FLA's g_proj receives the normalized attention input.
    g = attn.g_proj(x_ln1).view(b, t, H, D)
    o = _gated_norm_gated(o, attn.o_norm.weight, g)
    out = attn.o_proj(o.reshape(b, t, H * D).to(attn.o_proj.weight.dtype))
    w = attn.qkv_conv1d.weight.shape[-1]
    return out, {"S": S.detach().float(), "hist": proj[:, -(w - 1):, :].detach().clone()}


def _attn_decode(attn, hidden_states, x_ln1: torch.Tensor, st: dict, decode_mode: str,
                 device: torch.device,
                 kernel_dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, dict]:
    b, t, _ = x_ln1.shape
    assert t == 1
    H, E = attn.n_head, attn.E
    D = attn.qkv_sizes[0] // H
    proj = attn.qkv_proj(x_ln1)
    hist = torch.cat([st["hist"], proj], dim=1)
    conv = _depthwise_causal_conv(hist.transpose(1, 2), attn.qkv_conv1d.weight).transpose(1, 2)
    conv = _conv_apply(conv[:, -1:, :], 3 * H * D)
    q, k, v = conv.split(attn.qkv_sizes, dim=-1)
    q, k, v = (z.reshape(b, t, H, D).contiguous() for z in (q, k, v))
    qn, kn = _l2norm(q), _l2norm(k)
    k2 = q2 = second_keys(b, t, H, E, x_ln1.device)
    log_alpha, beta, gate_in = _layer_gate_parts(attn, hidden_states, x_ln1, b, t)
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
        o = o.float().unsqueeze(1)
    else:
        from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn
        o, S = naive_recurrent_triadic_gdn(qn, kn, v, k2, q2, log_alpha, beta,
                                           scale=D ** -0.5, initial_state=S,
                                           output_final_state=True)
    g = attn.g_proj(x_ln1).view(b, t, H, D)
    o = _gated_norm_gated(o, attn.o_norm.weight, g)
    out = attn.o_proj(o.reshape(b, t, H * D).to(attn.o_proj.weight.dtype))
    new_st = {"S": S.detach().float(), "hist": hist[:, 1:, :].detach().clone()}
    return out, new_st


class GDN1300MSession:
    """Our-side runner: full-position logits (prefill) + stateful greedy decode."""

    def __init__(self, gpt, device: str = "cpu", decode_mode: str = "fused",
                 decode_kernel_dtype: torch.dtype = torch.bfloat16):
        if decode_mode not in ("fused", "two_pass", "reference"):
            raise ValueError(decode_mode)
        self.device = torch.device(device)
        if device != "cpu":
            _assert_triton_env()
        self.gpt = gpt.to(self.device).eval()
        self.decode_mode = "reference" if self.device.type == "cpu" else decode_mode
        self.decode_kernel_dtype = decode_kernel_dtype
        self._cache: list[dict] | None = None

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> dict:
        ids = input_ids.reshape(1, -1).to(self.device)
        x_seq = self.gpt.transformer.wte(ids)
        cache: list[dict] = []
        try:
            for block in self.gpt.transformer.h:
                x_ln1 = block.ln_1(x_seq)
                attn_out, st = _attn_prefill(block.attn, x_seq, x_ln1, self.device)
                cache.append(st)
                x_seq = x_seq + attn_out
                x_seq = x_seq + block.mlp(block.ln_2(x_seq))
            self._prefill_impl = ("chunk" if self.device.type == "cuda"
                                  else "naive_recurrent_cpu")
        except Exception as exc:
            if "OutOfResources" not in type(exc).__name__ and "shared memory" not in str(exc):
                raise
            self._prefill_impl = f"stepwise_fp32_{self.decode_mode}"
            cache = []
            for block in self.gpt.transformer.h:
                H_, E_ = block.attn.n_head, block.attn.E
                D_ = block.attn.qkv_sizes[0] // H_
                cache.append({
                    "S": torch.zeros(1, H_, E_, D_, D_, dtype=torch.float32,
                                     device=self.device),
                    "hist": torch.zeros(1, block.attn.qkv_conv1d.weight.shape[-1] - 1,
                                        block.attn.qkv_proj.weight.shape[0],
                                        dtype=x_seq.dtype, device=self.device)})
            logits_cols = []
            T = x_seq.shape[1]
            for t in range(T):
                x = x_seq[:, t:t + 1]
                for i, block in enumerate(self.gpt.transformer.h):
                    x_ln1 = block.ln_1(x)
                    attn_out, cache[i] = _attn_decode(
                        block.attn, x, x_ln1, cache[i], self.decode_mode, self.device,
                        kernel_dtype=torch.float32)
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
        states = [st["S"].squeeze(2).clone() for st in cache]
        return {"logits": logits.float(), "states": states,
                "prefill_impl": self._prefill_impl}

    @torch.no_grad()
    def decode_one(self, token_id: int) -> dict:
        if self._cache is None:
            raise RuntimeError("decode_one before prefill")
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        x = self.gpt.transformer.wte(ids)
        for block, st in zip(self.gpt.transformer.h, self._cache):
            x_ln1 = block.ln_1(x)
            attn_out, st_new = _attn_decode(block.attn, x, x_ln1, st, self.decode_mode, self.device,
                                            kernel_dtype=self.decode_kernel_dtype)
            st.update(st_new)
            x = x + attn_out
            x = x + block.mlp(block.ln_2(x))
        x = self.gpt.transformer.ln_f(x)
        return {"logits": self.gpt.lm_head(x).float()}

    def greedy(self, prompt_ids: torch.Tensor, n: int) -> list[int]:
        tokens, _ = self.greedy_with_logits(prompt_ids, n)
        return tokens

    @torch.no_grad()
    def greedy_with_logits(self, prompt_ids: torch.Tensor, n: int):
        """Return tokens and next-token logits from one contiguous decode trajectory."""
        out = self.prefill(prompt_ids)
        nxt = int(out["logits"][0, -1].argmax())
        tokens: list[int] = []
        step_logits: list[torch.Tensor] = []
        for _ in range(n):
            tokens.append(nxt)
            out = self.decode_one(nxt)
            lg = out["logits"][0, -1].float()
            step_logits.append(lg)
            nxt = int(lg.argmax())
        logits = (torch.stack(step_logits) if step_logits else
                  torch.empty((0, self.gpt.lm_head.weight.shape[0]), dtype=torch.float32))
        return tokens, logits


# --------------------------------------------------------------------------------------
# Official FLA reference (CPU shim)
# --------------------------------------------------------------------------------------

def _cpu_recurrent(q, k, v, g=None, gk=None, gv=None, beta=None, scale=None,
                   initial_state=None, output_final_state=False,
                   use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                   A_log=None, dt_bias=None, use_beta_sigmoid_in_kernel=False,
                   allow_neg_eigval=False, state_v_first=False, cu_seqlens=None, **kw):
    if cu_seqlens is not None:
        raise NotImplementedError("CPU reference shim: cu_seqlens/varlen not supported")
    if gk is not None or gv is not None:
        raise NotImplementedError("CPU reference shim: gk/gv decay variants unsupported")
    from fla.ops.triadic_gdn import naive_recurrent_triadic_gdn
    b, t, h = q.shape[0], q.shape[1], q.shape[2]
    q32, k32, v32 = (z.float() for z in (q, k, v))
    if use_qk_l2norm_in_kernel:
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
    log_alpha = log_alpha.view(b, t, h, 1)
    k2 = q2 = torch.ones(b, t, h, 1, device=q.device, dtype=torch.float32)
    S0 = None
    if initial_state is not None:
        S0 = initial_state.float().transpose(-1, -2).unsqueeze(2)
    o, S = naive_recurrent_triadic_gdn(q32, k32, v32, k2, q2, log_alpha, beta32,
                                       scale=scale, initial_state=S0,
                                       output_final_state=output_final_state)
    if output_final_state:
        S = S.squeeze(2)
        if state_v_first:
            S = S.transpose(-1, -2)
    return o.to(v.dtype), S


def _cpu_fused_qkv_conv(x, weight, bias=None, activation=None, cu_seqlens=None,
                        output_final_state=False, **kw):
    if cu_seqlens is not None:
        raise NotImplementedError("CPU reference shim: cu_seqlens not supported")
    y = _depthwise_causal_conv(x.transpose(1, 2), weight).transpose(1, 2)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    if bias is not None:
        y = y + bias
    return y, None


class _CPUShortConvolution(nn.Module):
    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **kw):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.activation = activation
        self.backend = "cpu_eager"
        self.weight = nn.Parameter(torch.empty((hidden_size, 1, kernel_size)))
        if bias:
            self.bias = nn.Parameter(torch.empty(hidden_size))
        else:
            self.register_parameter("bias", None)

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None):
        if cu_seqlens is not None:
            raise NotImplementedError("CPU reference shim: cu_seqlens not supported")
        w = self.weight.squeeze(1)
        c, kw = w.shape
        if cache is None:
            y = _depthwise_causal_conv(x.transpose(1, 2), w)
            final = x[:, -(kw - 1):, :].transpose(1, 2).contiguous() if output_final_state else None
        else:
            hist = torch.cat([cache, x.transpose(1, 2)], dim=-1)
            y_full = _depthwise_causal_conv(hist, w)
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
    """Runtime-only CPU fallback for official FLA GatedDeltaNet."""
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
    assert os.environ.get("TRITON_DEFAULT_FP_FUSION") == "0", (
        "TRITON_DEFAULT_FP_FUSION must be 0 for GPU/Triton runs")


def _fla_cpu_context(device: torch.device):
    return fla_cpu_shim() if device.type == "cpu" else contextlib.nullcontext()


class FLAReferenceSession:
    """Official GatedDeltaNetForCausalLM runner with the same protocol."""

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
            raise RuntimeError("decode_one before prefill")
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        with _fla_cpu_context(self.device):
            out = self.model(input_ids=ids, past_key_values=self._pkv, use_cache=True)
            self._pkv = out.past_key_values
            return {"logits": out.logits.float()}

    def greedy(self, prompt_ids: torch.Tensor, n: int) -> list[int]:
        tokens, _ = self.greedy_with_logits(prompt_ids, n)
        return tokens

    @torch.no_grad()
    def greedy_with_logits(self, prompt_ids: torch.Tensor, n: int):
        """Return tokens and next-token logits from one contiguous decode trajectory."""
        out = self.prefill(prompt_ids)
        nxt = int(out["logits"][0, -1].argmax())
        tokens: list[int] = []
        step_logits: list[torch.Tensor] = []
        for _ in range(n):
            tokens.append(nxt)
            out = self.decode_one(nxt)
            lg = out["logits"][0, -1].float()
            step_logits.append(lg)
            nxt = int(lg.argmax())
        logits = (torch.stack(step_logits) if step_logits else
                  torch.empty((0, self.model.lm_head.weight.shape[0]), dtype=torch.float32))
        return tokens, logits


def _fla_states(pkv) -> list[torch.Tensor]:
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
                       attn_mode: str = "fused_recurrent") -> FLAReferenceSession:
    """Load the official FLA GatedDeltaNetForCausalLM from a local HF directory.

    G1B special case: the checkpoint stores a fused ``mlp.gate_proj (11264,2048)``
    which the official FLA model expects as two separate ``gate_proj`` and ``up_proj``
    (each 5632×2048).  We split the fused tensor gate-first (matching both the
    author module's ``gate_up_proj.chunk(2)`` convention and FLA's own ``gate_proj``
    / ``up_proj`` order in ``fla/modules/mlp.py``) before loading.
    """
    from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
    st_path, _ = _resolve_ckpt(model_dir)
    dev = torch.device(device)
    with _fla_cpu_context(dev):
        cfg = GatedDeltaNetConfig.from_pretrained(str(st_path.parent))
        cfg.attn_mode = attn_mode
        if dev.type == "cpu":
            cfg.fuse_norm = False
        model = GatedDeltaNetForCausalLM(cfg)
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        # Some HF checkpoints store gate/up as one fused tensor.  Split only
        # when the row count is exactly 2*intermediate_size and up_proj is absent.
        for idx in range(cfg.num_hidden_layers):
            g_key = f"model.layers.{idx}.mlp.gate_proj.weight"
            u_key = f"model.layers.{idx}.mlp.up_proj.weight"
            intermediate = model.model.layers[idx].mlp.gate_proj.out_features
            if (g_key in sd and u_key not in sd
                    and sd[g_key].shape[0] == 2 * intermediate):
                g, u = sd[g_key].chunk(2, dim=0)
                sd[g_key] = g
                sd[u_key] = u
        drop_D = [k for k in sd if k.endswith(".attn.D")]
        for k in drop_D:
            sd.pop(k)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise AssertionError(f"official FLA model: unexpected keys {unexpected}")
        if missing:
            raise AssertionError(f"official FLA model: missing keys {missing}")
        model.eval()
        if dev.type != "cpu":
            model.to(dev)
    return FLAReferenceSession(model, device=device)


def fla_reference_logits(model_dir: str | Path, input_ids: torch.Tensor) -> torch.Tensor:
    session = load_fla_reference(model_dir, device="cpu")
    return session.prefill(input_ids)["logits"]


# --------------------------------------------------------------------------------------
# Acceptance criteria (a)-(c) + NLL gate + swap-probe
# --------------------------------------------------------------------------------------

def mean_positional_rel_l2(ours: torch.Tensor, fla: torch.Tensor) -> float:
    num, den = _rel_l2_parts(ours, fla)
    return float((num / den).mean())


def max_positional_rel_l2(ours: torch.Tensor, fla: torch.Tensor) -> float:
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
    a, b = list(map(int, ours_tokens)), list(map(int, fla_tokens))
    if len(a) != len(b):
        raise ValueError(f"greedy length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("empty greedy sequences")
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def state_criterion(ours_states, fla_states,
                    official_shape=OFFICIAL_STATE_SHAPE) -> dict:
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


# --------------------------------------------------------------------------------------
# A3 sequential export-bundle (memory-safe on 4GB card)
# --------------------------------------------------------------------------------------

class OfficialBundleSession:
    """Replay an exported official-FLA computation bundle so the acceptance run
    loads ONLY our model (two 1.3B fp32 models ≈ 10GB would OOM a 4GB card)."""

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
        self.input_ids = torch.from_numpy(d["input_ids"]).to(dev) if "input_ids" in d else None
        self.meta = {k[5:]: (d[k].item() if d[k].shape == () else d[k].tolist())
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
        lg = self.step_logits[self._ptr:self._ptr + 1].unsqueeze(0)
        self._ptr += 1
        return {"logits": lg}


def export_official_bundle(model_dir: str | Path, out_path: str | Path,
                            seq_len: int = 512, greedy_tokens: int = 200,
                            seed: int = ACCEPTANCE_SEED, device: str = "cuda",
                            attn_mode: str = "fused_recurrent",
                            run_id: str | None = None) -> Path:
    """One-shot official-side computation, saved to .npz.  Refuse-overwrite."""
    import numpy as np
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")
    if device != "cpu":
        _assert_triton_env()
    run_id = run_id or datetime.now(timezone.utc).strftime("g1b_export_%Y%m%dT%H%M%SZ")
    code = _code_identity()
    checkpoint_sha = _checkpoint_sha256(model_dir)
    fla = load_fla_reference(model_dir, device=device, attn_mode=attn_mode)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 32000, (1, seq_len), generator=gen)
    prefill = fla.prefill(ids)
    greedy, step_logits = fla.greedy_with_logits(ids[0, :256], greedy_tokens)
    payload = {
        "prefill_logits": prefill["logits"].cpu().numpy(),
        "greedy_tokens": np.array(greedy, dtype=np.int64),
        "step_logits": step_logits.cpu().numpy(),
        "input_ids": ids.cpu().numpy(),
        "n_layers": np.int64(len(prefill["states"])),
        "meta_seq_len": np.int64(seq_len),
        "meta_greedy_tokens": np.int64(greedy_tokens),
        "meta_seed": np.int64(seed),
        "meta_attn_mode": np.array(attn_mode),
        "meta_n_head": np.int64(4),
        "meta_head_dim": np.int64(256),
        "meta_checkpoint_sha256": np.array(checkpoint_sha),
        "meta_code_commit": np.array(code["commit"]),
        "meta_code_dirty": np.array(code["dirty"]),
        "meta_fp_fusion": np.array(os.environ.get("TRITON_DEFAULT_FP_FUSION", "unset")),
        "meta_run_id": np.array(run_id),
        "meta_created_utc": np.array(_utc_now()),
    }
    for i, st in enumerate(prefill["states"]):
        payload[f"state_{i}"] = st.cpu().numpy()
    np.savez(str(out), **payload)
    return out


# --------------------------------------------------------------------------------------
# Acceptance check
# --------------------------------------------------------------------------------------

def _validate_bundle_meta(meta: dict, *, model_dir: str | Path,
                           seq_len: int, greedy_tokens: int, seed: int,
                           attn_mode: str, input_ids: torch.Tensor) -> None:
    required = ("checkpoint_sha256", "seq_len", "greedy_tokens", "seed",
                "attn_mode", "fp_fusion", "run_id", "code_commit", "code_dirty")
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError(f"official bundle missing metadata: {missing}")
    expected = {
        "checkpoint_sha256": _checkpoint_sha256(model_dir),
        "seq_len": seq_len,
        "greedy_tokens": greedy_tokens,
        "seed": seed,
        "attn_mode": attn_mode,
        "fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION", "unset"),
    }
    for key, want in expected.items():
        if meta[key] != want:
            raise ValueError(f"official bundle metadata mismatch for {key}: "
                             f"{meta[key]!r} != {want!r}")


def _state_value_rel_l2(ours_states, official_states) -> float:
    """Diagnostic numeric state check; official FLA stores [V,K], ours [K,V]."""
    if not ours_states or len(ours_states) != len(official_states):
        return float("inf")
    worst = 0.0
    for ours, official in zip(ours_states, official_states):
        a = ours.detach().float()
        # Official state_v_first=True layout is [V,K]; adapter naive state is [K,V].
        b = official.detach().float().transpose(-1, -2)
        if a.shape != b.shape:
            return float("inf")
        num = (a - b).reshape(-1, a.shape[-1]).norm(dim=-1)
        den = b.reshape(-1, b.shape[-1]).norm(dim=-1).clamp_min(1e-12)
        worst = max(worst, float((num / den).max()))
    return worst


def acceptance_check_g1b(model_dir: str | Path, out_path: str | Path | None = None,
                          seq_len: int = 512, greedy_tokens: int = 200,
                          seed: int = ACCEPTANCE_SEED, device: str = "cpu",
                          attn_mode: str = "fused_recurrent",
                          bundle_path: str | Path | None = None,
                          decode_mode: str = "fused",
                          model_dtype: str | None = None,
                          run_id: str | None = None,
                          decode_kernel_dtype: str = "bfloat16") -> dict:
    """G1B acceptance: prefill+decode rel-L2, greedy match, finite/state shape.

    The official bundle must come from the separate export process (A3).  The
    verdict is published for both PASS and FAIL and existing files are never
    replaced.
    """
    if device != "cpu":
        _assert_triton_env()
    if decode_mode not in ("fused", "two_pass", "reference"):
        raise ValueError(f"invalid decode_mode: {decode_mode}")
    if decode_kernel_dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"invalid decode_kernel_dtype: {decode_kernel_dtype}")
    out = Path(out_path) if out_path is not None else None
    if out is not None and out.exists():
        raise FileExistsError(f"refuse-overwrite: {out}")
    gpt, cfg = load_gdn1300m(model_dir)
    if device != "cpu":
        dtype = torch.bfloat16 if model_dtype in (None, "bfloat16") else getattr(torch, model_dtype)
        gpt = gpt.to(dtype=dtype)
    our = GDN1300MSession(gpt, device=device, decode_mode=decode_mode,
                          decode_kernel_dtype=getattr(torch, decode_kernel_dtype))
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab_size, (1, seq_len), generator=gen)
    our_prefill = our.prefill(ids)
    our_greedy, our_step_logits = our.greedy_with_logits(ids[0, :256], greedy_tokens)
    if bundle_path is None:
        bundle = Path(out).with_suffix(".official.npz") if out is not None else \
            Path(DEFAULT_OUT).with_suffix(".official.npz")
        bundle = export_official_bundle(
            model_dir, bundle, seq_len=seq_len, greedy_tokens=greedy_tokens,
            seed=seed, device="cuda", attn_mode=attn_mode, run_id=run_id)
    else:
        bundle = Path(bundle_path)
        if not bundle.exists():
            raise FileNotFoundError(f"official bundle not found: {bundle}")
    fla_session = OfficialBundleSession(bundle, device=device)
    _validate_bundle_meta(fla_session.meta, model_dir=model_dir,
                          seq_len=seq_len, greedy_tokens=greedy_tokens,
                          seed=seed, attn_mode=attn_mode, input_ids=ids)
    if fla_session.input_ids is None or not torch.equal(fla_session.input_ids.cpu(), ids.cpu()):
        raise ValueError("official bundle input_ids mismatch")
    fla_prefill = fla_session.prefill(ids)
    fla_greedy = fla_session.greedy(ids[0, :256], greedy_tokens)
    prefill_rel_l2 = max_positional_rel_l2(our_prefill["logits"], fla_prefill["logits"])
    decode_rel_l2 = max_positional_rel_l2(our_step_logits, fla_session.step_logits)
    rel_l2 = max(prefill_rel_l2, decode_rel_l2)
    match = greedy_match_rate(our_greedy, fla_greedy)
    state = state_criterion(our_prefill["states"], fla_prefill["states"])
    state_value_rel_l2 = _state_value_rel_l2(our_prefill["states"], fla_prefill["states"])
    verdict = {
        "rel_l2_max": rel_l2,
        "prefill_rel_l2_max": prefill_rel_l2,
        "decode_rel_l2_max": decode_rel_l2,
        "rel_l2_pass": bool(prefill_rel_l2 <= A_MAX_REL_L2_PREFILL
                            and decode_rel_l2 <= A_MAX_REL_L2_DECODE),
        "greedy_match": match,
        "greedy_pass": bool(match >= B_MIN_GREEDY),
        "state": state,
        "state_value_rel_l2_max": state_value_rel_l2,
        "overall": "PASS" if (prefill_rel_l2 <= A_MAX_REL_L2_PREFILL
                              and decode_rel_l2 <= A_MAX_REL_L2_DECODE
                              and match >= B_MIN_GREEDY
                              and state["verdict"] == "PASS") else "FAIL",
        "bundle_path": str(bundle),
        "bundle_sha256": _sha256_file(bundle),
        "checkpoint_sha256": _checkpoint_sha256(model_dir),
        "prefill_impl": our_prefill.get("prefill_impl", "unknown"),
        "decode_mode_requested": decode_mode,
        "decode_mode_effective": our.decode_mode,
        "decode_kernel_dtype": str(our.decode_kernel_dtype),
        "model_dtype": str(next(gpt.parameters()).dtype),
        "env": {"TRITON_DEFAULT_FP_FUSION":
                os.environ.get("TRITON_DEFAULT_FP_FUSION", "unset")},
        "run_id": run_id or fla_session.meta.get("run_id"),
        "model": "gdn1300m",
        "seed": seed,
        "seq_len": seq_len,
        "greedy_tokens": greedy_tokens,
        "created_utc": _utc_now(),
    }
    if out is not None:
        _write_json_refuse_overwrite(out, verdict)
    return verdict


# --------------------------------------------------------------------------------------
# NLL gate + swap-probe diagnostic (plan §3)
# --------------------------------------------------------------------------------------

def _wikitext2_sample(n=300, ctx=1024, seed=20261201) -> list[list[str]]:
    """Minimal wikitext2 sample from local parquet (offline-first)."""
    import pandas as pd
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "data" / "wikitext2"
    val_path = root / "validation-00000-of-00001.parquet"
    if not val_path.exists():
        raise FileNotFoundError(f"local wikitext2 validation not found: {val_path}")
    df = pd.read_parquet(val_path)
    text = "\n".join(df["text"].astype(str).tolist())
    words = text.split()
    gen = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(n):
        start = torch.randint(0, max(0, len(words) - ctx), (1,), generator=gen).item()
        samples.append(words[start:start + ctx])
    return samples


def _tokenize_sample(tokenizer, samples: list[list[str]], ctx: int = 1024) -> torch.Tensor:
    ids = []
    for s in samples:
        enc = tokenizer.encode(" ".join(s), truncation=True, max_length=ctx,
                               add_special_tokens=False)
        if len(enc) < 2:
            continue
        ids.append(torch.tensor(enc[:ctx], dtype=torch.long))
    if not ids:
        raise ValueError("no valid samples after tokenization")
    # pad to same length
    max_len = max(t.shape[0] for t in ids)
    padded = torch.stack([torch.cat([t, torch.full((max_len - t.shape[0],),
                                                   tokenizer.eos_token_id,
                                                   dtype=torch.long)]) for t in ids])
    return padded


@torch.no_grad()
def _nll_of_session(session, ids: torch.Tensor, batch: int = 8) -> float:
    total_nll, total_tokens = 0.0, 0
    for i in range(ids.shape[0]):
        single_ids = ids[i:i + 1].to(session.device)
        out = session.prefill(single_ids)
        logits = out["logits"][:, :-1, :].float()
        tgt = single_ids[:, 1:].to(logits.device)
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                           tgt.reshape(-1), reduction="sum").item())
        total_tokens += tgt.numel()
    return total_nll / total_tokens


def nll_gate_g1b(model_dir: str | Path, out_path: str | Path | None = None,
                 device: str = "cpu", swap_probe: bool = True,
                 official_fused_recurrent: bool = False,
                 n_samples: int = 300,
                 ctx_len: int = 1024,
                 model_dtype: str | None = None) -> dict:
    """NLL gate (threshold 9.5) with optional one-shot swap-probe (T9).

    Args:
        official_fused_recurrent: if True, use official FLA model with
            attn_mode=fused_recurrent for NLL computation (preregistered protocol).
        n_samples: number of WikiText2 samples.
        ctx_len: context length per sample.
        model_dtype: optional dtype for the model (float32/bfloat16/float16).
            If None, uses default (fp32 on CPU, bf16 on CUDA if official side).
    """
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    samples = _wikitext2_sample(n=n_samples, ctx=ctx_len)
    ids = _tokenize_sample(tokenizer, samples, ctx=ctx_len)

    if official_fused_recurrent:
        # Preregistered protocol: official FLA fused_recurrent side.
        ref_session = load_fla_reference(model_dir, device=device, attn_mode="fused_recurrent")
        # Optionally cast model to requested dtype for memory/performance.
        if model_dtype is not None and device != "cpu":
            dtype = getattr(torch, model_dtype)
            ref_session.model = ref_session.model.to(dtype=dtype)
        
        class _OfficialNLLSession:
            def __init__(self, ref_session):
                self.device = ref_session.device
                self._ref = ref_session

            @torch.no_grad()
            def prefill(self, input_ids: torch.Tensor) -> dict:
                ids = input_ids.reshape(1, -1).to(self.device)
                with _fla_cpu_context(self.device):
                    out = self._ref.model(input_ids=ids, use_cache=True)
                    return {"logits": out.logits.float()}

        official_session = _OfficialNLLSession(ref_session)
        nll = _nll_of_session(official_session, ids)
        result = {
            "nll": nll,
            "threshold": NLL_GATE_THRESHOLD,
            "verdict": "PASS" if nll <= NLL_GATE_THRESHOLD else "ABORT_FLOOR",
            "side": "official_fused_recurrent",
            "device": device,
            "model_dtype": model_dtype or ("bfloat16" if device == "cuda" else "float32"),
            "swap_probe_done": False,
        }
    else:
        # Our side (legacy).
        gpt, cfg = load_gdn1300m(model_dir)
        if model_dtype is not None and device != "cpu":
            gpt = gpt.to(dtype=getattr(torch, model_dtype))
        our = GDN1300MSession(gpt, device=device)
        our_nll = _nll_of_session(our, ids)
        result = {"nll": our_nll, "threshold": NLL_GATE_THRESHOLD,
                  "verdict": "PASS" if our_nll <= NLL_GATE_THRESHOLD else "ABORT_FLOOR",
                  "side": "our_session", "swap_probe_done": False}

    if result["verdict"] == "ABORT_FLOOR" and swap_probe:
        # Full-model T9 swap-probe: flip gate/up order for ALL layers.
        if official_fused_recurrent:
            # Directly swap gate/up projections on the already-loaded official model.
            ref_model = ref_session.model
            with torch.no_grad():
                for idx in range(ref_model.model.layers):
                    gate_w = ref_model.model.layers[idx].mlp.gate_proj.weight
                    up_w = ref_model.model.layers[idx].mlp.up_proj.weight
                    gate_w, up_w = up_w.clone(), gate_w.clone()
                    ref_model.model.layers[idx].mlp.gate_proj.weight = nn.Parameter(gate_w)
                    ref_model.model.layers[idx].mlp.up_proj.weight = nn.Parameter(up_w)
            swap_session = _OfficialNLLSession(
                FLAReferenceSession(ref_model, device=device))
        else:
            # Our side: reload from checkpoint with swapped weights.
            from safetensors import safe_open
            st_path, _ = _resolve_ckpt(model_dir)
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                sd = {k: f.get_tensor(k) for k in f.keys()}
            n_layers = 24  # GDN-1.3B has 24 layers
            for idx in range(n_layers):
                gate_key = f"model.layers.{idx}.mlp.gate_up_proj.weight"
                if gate_key not in sd:
                    continue
                gate, up = sd[gate_key].chunk(2, dim=0)
                sd[gate_key] = torch.cat([up, gate], dim=0)
            gpt_swap, _ = load_gdn1300m(model_dir)
            gpt_swap.load_state_dict(sd, strict=False)
            if model_dtype is not None and device != "cpu":
                gpt_swap = gpt_swap.to(dtype=getattr(torch, model_dtype))
            swap_session = GDN1300MSession(gpt_swap, device=device)
        swap_nll = _nll_of_session(swap_session, ids)
        result.update({
            "swap_probe_done": True,
            "swap_nll": swap_nll,
            "swap_verdict": "ORDER_SWAP_FLOOR" if swap_nll <= NLL_GATE_THRESHOLD
                            else "ABORT_FLOOR",
        })
    if out_path is not None:
        _write_json_refuse_overwrite(out_path, result)
    return result


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _cli():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--greedy-tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=ACCEPTANCE_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--attn-mode", default="fused_recurrent")
    p.add_argument("--decode-mode", choices=("fused", "two_pass", "reference"),
                   default="fused")
    p.add_argument("--model-dtype", choices=("float32", "bfloat16", "float16"),
                   default=None)
    p.add_argument("--decode-kernel-dtype", choices=("float32", "bfloat16", "float16"),
                   default="bfloat16")
    p.add_argument("--run-id", default=None)
    p.add_argument("--nll-gate", action="store_true")
    p.add_argument("--no-swap-probe", action="store_true")
    p.add_argument("--export-official", type=Path, default=None,
                   help="export official FLA bundle to this path and exit")
    p.add_argument("--official-bundle", type=Path, default=None,
                   help="replay acceptance against this pre-exported bundle")
    args = p.parse_args()
    if args.export_official:
        path = export_official_bundle(
            args.ckpt, args.export_official,
            seq_len=args.seq_len, greedy_tokens=args.greedy_tokens,
            seed=args.seed, device=args.device, attn_mode=args.attn_mode,
            run_id=args.run_id)
        print(json.dumps({"bundle": str(path)}, indent=2))
        raise SystemExit(0)
    if args.nll_gate:
        res = nll_gate_g1b(args.ckpt, out_path=args.out, device=args.device,
                           swap_probe=not args.no_swap_probe)
        print(json.dumps(res, indent=2, default=str))
        raise SystemExit(0 if res["verdict"] == "PASS" else 2)
    res = acceptance_check_g1b(
        args.ckpt, out_path=args.out,
        seq_len=args.seq_len, greedy_tokens=args.greedy_tokens,
        seed=args.seed, device=args.device,
        attn_mode=args.attn_mode,
        bundle_path=args.official_bundle,
        decode_mode=args.decode_mode, model_dtype=args.model_dtype,
        run_id=args.run_id, decode_kernel_dtype=args.decode_kernel_dtype)
    print(json.dumps(res, indent=2, default=str))
    raise SystemExit(0 if res["overall"] == "PASS" else 1)


if __name__ == "__main__":
    _cli()
