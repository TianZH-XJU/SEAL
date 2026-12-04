"""Pure-logic tests for Phase 1 profile tool (no GPU, no experiment)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triadic-gdn-inference" / "scripts"))


def test_mode_validation():
    import pytest
    from profile_model_decode import validate_mode, MODES
    assert validate_mode("fused") == "fused"
    assert validate_mode("two_pass") == "two_pass"
    assert MODES == ("fused", "two_pass")
    with pytest.raises(ValueError):
        validate_mode("reference")


def test_normalize_smoke():
    from profile_model_decode import normalize_args
    assert normalize_args(512, 16, True) == (128, 4)
    assert normalize_args(512, 16, False) == (512, 16)
    assert normalize_args(512, 16, False, True) == (64, 2)


def test_trace_fallback():
    from profile_model_decode import trace_status
    assert trace_status("chrome")["active"] == "chrome"
    f = trace_status("chrome", "export failed")
    assert f["active"] == "torch_structured" and "export failed" in f["error"]
    assert f["nsight"] == "unavailable (not attempted)"
    u = trace_status("chrome", "chrome failed; events write failed: disk full",
                     active="unavailable")
    assert u["active"] == "unavailable" and u["events_path"] is None
    e = trace_status("structured", active="torch_structured", events_path=Path("x.json"))
    assert e["active"] == "torch_structured" and e["events_path"] == "x.json"


def test_analyzer_empty(tmp_path):
    from analyze_profile import summarize
    assert summarize([])["n"] == 0


def test_stage_labels_canonical():
    import triadic_gdn_decode as d
    from analyze_profile import STAGE_LABELS
    assert tuple(d.STAGE_LABELS) == STAGE_LABELS
    assert len(STAGE_LABELS) == 7
    assert "short_convolution" in STAGE_LABELS
    assert "short_conv" not in STAGE_LABELS
    assert STAGE_LABELS[-1] == "host_dispatch_launch_gap"


def test_stage_markers_off_by_default():
    import triadic_gdn_decode as d
    assert d._STAGE_MARKERS["enabled"] is False
    d.enable_stage_markers(True)
    assert d._STAGE_MARKERS["enabled"] is True
    d.enable_stage_markers(False)
    assert d._STAGE_MARKERS["enabled"] is False


def test_tensor_audit_cpu():
    import torch
    from profile_model_decode import tensor_audit
    a = tensor_audit(torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert a["finite"] is True and a["shape"] == [2]
    assert a["absmax"] == 2.0 and len(a["sha256"]) == 64
    b = tensor_audit(torch.tensor([float("nan")]))
    assert b["finite"] is False


def test_compare_sidecars(tmp_path):
    from analyze_profile import compare_sidecars
    logits_t = [1.0, -2.0, 3.0]
    logits_f = [1.0, -2.0, 3.15]  # max_abs_diff 0.15 / max_abs 3 -> 0.05
    base = {"length": 64, "steps": 2, "state_count": 24,
            "logits_finite": True, "all_finite": True,
            "states": {"0": {"S": {"finite": True, "shape": [2]},
                             "conv_hist": {"finite": True}}}}
    fus = dict(base, mode="fused", run_id="rf", final_logits=logits_f)
    two = dict(base, mode="two_pass", run_id="rt", final_logits=logits_t)
    pf, pt = tmp_path / "f.json", tmp_path / "t.json"
    pf.write_text(json.dumps(fus), encoding="utf-8")
    pt.write_text(json.dumps(two), encoding="utf-8")
    out = compare_sidecars(pf, pt)
    assert abs(out["rel_logits"] - 0.05) < 1e-9
    assert out["correctness_pass"] is True
    assert out["reference_denominator"].startswith("two_pass")


def test_compare_sidecars_rejects_large_diff(tmp_path):
    from analyze_profile import compare_sidecars
    base = {"length": 64, "steps": 2, "state_count": 24,
            "logits_finite": True, "all_finite": True,
            "states": {"0": {"S": {"finite": True, "shape": [2]},
                             "conv_hist": {"finite": True}}}}
    fus = dict(base, mode="fused", run_id="rf", final_logits=[1.0, 2.0])
    two = dict(base, mode="two_pass", run_id="rt", final_logits=[10.0, 20.0])
    pf, pt = tmp_path / "f.json", tmp_path / "t.json"
    pf.write_text(json.dumps(fus), encoding="utf-8")
    pt.write_text(json.dumps(two), encoding="utf-8")
    assert compare_sidecars(pf, pt)["correctness_pass"] is False


def test_classify_quality_outcome():
    from quality_eval import classify_quality_outcome
    assert classify_quality_outcome(-6.0, -3.0) == "QUALITY_REGRESSION_FLAGGED"
    assert classify_quality_outcome(1.0, 3.0) == "QUALITY_IMPROVEMENT_FLAGGED"
    assert classify_quality_outcome(-1.0, 2.0) == "QUALITY_PARITY_WITHIN_CI"
    assert classify_quality_outcome(-4.0, -1.0) == "QUALITY_INCONCLUSIVE"  # CI entirely negative but not below -margin


def test_sample_indices_deterministic():
    from quality_eval import sample_indices
    a = sample_indices(100, 10, 42)
    b = sample_indices(100, 10, 42)
    assert a == b and len(a) == 10 and len(set(a)) == 10
    assert all(0 <= i < 100 for i in a)


def test_lambada_last_word_tokens():
    from quality_eval import lambada_last_word_tokens
    class T:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]  # trivial char-level
    ctx, tgt = lambada_last_word_tokens("hello world foo", T())
    assert ctx == [ord(c) for c in "hello world"]
    # target keeps its leading space (context-boundary tokenization, Plan fix #2)
    assert tgt == [ord(c) for c in " foo"]
    ctx2, tgt2 = lambada_last_word_tokens("single", T())
    assert ctx2 == [] and tgt2 == []


def test_ruler_needle_sample_shape():
    from quality_eval import ruler_needle_sample
    s = ruler_needle_sample(42, 256, n_needles=1)
    assert len(s["haystack"]) == 256
    assert 0 <= s["needles"][0]["pos"] < 256
    assert s["answer"] == s["needles"][0]["val"]
    # B1(c): front bucket must be reachable (old range excluded first quarter)
    assert s["position_bucket"] in ("front", "mid", "back")
    assert s["input_ids_sha256"] and len(s["input_ids_sha256"]) == 64


def test_position_bucket_bounds():
    from quality_eval import position_bucket
    assert position_bucket(0, 300) == "front"
    assert position_bucket(99, 300) == "front"
    assert position_bucket(100, 300) == "mid"
    assert position_bucket(199, 300) == "mid"
    assert position_bucket(200, 300) == "back"
    assert position_bucket(299, 300) == "back"


def test_ruler_front_bucket_reachable():
    # Regression: old sampling range [L//4, L-10) made 'front' impossible
    from quality_eval import ruler_needle_sample
    buckets = {ruler_needle_sample(20261126 + i, 512)["position_bucket"] for i in range(50)}
    assert "front" in buckets, f"front bucket unreachable: {buckets}"


def test_bootstrap_ci_deterministic_and_paired():
    from quality_eval import bootstrap_ci_diff
    cand = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0] * 20
    ref = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 20
    lo1, hi1 = bootstrap_ci_diff(cand, ref, n_resamples=2000, seed=7)
    lo2, hi2 = bootstrap_ci_diff(cand, ref, n_resamples=2000, seed=7)
    assert (lo1, hi1) == (lo2, hi2), "bootstrap must be seeded/deterministic"
    assert lo1 <= hi1
    # identical series -> CI degenerate at 0
    lo0, hi0 = bootstrap_ci_diff(cand, cand, n_resamples=2000, seed=7)
    assert lo0 == 0.0 and hi0 == 0.0
    # strata must match length
    import pytest
    with pytest.raises(AssertionError):
        bootstrap_ci_diff(cand, ref, n_resamples=100, seed=7, strata=["a"] * 3)


def test_summarize_runs_wires_classify(tmp_path):
    # B1(a): production path must call classify_quality_outcome (four-branch)
    import json as _json
    from quality_eval import summarize_runs

    def mk(mode, task, ems, sha="aa"):
        recs = [{"index": i, "em": bool(v), "exact_match": bool(v),
                 "input_ids_sha256": f"{sha}{i:04d}"} for i, v in enumerate(ems)]
        return [{"mode": mode, "task": task, "length": None, "records": recs}]

    ref = tmp_path / "opt_q_lambada_reference.json"
    cand = tmp_path / "opt_q_lambada_fused.json"
    ref.write_text(_json.dumps(mk("reference", "lambada", [1, 0, 1, 1] * 25)), encoding="utf-8")
    cand.write_text(_json.dumps(mk("fused", "lambada", [1, 0, 1, 1] * 25)), encoding="utf-8")
    out = summarize_runs(cand, ref, n_resamples=1000, seed=7)
    assert out["outcome"] == "QUALITY_PARITY_WITHIN_CI"  # identical -> CI [0,0] contains 0
    assert out["prefill_mode_invariant"] is True
    assert out["n_total_paired"] == 100
    # sha mismatch flips the invariant (B1(d): computed, not hardcoded)
    bad = _json.loads(cand.read_text(encoding="utf-8"))
    bad[0]["records"][0]["input_ids_sha256"] = "deadbeef" + "0" * 56
    cand.write_text(_json.dumps(bad), encoding="utf-8")
    out2 = summarize_runs(cand, ref, n_resamples=1000, seed=7)
    assert out2["prefill_mode_invariant"] is False


def test_pluggable_classify_three_branches():
    from pluggable_probe import classify_pluggable_outcome
    # CI lower bound >= +10% -> confirmed
    assert classify_pluggable_outcome(0.12, 0.20, 0.15) == "PLUGGABLE_GAIN_CONFIRMED"
    # point >= 5%, CI excludes 0 (lower > 0) but lower < 10% -> marginal
    assert classify_pluggable_outcome(0.01, 0.12, 0.07) == "MARGINAL"
    # point < 5% -> no effect
    assert classify_pluggable_outcome(-0.02, 0.04, 0.02) == "NO_EFFECT"
    # CI contains 0 -> NO_EFFECT even when point >= 5% (CA F4, plan §2 last clause)
    assert classify_pluggable_outcome(-0.05, 0.09, 0.06) == "NO_EFFECT"


def test_pluggable_rel_logits():
    from pluggable_probe import rel_logits
    base = [1.0, 2.0, 3.0]
    assert rel_logits(base, base) == 0.0
    # cand = 2*base -> ||base||/||base|| = 1.0
    assert abs(rel_logits([2 * x for x in base], base) - 1.0) < 1e-12
    import pytest
    with pytest.raises(ValueError):
        rel_logits([1.0], [1.0, 2.0])


def test_pluggable_bootstrap_deterministic():
    from pluggable_probe import _bootstrap_ci
    vals = [0.1, -0.05, 0.02, 0.0, 0.08, -0.01]
    a = _bootstrap_ci(vals, n_rep=1000)
    b = _bootstrap_ci(vals, n_rep=1000)
    assert a == b and a[0] <= a[1]


def test_lambada_eval_uses_context_only():
    # Plan Auditor G3 fix: the prefill must never see any target token; the old
    # code fed ctx+target[:-1] and compared against target[0].
    import torch
    sys_path = None
    from quality_eval import _eval_lambada_one

    calls = []

    class StubGPT:
        def __call__(self, x):
            calls.append(("prefill", x.tolist()[0]))
            lg = torch.zeros(1, 1, 10)
            lg[0, 0, 5] = 10.0
            return lg, None

        def decode_step(self, x):
            calls.append(("decode", int(x.item())))
            lg = torch.zeros(1, 1, 10)
            lg[0, 0, 6] = 10.0
            return lg

    r = _eval_lambada_one(StubGPT(), None, None, [1, 2, 3], [5, 6])
    assert r["valid"] and r["exact_match"] is True
    prefill_ids = calls[0][1]
    assert prefill_ids == [1, 2, 3], f"prefill saw target tokens: {prefill_ids}"
    assert calls[1] == ("decode", 5)


def test_niah_text_sample_shape():
    from quality_eval import build_niah_text_sample

    class T:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) % 1000 + 100 for c in s]  # char-level stand-in

    passages = ["alpha beta gamma delta. " * 20, "epsilon zeta eta theta. " * 20]
    s = build_niah_text_sample(T(), passages, 256, 20261126, 0, n_needles=1)
    assert s["input_ids"] and len(s["input_ids"]) <= 256
    assert s["answer_ids"] and all(isinstance(x, int) for x in s["answer_ids"])
    assert s["position_bucket"] in ("front", "mid", "back", "unknown")
    assert len(s["input_ids_sha256"]) == 64
    # Plan Auditor fix: the question template must survive at EVERY length
    q_tail = [ord(c) % 1000 + 100 for c in "\n\nQuestion: What is the magic number?\nAnswer:"]
    for L in (256, 1024, 2048, 4096):
        sL = build_niah_text_sample(T(), passages, L, 20261126, 0, n_needles=1)
        assert len(sL["input_ids"]) <= L, f"{L}: over budget"
        assert sL["input_ids"][-len(q_tail):] == q_tail, f"{L}: question truncated"
    s2 = build_niah_text_sample(T(), passages, 256, 20261126 + 100000, 1, n_needles=1)
    assert s2["seed_namespace"] != s["seed_namespace"]


def test_normalize_formal():
    import pytest
    from profile_model_decode import normalize_args
    assert normalize_args(512, 8, False, False, True) == (512, 8)
    with pytest.raises(ValueError):
        normalize_args(64, 2, True, False, True)   # smoke + formal
    with pytest.raises(ValueError):
        normalize_args(64, 2, False, True, True)   # gate_a + formal


def test_build_stem_prefix_rules():
    import pytest
    from profile_model_decode import build_stem
    assert build_stem("L128_fused_r1", "fused", 128, formal=True) == "formal_L128_fused_r1"
    with pytest.raises(ValueError):
        build_stem("formal_r1", "fused", 128, formal=True)   # double prefix
    with pytest.raises(ValueError):
        build_stem(None, "fused", 128, formal=True)           # formal needs run_id
    assert build_stem("fused_r1", "fused", 64, gate_a=True) == "gateA_fused_r1"
    assert build_stem(None, "fused", 128) == "profile_fused_L128"


def test_amdahl_direction():
    import pytest
    from analyze_profile import amdahl_predicted
    assert abs(amdahl_predicted(1.0) - 1.809) < 1e-9
    assert abs(amdahl_predicted(0.0) - 1.0) < 1e-9
    assert amdahl_predicted(0.4) > amdahl_predicted(0.2)  # larger recurrent share -> more headroom
    with pytest.raises(ValueError):
        amdahl_predicted(1.5)


def test_summarize_formal_excludes_smoke(tmp_path):
    from analyze_profile import summarize_formal
    six = ["qkv_projection", "short_convolution", "gate_projection",
           "recurrent_kernel", "output_norm_projection", "residual_mlp_rmsnorm"]
    base = {"mode": "fused", "length": 128, "finite": True, "state_count": 24,
            "cpu_wall_us": 1000.0, "cuda_event_us": 900.0,
            "stage_table": [{"stage": s, "status": "ok", "self_device_us": 10.0, "count": 3}
                            for s in six]}
    for rid, smoke in (("L128_fused_r1", False), ("L128_fused_r2", False), ("smoke_r0", True)):
        d = dict(base, run_id=rid, smoke=smoke)
        (tmp_path / f"formal_{rid}_meta.json").write_text(json.dumps(d), encoding="utf-8")
    out = summarize_formal(tmp_path)
    cfg = out["configs"][0]
    assert out["n_configs"] == 1
    assert cfg["n_runs"] == 2 and "smoke_r0" not in cfg["run_ids"]
    assert cfg["stages"]["host_dispatch_launch_gap"]["status"] == "derived"
    assert abs(cfg["stage_share_of_six"]["recurrent_kernel"] - 1 / 6) < 1e-9
    assert out["amdahl_comparisons"] == []  # no two_pass config in this fixture


def test_classify_h1_endpoints():
    from analyze_formal_traces import classify_h1
    assert classify_h1(0.249) == "LAUNCH_BOUND_CONFIRMED"
    assert classify_h1(0.25) == "MIXED_GPU_LAUNCH"      # endpoint belongs to MIXED
    assert classify_h1(0.749) == "MIXED_GPU_LAUNCH"
    assert classify_h1(0.75) == "GPU_DOMINATED"        # endpoint belongs to GPU_DOMINATED


def test_roofline_gap():
    from analyze_formal_traces import roofline
    r = roofline(153.691)
    assert abs(r["weight_mb_per_token"] - 383_053_590 * 2 / 2**20) < 1e-6
    assert 3.5 < r["floor_ms_per_token"] < 4.5
    assert 35 < r["gap_x"] < 45                          # ~38.5x expected


def test_census_trace_grouping(tmp_path):
    from analyze_formal_traces import census_trace, STAGES  # noqa: F401
    pid, tid = 7, 1
    events = []
    # two stage intervals on one stream: [100,200) conv; [200,300) mlp
    events.append({"cat": "gpu_user_annotation", "name": "short_convolution",
                   "pid": pid, "tid": tid, "ts": 100, "dur": 100})
    events.append({"cat": "gpu_user_annotation", "name": "residual_mlp_rmsnorm",
                   "pid": pid, "tid": tid, "ts": 200, "dur": 100})
    # kernels: inside conv (assigned), straddling boundary (start-anchored -> conv
    # containment fails, falls back -> unattributed), inside mlp, outside any
    events.append({"cat": "kernel", "name": "k_conv", "pid": pid, "tid": tid, "ts": 110, "dur": 5})
    events.append({"cat": "kernel", "name": "k_straddle", "pid": pid, "tid": tid, "ts": 195, "dur": 20})
    events.append({"cat": "kernel", "name": "k_mlp", "pid": pid, "tid": tid, "ts": 210, "dur": 10})
    events.append({"cat": "kernel", "name": "k_out", "pid": pid, "tid": tid, "ts": 400, "dur": 7})
    events.append({"cat": "kernel", "name": "k_otherstream", "pid": pid, "tid": 2, "ts": 120, "dur": 3})
    p = tmp_path / "formal_L128_fused_r1.trace.json"
    p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    c = census_trace(p)
    assert c["kernels"] == 5
    assert c["stages"]["short_convolution"]["kernel_count"] == 1
    assert c["stages"]["residual_mlp_rmsnorm"]["kernel_count"] == 1
    # straddling kernel (195-215 crosses 200 boundary) is NOT forced into a stage
    assert c["unattributed_count"] == 3
    assert abs(c["stages"]["short_convolution"]["exec_us"] - 5) < 1e-9
    assert abs(c["stages"]["residual_mlp_rmsnorm"]["exec_us"] - 10) < 1e-9
    assert abs(c["total_exec_us"] - (5 + 20 + 10 + 7 + 3)) < 1e-9


def test_parse_name():
    from analyze_formal_traces import parse_name
    mode, length, rep = parse_name(Path("formal_L512_two_pass_r2.trace.json"))
    assert (mode, length, rep) == ("two_pass", 512, 2)
    assert parse_name(Path("formal_L128_fused_r1.trace.json")) == ("fused", 128, 1)
    assert parse_name(Path("formal_L512_fused_r2.trace.json")) == ("fused", 512, 2)
    assert parse_name(Path("formal_L128_two_pass_r1.trace.json")) == ("two_pass", 128, 1)


def test_classify_opt3_endpoints():
    from launch_gap_probe import classify_opt3
    assert classify_opt3(1.5) == "LAUNCH_BOUND_CONFIRMED_JOINT"      # endpoint -> LAUNCH
    assert classify_opt3(2.0) == "LAUNCH_BOUND_CONFIRMED_JOINT"
    assert classify_opt3(1.49) == "MIXED_CONFIRMED_JOINT"
    assert classify_opt3(1.0) == "MIXED_CONFIRMED_JOINT"            # strictly host-bound sub-band
    assert classify_opt3(0.8) == "MIXED_CONFIRMED_JOINT"            # endpoint -> MIXED
    assert classify_opt3(0.79) == "GPU_DOMINATED_JOINT"


def test_a_step_us_and_spread():
    from launch_gap_probe import a_step_us, k_spread_pct
    assert abs(a_step_us(0.016, 16) - 1000.0) < 1e-9               # 16ms block -> 1000us/step
    spread = k_spread_pct({4: 1000.0, 8: 1010.0, 16: 990.0})
    assert abs(spread - 2.0) < 1e-9                                # (1010-990)/1000*100
    assert k_spread_pct({16: 123.0}) == 0.0


def test_compare_final_hashes(tmp_path):
    from launch_gap_probe import compare_final_hashes
    base = {"mode": "fused", "length": 128, "final_state_sha256": "abc"}
    p1, p2 = tmp_path / "r1.json", tmp_path / "r2.json"
    p1.write_text(json.dumps(base), encoding="utf-8")
    p2.write_text(json.dumps(dict(base, final_state_sha256="abc")), encoding="utf-8")
    assert compare_final_hashes(p1, p2)["determinism_check"] == "pass"
    p2.write_text(json.dumps(dict(base, final_state_sha256="xyz")), encoding="utf-8")
    assert compare_final_hashes(p1, p2)["determinism_check"] == "fail"


def test_adjudication_aggregation_pinned_to_k16():
    import pytest
    from launch_gap_probe import adjudication_a_step_us
    blocks = [
        {"k": 16, "regime": "A", "a_step_us": 100.0},
        {"k": 8, "regime": "A", "a_step_us": 90.0},   # must be ignored
        {"k": 16, "regime": "A", "a_step_us": 110.0},
        {"k": 16, "regime": "S", "step_walls_us": [1.0]},  # must be ignored
    ]
    assert adjudication_a_step_us(blocks, (4, 8, 16)) == 105.0
    with pytest.raises(ValueError):
        adjudication_a_step_us([], (4, 16))


def test_adjudication_fallback_uses_largest_k():
    from launch_gap_probe import adjudication_a_step_us
    blocks = [{"k": 4, "regime": "A", "a_step_us": 50.0}]  # smoke-style single K
    assert adjudication_a_step_us(blocks, (4,)) == 50.0


def test_classify_opt4_endpoints():
    from gemv_microbench import classify_opt4
    assert classify_opt4(0.60) == "WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED"   # endpoint -> MEMORY_BOUND
    assert classify_opt4(0.75) == "WEIGHT_STREAM_MEMORY_BOUND_CONFIRMED"
    assert classify_opt4(0.59) == "WEIGHT_STREAM_SUB_ROOFLINE"
    assert classify_opt4(0.30) == "WEIGHT_STREAM_SUB_ROOFLINE"             # endpoint -> SUB_ROOFLINE
    assert classify_opt4(0.29) == "WEIGHT_STREAM_FAR_OFF_ROOFLINE"


def test_family_bytes_includes_bias():
    from gemv_microbench import family_bytes
    # gate_out: 1024*128 weights + 1024 bias, 2B/entry
    assert family_bytes(1024, 128, True) == (1024 * 128 + 1024) * 2
    # qkv_proj: 3136*1024, no bias
    assert family_bytes(3136, 1024, False) == 3136 * 1024 * 2


def test_aggregate_util_and_share():
    from gemv_microbench import aggregate_util, aggregate_util_vs_spec, per_step_share_us, classify_opt4, SPEC_GB_S
    rows = [
        {"bytes_per_call": 6_422_528, "wall_us_per_call": 100.0, "reps": 200, "calls_per_step": 24},
        {"bytes_per_call": 2_097_152, "wall_us_per_call": 50.0, "reps": 200, "calls_per_step": 24},
    ]
    total_bytes = sum(r["bytes_per_call"] * r["reps"] for r in rows)
    total_us = sum(r["wall_us_per_call"] * r["reps"] for r in rows)
    expect_gbps = total_bytes / (total_us / 1e6) / 1e9
    assert abs(aggregate_util(rows) - expect_gbps) < 1e-9
    assert per_step_share_us(rows) == 100.0 * 24 + 50.0 * 24
    # util->verdict combination (the blocking-bug regression test):
    util = aggregate_util_vs_spec(rows)
    assert abs(util - expect_gbps / SPEC_GB_S) < 1e-12
    assert classify_opt4(util) == "WEIGHT_STREAM_FAR_OFF_ROOFLINE"  # ~0.03 util, not MEMORY_BOUND
    # a low-GB/s aggregate must NOT hit the MEMORY_BOUND endpoint:
    assert aggregate_util(rows) > 0.6  # GB/s alone exceeds the raw 0.60 number
    assert classify_opt4(aggregate_util(rows) / SPEC_GB_S) == "WEIGHT_STREAM_FAR_OFF_ROOFLINE"

def test_g1q_session_shim_mapping():
    """G1-Q shim: session.prefill/decode_one -> gpt(x)[0] / decode_step contract."""
    from quality_eval_g1q import SessionShim

    class FakeSession:
        def __init__(self):
            self.calls = []

        def prefill(self, x):
            self.calls.append(("prefill", tuple(x.shape)))
            return {"logits": x.float().unsqueeze(-1).repeat(1, 1, 7)}

        def decode_one(self, token_id):
            self.calls.append(("decode", int(token_id)))
            return {"logits": token_id}

    import torch
    sess = FakeSession()
    shim = SessionShim(sess)
    x = torch.arange(6).reshape(1, 6)
    logits, loss = shim(x)
    assert loss is None
    assert logits.shape == (1, 6, 7)          # [B, T, V] -> [0, -1] indexing works
    out = shim.decode_step(torch.tensor([[42]]))
    assert out == 42                           # decode_step takes the token id
    assert sess.calls == [("prefill", (1, 6)), ("decode", 42)]

