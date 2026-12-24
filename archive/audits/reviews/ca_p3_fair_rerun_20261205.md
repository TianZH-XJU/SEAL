# CA Audit Report — P3 Fair-Protocol Re-Run (E27)

**Artifact**: `triadic-gdn-inference/results/phase_ii/p3_tpot/p3_tpot_20261204_231656.json`  
**Run ID**: `p3_tpot_20261204_231656`  
**Date**: 2026-12-05  
**Auditor**: Code Audit (CA)  
**Verdict**: ✅ PASS

---

## Scope

Read-only audit of the P3 fair-protocol re-run code and artifact after the logit-correctness fix.

## Findings

### 1. Protocol Fairness

- **PASS**: Both eager and graph branches use `apply_capture_safe=True` with identical `total_tokens`.
- **PASS**: Logits compared from pre-timing single-step forward (`_single_step_logits`) under identical capture-safe patch.
- **PASS**: `stability_steps=200` replay stability gate enforced.

### 2. Logit Correctness

- **PASS**: All 50 seeds have `logit_rel_l2=0.0` (exact match).
- **PASS**: No debug prints or placeholder tensors in correctness comparison.
- **PASS**: Pre-timing logits extracted before any graph replay mutates state.

### 3. Artifact Integrity

- **PASS**: New artifact `p3_tpot_20261204_231656.json` does not overwrite any frozen artifact.
- **PASS**: Unique `run_id`, distinct from retired `p3_tpot_20261204_211812.json`.
- **PASS**: SHA256: `32f705a43b899d92fd34ee624c0e8e8003febfa447bae92c257a084219409576`.

### 4. Code Quality

- **PASS**: No debug prints, temp files, or dead code in `p3_tpot_subprocess.py`.
- **PASS**: Both `_measure_graph` and `_measure_eager` uninstall capture-safe patch in `finally` blocks.
- **PASS**: AB/BA randomization with fixed RNG seed `20261205`.

## Conclusion

The P3 fair-protocol re-run implements a correct, fair comparison between capture-safe eager and graph-replay paths. All 50 seeds pass correctness and stability gates. The artifact is valid for ACL submission.
