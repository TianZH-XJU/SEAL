# DA Data Audit — Phase III WP0/WP1 (GDN-340M), v2 closure

**Date**: 2026-12-09  
**Role**: DA (Data Analyst)  
**Branch**: `phase-iii-gdn340m`  
**HEAD at audit close**: `cad1710` (WP5 v2)  
**WP0/WP1 closure commit**: `972b8115e6a370e789bd076f22765f9771d7304e` (v2 artifacts)  
**v1 baseline for WP0/WP1**: `cc309e7ee54e0af5fb1f3080b64958b6ac8e7faa`  
**Scope**: WP0 geometry/mapping freeze and WP1 canonical D=256 prefill. The branch advanced during the audit: v1 WP1 (`012830`, 3 arms) was superseded by the v2 closure (`014428`, 4 named arms, FLA oracle parity, pytest log). This report audits the v2 **snapshot at commit `972b811`** and records the v1 state as historical. The live worktree at audit close is dirty with concurrent WP5/WP0-WP1 script edits; those are noted in §3.14 and are not part of the audited v2 artifacts. WP2–WP4 numbers are out of scope; their timestamps are used only for the sequencing finding H2.

---

## Verdict

**CONDITIONAL** — the v2 WP0/WP1 data are internally consistent and materially stronger than v1: four named arms all match the canonical 24-layer state, FLA logits parity passes at `1.83e-6` max positional rel-L2, the checkpoint/geometry/prompt and v2-snapshot manifest hashes verify, and 1713 MiB peak is below the 3584 MiB cap. The remaining issues are gate evidence and packaging, not contradictory numbers:

- **M1 (blocking)**: `all_finite: true` still covers only S/hist; the full `[1,128,32000]` logits finiteness required by `PHASE_III_GDN340M_PROTOCOL.md:73` is not recorded (the same bug as v1).
- **H1 (blocking packaging)**: the v1 manifest/provenance and v1 WP1 artifact are still present and `status: current`; the protocol's artifact list (`:83`) still names the v1 manifest, not `_v2.json`. A verifier following the protocol will read stale v1 and fail its script/protocol hashes.
- **M4**: the v2 protocol freeze and 7/10 manifest entries are CRLF worktree hashes; the protocol sidecar's `protocol_sha256` is not reproducible from a fresh LF checkout.
- **M3**: WP0 pins the repo-local tokenizer `1d5b…`, while the project-wide dataset manifest/E21 NLL path use `8eea…`; the same text tokenizes differently.
- **M2**: FLA parity covers logits only; the plan's 24-state/conv-history parity (`PHASE_III_CROSS_MODEL_FULL_PIPELINE_PLAN.md:203`) is absent.
- **H2 (process, out-of-scope note)**: WP2–WP4 artifacts were generated 01:36–01:41, before the WP1 v2 closure (01:44:56) satisfied the four-arm gate, and before any logits-finite evidence existed.
- **M6**: the protocol gate was amended after the v2 artifact and oracle run; the "pre-registered before code smoke" status needs a dated amendment record.
- **M7 (snapshot)**: the live worktree has uncommitted edits to the three WP0/WP1 scripts, so current-worktree manifest verification is 7/10; the edits appear to target M1/M2/L4 but are not committed/re-run and have no new artifact.

**Do not treat WP1 as fully passed until M1 and H1 are closed; do not reuse WP2–WP4 as gated results until they are re-validated against the v2 four-arm cache.**

**Read-only statement**: `git status --short` was empty at audit start. No tracked source, result, manifest, or doc was modified by this audit. The branch advanced during the audit (`ebbd1af` WP2–WP4, `972b811` WP0/WP1 closure, `ea0490d` WP5, `cad1710` WP5 v2); at close the worktree also had uncommitted edits to three WP0/WP1 scripts and new WP5 artifacts/reports from concurrent work. I did not modify any of them. The v2 artifact/manifest/provenance bytes were verified against the `972b811` snapshot; script line references use the committed v2 blob (`bdec8f52…`) except where explicitly marked live-worktree (M7/§3.14). Verification scripts were written only under `C:\Users\zyc\AppData\Local\Temp\opencode\`; this report is the only repository write made by this audit.

---

## 1. Artifacts

### 1.1 v2 (current WP0/WP1 closure, commit `972b811`)

| Artifact | Path | SHA256 (v2 snapshot / unchanged artifact) | Bytes |
|---|---|---|---|
| WP0 geometry | `triadic-gdn-inference/results/phase_iii/gdn340m_wp0_geometry_20261209_012936.json` | `468e4ba9f4b959ff51af944a1accbc752d9b00c3d1c6b207d71f88311baed12d` | 227,732 |
| WP1 canonical prefill v2 | `triadic-gdn-inference/results/phase_iii/gdn340m_canonical_prefill_20261209_014428.json` | `3803464507f566d826095aa855e6c211ed0b44eefd35c63d448426af89025b8f` | 64,032 |
| Oracle parity | `triadic-gdn-inference/results/phase_iii/gdn340m_oracle_parity_20261209_014502.json` | `3fb4e83b9dc57eba2184c93e0c458f68ce10d5779a33187b4d23d4d7afae79d9` | 2,760 |
| WP0 pytest log | `triadic-gdn-inference/results/phase_iii/gdn340m_wp0_pytest.log` | `6c7fed4c61c0c772bad2c216725dfaa6d6e0cdcda68105ffd86981a722e3cda5` | 204 |
| Protocol | `PHASE_III_GDN340M_PROTOCOL.md` | `3e974a92ad44e14a108b99640420b765fc6d736886903020fa122786647c5a8d` | 3,730 |
| Protocol freeze sidecar | `PHASE_III_GDN340M_PROTOCOL.md.sha256` | `7fd093ba4f6aaba358a75f4d500cc5bb049a22d8de5354290c78bc6eac5f1dcf` | 212 |
| WP0 script | `triadic-gdn-inference/scripts/p8_gdn340m_wp0_geometry.py` | `beb16d3f8f50060ba0c48c61f310c9909e91ca32c0d5659ecb8578a8d143110d` | 4,010 |
| WP1 script | `triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py` | `bdec8f5248759e1750d78c8d8b9d66fcff5e87aae9827ed18977aa1820d32078` | 9,172 |
| Oracle script | `triadic-gdn-inference/scripts/p8_gdn340m_oracle_parity.py` | `c557e6454f04aa35ebeb91948201d5ec28aaface5f30a31d0daf8335c0ea8bb0` | 3,753 |
| Provenance v2 | `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_provenance_v2.json` | `26237bc8fb06ca131ed4030c4825d21f4bac1fd49bc247fba30c5977912fd1df` | 2,211 |
| Manifest v2 | `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_manifest_v2.json` | — (not self-listed) | 2,762 |
| Checkpoint | `triadic-gdn-inference/checkpoints/gdn340m/model.safetensors` | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | 1,598,174,184 |

### 1.2 v1 (historical, superseded)

| Artifact | Path | SHA256 | Bytes |
|---|---|---|---|
| WP1 canonical prefill v1 | `triadic-gdn-inference/results/phase_iii/gdn340m_canonical_prefill_20261209_012830.json` | `c6c0dccbdcd555a13ff714e4dfdd4a67d6610fd8f179bee16ad267a97a89b6a0` | 51,529 |
| v1 WP1 script | `triadic-gdn-inference/scripts/p8_gdn340m_canonical_prefill.py` at `cc309e7` | `3db2601c8063eaeb5e51713b04765ba54df1bd477e780195e81244082305b014` | 8,695 |
| v1 protocol | `PHASE_III_GDN340M_PROTOCOL.md` at `cc309e7` | `fc3fbc0226ca4cbe899bdf07c22990c7e52869fb3c3a708b514ca22843e2396d` | 3,384 |
| v1 provenance | `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_provenance.json` | `745fcd38a366cf2b74b5e9e18c7f7d3135c3c0c3e08e778ce3463628c64d23d8` | 1,562 |
| v1 manifest | `triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_manifest.json` | — (not self-listed) | 1,727 |

The v1 and v2 canonical preflights are numerically identical: same prompt hash, same `logits_sha256` `a86bbf38…faa2`, same `state_sha256` `9e40d162…03ee`, same 24-layer hash list (digest `2e8e017d…3953`). The v2 run adds four named arms, oracle parity, and a pytest log; it does not change the canonical prefill.

---

## 2. Check matrix (v2 current)

| # | Check | Result | Evidence |
|---:|---|---|---|
| 1 | Checkpoint SHA equals `57845cde…41551` | **PASS** | actual `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551`, 1,598,174,184 B; WP0 `:7-8`; v2 WP1 `:7`; `SHA256REGISTRATION.json:15-18` |
| 2 | Geometry H4/D256/E1/C3072/24/conv4/qkv `[1024,1024,1024]` | **PASS** | v2 WP1 `:19-32`; WP0 `:13-26`; independent safetensors header (q/k/v `[1024,1024]`, conv `[1024,1,4]`, 24 layers, qkv out 3072) |
| 3 | Prompt length 128 | **PASS** | `prompt.len=128` v2 `:35`; 128 IDs `:37-166`; 128 unique; range 110–31249 |
| 4 | Prompt SHA recomputes | **PASS** | `67101a1e…3268` v2 `:36`; SHA256 of int64-LE bytes matches exactly |
| 5 | Run1/run2 logits SHA equal | **PASS** | `a86bbf38…faa2` v2 `:178` = `:641`; `determinism.pass=true` `:640` |
| 6 | Run1/run2 state SHA equal | **PASS** | `9e40d162…03ee` v2 `:179` = `:642` |
| 7 | 24 layer S/hist shapes, uniqueness, finiteness | **PASS** | 24 layers v2 `:180-637`; all `[1,4,1,256,256]` / `[1,3,3072]`; 24 unique S + 24 unique hist; all finite; layer-list digest `2e8e017d…3953` |
| 8 | Four named arm initial states identical | **PASS** | `baseline_two_pass` `:645`, `fused_eager` `:1108`, `fused_conv_eager` `:1571`, `graph_fused_conv` `:2034`; all combined `9e40d162…03ee`; all 24/24 layer lists equal canonical; `arm_initial_state_match=true` `:2498` |
| 9 | Full logits finite | **FAIL / PARTIAL** | `all_finite:true` `:2499`, but script `:212` checks only `S_finite`/`hist_finite`; no `logits_finite`; protocol `:73` requires full logits finite (M1) |
| 10 | FLA oracle logits parity | **PASS** | max positional rel-L2 `1.8317202830075985e-06 <= 1e-2`; mean `5.37451171567227e-07`; top-1 `true`; `pass=true`; oracle `:178-181` |
| 11 | FLA oracle state/hist parity | **PARTIAL** | `fla.n_states=24`, `state_shapes` recorded (`oracle:30-31`), but no state/hist values, hashes, or deltas; plan `:203` requires them (M2) |
| 12 | WP0 pytest evidence | **PARTIAL** | log 204 B, `20 passed in 9.12s`, hash `6c7fed4c…`; no command/test names (M5) |
| 13 | Peak memory < 3.5 GiB cap | **PASS** | `1713 MiB` v2 `:2500`; cap 3584 MiB (plan `:297`); 47.8 %; live-set 1704.40 MiB + 8.6 MiB overhead |
| 14 | Elapsed sane | **PASS** | prefill `10.641888 s` v2 `:172`; total `22.649798 s` `:2501`; 2×10.6419 + 1.3660 s overhead; 3.464 ms/layer-step (128×24) |
| 15 | Manifest v2 10/10 worktree hashes/bytes | **PASS at v2 snapshot** | all 10 matched at `972b811`; live worktree 7/10 because three scripts have concurrent uncommitted edits (§3.14, M7) |
| 16 | Manifest v2 fresh-LF reproducibility | **PARTIAL** | 3/10 match committed LF blobs; 7/10 are CRLF worktree-only (M4) |
| 17 | Provenance v2 script/artifact hashes | **PASS at v2 snapshot** | protocol `3e974a92…`; scripts `beb16d3f…`, `bdec8f52…`, `c557e645…`; 9/9 artifacts (`provenance_v2:11-30`); live worktree scripts differ (§3.14); CRLF caveat (M4) |
| 18 | v1 → v2 canonical state unchanged | **PASS** | same prompt/logits/state/24-layer digest; v2 only adds arms/parity |
| 19 | v1 manifest/protocol supersession | **FAIL** | v1 manifest still `status:current`; protocol `:83` still names v1 manifest; v1 pins script `3db2601c…` / protocol `fc3fbc…`, both stale (H1) |
| 20 | No v1.9 modification | **PASS** | `git diff --name-status ba7ef977..HEAD` = 31 additions, 0 modifications/deletions |

---

## 3. Detailed evidence

### 3.1 Checkpoint

| Property | Value | Source |
|---|---|---|
| SHA256 | `57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` | full-file recompute; WP0 `:7`; v2 WP1 `:7` |
| Bytes | 1,598,174,184 | recompute; WP0 `:8` |
| Format | safetensors, `__metadata__={"format":"pt"}`, 48,992-byte header | header parse |
| Tensors | 459, all `F32` | header parse |
| Parameters | 399,531,296 (`399,531,296 × 4 = 1,598,125,184` data B; `+48,992+8 = 1,598,174,184`) | header parse |
| Non-finite weights | 0 / 459; max abs `1.8431410789489746` | full array scan |
| Key shapes | `model.embeddings [32000,1024]`; `lm_head [32000,1024]`; q/k/v `[1024,1024]`; conv `[1024,1,4]`; `o_norm [256]`; MLP `[2816,1024]` | header parse |

The SHA/bytes also match the v1.9-era registration `checkpoints/gdn340m/SHA256REGISTRATION.json:15-18` and earlier declarations (`paper/ARTIFACT_DECLARATION.md:73`, `submission/artifacts/E21_NLL_GATE_GDN340M.md:16`).

### 3.2 Geometry

| Field | Protocol | v2 WP1 | WP0 | Independent weights |
|---|---:|---:|---:|---|
| `n_layers` | 24 | 24 | 24 | 24 layer groups |
| `H` | 4 | 4 | 4 | q/k/v width 1024 / head_dim 256 |
| `E` | 1 | 1 | 1 | config `expand_v=1` |
| `D` | 256 | 256 | 256 | `o_norm.weight [256]` |
| `C` | 3072 | 3072 | 3072 | qkv_proj out 3072 |
| `conv_size` | 4 | 4 | 4 | `qkv_conv1d [3072,4]` / author `[1024,1,4]` |
| `qkv_sizes` | `[1024,1024,1024]` | `[1024,1024,1024]` | `[1024,1024,1024]` | q/k/v `[1024,1024]` |
| `qkv_proj_out` | 3072 | 3072 | 3072 | 3072 |

Sources: v2 WP1 `:19-32`; WP0 `:13-26`; protocol `:13,19-21`. WP0 `geometry_mismatches:{}` `:41`, `use_short_conv:true` `:42`, `tie_word_embeddings:false` `:43`.

WP0 mapping report (unchanged from v1):

| Mapping check | Observed | Expected |
|---|---:|---:|
| Source tensors | 459 | 459 header tensors |
| Source shape matches | 459/459 (0 missing, 0 mismatch, 0 duplicate) | 459 |
| Unique targets | 339 | `counts.n_targets=339` |
| `n_mapped/n_drop/n_bridge` | 435/24/24 | `:8299-8302` |
| `n_target_only/n_layers` | 72/24 | `:8303,8305` |

`counts` at `gdn340m_wp0_geometry_20261209_012936.json:8298-8305`; entries `:44-8297`; geometry block `:8307-8314`.

### 3.3 Prompt

| Field | Value | Source |
|---|---|---|
| Seed | 20265001 | v2 `:34`; protocol `:46` |
| Length | 128 | v2 `:35` |
| Token IDs | 128 unique, min 110, max 31249 (all `<32000`) | v2 `:37-166` |
| Token SHA256 | `67101a1e48dba2912b1e097a972802cd9ba6fd0e91a0ea99c77d9431f1a53268` | v2 `:36` |
| Independent recompute | SHA256 of int64-LE token bytes = same `67101a…3268` | — |

The oracle parity prompt is the first 32 tokens of this prompt: the oracle's `prompt.token_sha256` `855cf061797dbb737e3d6c3ac9f4fa38c7bf101c25b9ac0312d50ce9664d4083` equals the SHA256 of the first 32 IDs.

### 3.4 Determinism

| Field | Value | Source |
|---|---|---|
| Implementation / kernel | `stepwise_reference_fp32` / `naive_recurrent_triadic_gdn` | v2 `:169-170` |
| Prefill elapsed | `10.641888299956918 s` | v2 `:172` |
| Logits shape | `[1,128,32000]` | v2 `:173-177` |
| Logits SHA run1 / run2 | `a86bbf38ea561c252c6ae6e6e541d54665b53bceb00fdee43e8b8e5d9dd3faa2` / same | v2 `:178,641` |
| State SHA run1 / run2 | `9e40d162920b38f15ff64c34ac67821998cc1818c3f515875d2ac493c49403ee` / same | v2 `:179,642` |
| `determinism.pass` | `true` | v2 `:640` |

The v1 and v2 canonical logits/state are identical, so the determinism result also reproduces across the two independent processes (v1 at 01:28, v2 at 01:44).

### 3.5 Four named arms (v2 closure of the v1 three-arm gap)

| Arm | Key line | Combined SHA | Layers | 24/24 equal canonical | Finite |
|---|---:|---|---:|---|---|
| `baseline_two_pass` | `:645` | `9e40d162…03ee` | 24 | yes | yes |
| `fused_eager` | `:1108` | `9e40d162…03ee` | 24 | yes | yes |
| `fused_conv_eager` | `:1571` | `9e40d162…03ee` | 24 | yes | yes |
| `graph_fused_conv` | `:2034` | `9e40d162…03ee` | 24 | yes | yes |

All four arm layer-hash lists hash to the same digest `2e8e017d5bb6e56c9b4537f691f4c0b44a46ad6d55b6e9976a85f62ca3083953` as the canonical list; `arm_initial_state_match:true` `:2498`. This satisfies the v2 protocol gate `:71` ("Four named arms … initial state hashes are identical"). The v1 three-arm gap is closed.

### 3.6 Layer states

- 24 entries, indices 0–23 (`v2:180-637`).
- Every `S_shape=[1,4,1,256,256]`, every `hist_shape=[1,3,3072]`.
- 24 unique S hashes, 24 unique hist hashes; no duplicate layer pairs.
- Every `S_finite=true`, `hist_finite=true`; the v1 and v2 layer lists are identical (digest `2e8e…3953`).
- Full table in Appendix A.

### 3.7 FLA oracle parity (v2 closure of the prior v1 audit's M2, logits only)

| Field | Value | Source |
|---|---|---|
| Prompt | 32 tokens, seed 20265001, SHA `855cf061…4083` | oracle `:6-10` |
| Ours logits SHA / shape | `49c893a1275db21f911c07cf62c63021f1ad4ca555f982fe2ad000e7d163de5a` / `[1,32,32000]` | oracle `:15-21` |
| FLA logits SHA / shape | `b717e42756086dcd8fd428efa43ad95f5a5f0417c7fc1f1272293a6a4978ec2e` / `[1,32,32000]` | oracle `:23-29` |
| Max positional rel-L2 | `1.8317202830075985e-06` | oracle `:178` |
| Mean positional rel-L2 | `5.37451171567227e-07` | oracle `:179` |
| Top-1 agreement | `true` | oracle `:180` |
| Tolerance | `1e-2` / top-1 true | oracle `:11-13` |
| `pass` | `true` | oracle `:181` |

The logits parity is strong. The artifact also records `fla.n_states=24` and `state_shapes` `[1,4,256,256]` (`oracle:30-31`), but does **not** record any FLA state/hist values, hashes, or deltas. The plan's WP1 line `:203` asks for 24 recurrent states and conv histories; the v2 protocol gate `:72` was narrowed to logits only. M2.

### 3.8 WP0 pytest log

- File: `gdn340m_wp0_pytest.log`, 204 bytes, SHA `6c7fed4c61c0c772bad2c216725dfaa6d6e0cdcda68105ffd86981a722e3cda5`.
- Content: `.................... [100%]` then `20 passed in 9.12s`.
- Pinned in v2 manifest `:29-30` and provenance `:24`.
- No command line, test file names, or test IDs. The log proves 20 tests passed somewhere, but not that they cover the WP0 mapping assertions. M5.

### 3.9 Memory and timing

| Metric | Value | Check |
|---|---:|---|
| `peak_memory_mib` | **1713** | v2 `:2500`; `max_memory_allocated` `p8…:179,213` |
| 3.5 GiB cap | 3584 MiB | plan `:297` |
| % of cap / card | 47.8 % / 41.8 % | 1713/3584; 1713/4095 |
| Theoretical live set | 1704.40 MiB | weights 1524.091 + 2 caches 49.688 + 4 arms 99.375 + 2 logits 31.250 |
| Measured − live set | +8.60 MiB | allocator overhead |
| Prefill elapsed | 10.641888 s | v2 `:172` |
| Total elapsed | 22.649798 s | v2 `:2501` |
| Layer-steps | 3,072 (128×24) | 3.464 ms/step |

The 1713 MiB figure is arithmetically consistent with the live tensors (four arm copies add 24.84 MiB over v1; measured +23 MiB). It is below 3584 MiB. L2: it is torch-allocated, not whole-GPU `nvidia-smi`.

### 3.10 v2 manifest and provenance

Manifest v2 declares 10 entries (`manifest_v2:4`). At the v2 snapshot (`972b811`) all 10 raw worktree hashes/bytes matched; the live worktree has since diverged for the three script entries (§3.14). The snapshot table:

| Entry | Manifest SHA256 | Bytes | Worktree |
|---|---|---:|---|
| WP0 geometry | `468e4ba9f4b959ff51af944a1accbc752d9b00c3d1c6b207d71f88311baed12d` | 227,732 | yes |
| WP1 v2 | `3803464507f566d826095aa855e6c211ed0b44eefd35c63d448426af89025b8f` | 64,032 | yes |
| Oracle parity | `3fb4e83b9dc57eba2184c93e0c458f68ce10d5779a33187b4d23d4d7afae79d9` | 2,760 | yes |
| Pytest log | `6c7fed4c61c0c772bad2c216725dfaa6d6e0cdcda68105ffd86981a722e3cda5` | 204 | yes |
| Protocol | `3e974a92ad44e14a108b99640420b765fc6d736886903020fa122786647c5a8d` | 3,730 | yes |
| Protocol sidecar | `7fd093ba4f6aaba358a75f4d500cc5bb049a22d8de5354290c78bc6eac5f1dcf` | 212 | yes |
| WP0 script | `beb16d3f8f50060ba0c48c61f310c9909e91ca32c0d5659ecb8578a8d143110d` | 4,010 | yes |
| WP1 script | `bdec8f5248759e1750d78c8d8b9d66fcff5e87aae9827ed18977aa1820d32078` | 9,172 | yes |
| Oracle script | `c557e6454f04aa35ebeb91948201d5ec28aaface5f30a31d0daf8335c0ea8bb0` | 3,753 | yes |
| Provenance v2 | `26237bc8fb06ca131ed4030c4825d21f4bac1fd49bc247fba30c5977912fd1df` | 2,211 | yes |

Provenance v2 (`phase_iii_gdn340m_wp01_provenance_v2.json`):

- `git_head = ebbd1af2e6ff26e84be50c0cacbb36ae75aa1b42` (`:4`) — the WP2–WP4 commit, 13 s before the WP0/WP1 closure commit; scripts were uncommitted at generation.
- `ckpt_sha256 = 57845cdeb5f344785e170dc0aa41ce81f4e956113bb1ec048eac7c1f65e41551` (`:6`)
- `gpu = NVIDIA GeForce RTX 3050 Ti Laptop GPU`, `gpu_total_mib=4095`, `torch=2.14.1+cu130`, `triton=3.9.0` (`:7-10`)
- protocol `3e974a92…` (`:11-13`)
- scripts `beb16d3f…`, `bdec8f52…`, `c557e645…` (`:15-19`)
- 9 artifacts (`:20-30`); all 9 raw hashes match.

**Fresh-checkout caveat (M4)**: only **3/10** manifest entries match the committed LF blob (pytest log, WP0 script, oracle script). Seven are CRLF worktree-only:

| Entry | Manifest / worktree | Committed LF blob | Bytes (WT / LF) |
|---|---|---|---|
| WP0 geometry | `468e4ba9…d12d` | `7a354a1cffbe6e6cd378c4b1dd1d5f91587c0a535456a5bced4166b347fc8a0d` | 227,732 / 219,396 |
| WP1 v2 | `38034645…5b8f` | `fd0e43fafaec436998eebea8ff21a004feadba8a45a1b0facc4650a430d19df4` | 64,032 / 61,529 |
| Oracle parity | `3fb4e83b…79d9` | `1b6d6e78fd1bab0379cb22e5be41173ca816653c6be0ec0788a830e62f622d95` | 2,760 / 2,577 |
| Protocol | `3e974a92…5a8d` | `5af98c29f22c81f596e1241a03cd2a8e67a818eda3ce5fde7019def74de170f6` | 3,730 / 3,640 |
| Protocol sidecar | `7fd093ba…1dcf` | `d837a6f6031c315412028d05c07afefd77e4201d6208d582e450aeb6ea6962ea` | 212 / 211 |
| WP1 script | `bdec8f52…2078` | `d2ffbc14ee13603f87ad0fd25c23d497a3a392f5e180f6cd7c0626a441f6f633` | 9,172 / 8,943 |
| Provenance v2 | `26237bc8…d1df` | `0c888ca5ad1b0aec456aa3887b790ad5e3218b7a1e482c7010b482eb54f802ad` | 2,211 / 2,181 |

`.gitattributes:3-4` forces `*.py` and `*.md` to LF, so a fresh checkout gets the LF forms for the script and protocol. The protocol sidecar itself records `protocol_sha256=3e974a92…` (the CRLF worktree form), so the freeze cannot be verified from a fresh LF checkout: the fresh protocol hash is `5af98c29…`, not `3e974a92…`. This is worse than the v1 packaging issue because the protocol freeze itself is affected.

The sidecar content is:

```
protocol_sha256=3e974a92ad44e14a108b99640420b765fc6d736886903020fa122786647c5a8d
canonical_prefill_sha256=bdec8f5248759e1750d78c8d8b9d66fcff5e87aae9827ed18977aa1820d32078
frozen_utc=2026-12-08T17:45:50.7216801Z
```

### 3.11 v1 → v2 supersession and protocol path

- v1 manifest `phase_iii_gdn340m_wp01_manifest.json` still has `n_entries=6`; its WP1 entry is the v1 artifact `012830` (`:14-16`), its script pin is `3db2601c…` (`:35-37`), its protocol pin is `fc3fbc…` (`:21-23`), and its status is `current` (`:17`).
- The current script hash is `bdec8f52…`; the current protocol hash is `3e974a92…`; the current WP1 artifact is `014428`. The v1 manifest therefore fails its own pins against the current tree.
- The v1 protocol (at `cc309e7`) had hash `fc3fbc…`; the v2 protocol hash is `3e974a92…`.
- Protocol §4 still names the v1 manifest path: `results/manifests/phase_iii_gdn340m_wp01_manifest.json` (`PHASE_III_GDN340M_PROTOCOL.md:83`), not `_v2.json`.
- The v2 manifest does not list the v1 manifest/artifact as `superseded_by` or historical. A verifier following the protocol's artifact list reads the stale v1 manifest and fails.

This is H1. The v2 data are not affected, but the traceability path is.

### 3.12 v1.9 immutability

- `git diff --name-status ba7ef977..HEAD` = **31 additions, 0 modifications/deletions** (grouped: all `A`; no `M/D/R`).
- Checkpoint SHA matches the v1.9-era `SHA256REGISTRATION.json:15-18`.
- Global tokenizer `checkpoints/tokenizer/tokenizer.json` remains `8eea70c4…a6f1` (dataset manifest pin).
- No v1.9 file was modified.

### 3.13 Timeline and sequencing

| Local time (2026-12-09) | Event | Source |
|---|---|---|
| 01:28:56 | v1 WP1 artifact `012830` (3 arms) | file mtime |
| 01:30:38 | v1 WP0/WP1 commit `cc309e7` | git |
| 01:36:39 | WP2 arena smoke | file mtime |
| 01:38:52 | WP4 full-state | file mtime |
| 01:41:48 | WP4 10-seed pilot | file mtime |
| 01:42:23 | WP2–WP4 commit `ebbd1af` | git |
| 01:44:56 | v2 WP1 artifact `014428` (4 arms) | file mtime |
| 01:45:24 | Oracle parity artifact | file mtime |
| 01:45:50 | Protocol sidecar `frozen_utc` | sidecar |
| 01:46:20 | v2 manifest/provenance | manifest `:3` |
| 01:46:30 | WP0/WP1 closure commit `972b811` | git |
| 01:49:45 | WP5 protocol freeze `ea0490d` | git |

WP2–WP4 artifacts were produced **before** the v2 four-arm WP1 closure and before the closure commit. The v1 WP1 gate had only three arms and no logits-finite check. This is H2 (process, out-of-scope for WP1 numbers).

### 3.14 Snapshot / live-worktree caveat

At audit close (`cad1710`) the worktree is dirty with concurrent work. The v2 artifacts/manifest/provenance themselves are unchanged and still match the `972b811` snapshot, but the three WP0/WP1 script entries no longer match the live worktree:

| Script | v2 manifest pin (`972b811`) | Live worktree at close | Status |
|---|---|---|---|
| `p8_gdn340m_canonical_prefill.py` | `bdec8f5248759e1750d78c8d8b9d66fcff5e87aae9827ed18977aa1820d32078` | `1d4408866e82aa76a8a19a544a2baae27b1b451013f4b2086c223851b8226e78` | modified |
| `p8_gdn340m_oracle_parity.py` | `c557e6454f04aa35ebeb91948201d5ec28aaface5f30a31d0daf8335c0ea8bb0` | `2653a74716c12e018eae93542748555319fabdad81f1ae54d990d24f63cbd4da` | modified |
| `p8_gdn340m_wp0_geometry.py` | `beb16d3f8f50060ba0c48c61f310c9909e91ca32c0d5659ecb8578a8d143110d` | `20be0ae50bf8a7a98f6837d7262e72a16ebba6028e725a4f5fcdb6ae0e3b9088` | modified |

The uncommitted diffs target this audit's M1/M2/L4 directly:

- `p8_gdn340m_canonical_prefill.py` adds `"logits_finite": bool(torch.isfinite(logits1).all().item())` and includes it in `all_finite` (live-worktree lines 207/218-219). This is the M1 fix, but it is **not** in the v2 artifact or manifest.
- `p8_gdn340m_oracle_parity.py` adds a `state_parity` block with per-layer S/conv `rel_l2` and includes `state_max/conv_max <= 1e-2` in `pass`, and changes FLA `attn_mode` from `chunk` to `fused_recurrent`. This is the M2 fix, not audited/re-run.
- `p8_gdn340m_wp0_geometry.py` reads `config.json` directly for `use_short_conv`/`tie_word_embeddings`; this is the L4-style config-source fix.

Consequences:

- At the v2 snapshot: 10/10 worktree manifest entries matched; at audit close: **7/10** (the three scripts fail); LF blob: 3/10 (M4).
- The v2 provenance's 3 script hashes match the committed v2 blobs but not the live worktree scripts.
- The uncommitted revision may close M1/M2/L4 once committed and re-run, but **no new artifact/manifest exists**; do not cite it as evidence yet. A new artifact must be generated with the final script and pinned in a new manifest.

---

## 4. Findings

### HIGH

**H1 — v1 manifest/provenance/protocol path is stale but still presented as current.**

- v1 manifest `phase_iii_gdn340m_wp01_manifest.json` has `n_entries=6`, `status:current` for the v1 WP1 artifact `012830` (`:14-17`), script `3db2601c…` (`:35-37`), protocol `fc3fbc…` (`:21-23`).
- At the v2 snapshot the script is `bdec8f52…` (live worktree `1d440886…`, §3.14); the current protocol is `3e974a92…`; the current WP1 artifact is `014428`. The v1 manifest's WP1/script/protocol pins no longer match the tree.
- Protocol §4 `PHASE_III_GDN340M_PROTOCOL.md:83` still names the v1 manifest path, not `_v2.json`.
- The v2 manifest does not mark v1 `superseded_by` or list it as historical.
- Consequence: a verifier following the protocol gets the stale v1 manifest and a hash failure; the v2 closure is not discoverable from the protocol's artifact list.
- Fix: add a `superseded_by` marker to v1, update protocol §4 to `_v2.json`, and/or remove v1 from `current` status. Do not delete v1; keep it as historical with an explicit pointer.

**H2 — WP2–WP4 artifacts predate the WP1 v2 closure (process, out-of-scope note).**

- WP2 arena smoke 01:36:39; WP4 full-state 01:38:52; pilot 01:41:48; v2 WP1 01:44:56; closure commit 01:46:30.
- The v1 WP1 artifact (01:28:56) had 3 arms and no logits-finite evidence; the four-arm gate was not satisfied until v2.
- Protocol §3.6 `:76` and §5 `:88,90` impose sequencing/stop rules. WP2–WP4 correctness/pilot artifacts were produced before the v2 gate.
- This audit does not re-evaluate WP2–WP4; their numbers may be valid, but they should not be treated as gated results until re-validated against the v2 four-arm canonical cache. The WP5 50-seed protocol (`ea0490d`) was frozen after this, at 01:49:45; its run should use the v2 cache.

### MEDIUM

**M1 — `all_finite` still excludes the full logits (v2 did not fix the prior v1 audit's M1).**

- Protocol `:73`: "Full logits and all 24 layer states are finite."
- v2 script `p8_gdn340m_canonical_prefill.py:212` sets `all_finite` from `S_finite`/`hist_finite` only, over canonical run1 `hashes1`; `:217` uses it in `pass`. The v2 artifact `all_finite:true` (`:2499`) therefore covers 24 S + 24 hist of run1, not `logits1`/`logits2`. The four arm copies are separately finite (`arm_initial_states.*.layer_hashes`), but they are not part of the `all_finite` computation either.
- No `logits_finite` field exists. Mitigation: all 459 weights are finite (max abs `1.8431410789489746`) and all states are finite, so logits are very likely finite, but the gate evidence is missing.
- Fix: add `logits_finite = bool(torch.isfinite(logits1).all().item())` (and run2), include it in `all_finite`/`pass`, and write a new v3 artifact.

**M2 — Oracle parity covers logits only; state/hist parity absent.**

- Oracle artifact: max positional rel-L2 `1.8317202830075985e-06`, mean `5.37451171567227e-07`, top-1 true, `pass=true` (`:178-181`). This is strong logits parity.
- The artifact records `fla.n_states=24` and `state_shapes` `[1,4,256,256]` (`:30-31`) but no state/hist values, hashes, or deltas. The plan's WP1 line `:203` requires 24 recurrent states and conv histories; the v2 protocol gate `:72` only requires logits.
- Consequence: protocol-compliant for logits, but the plan's state/hist parity is unevidenced, and the protocol was narrowed relative to the plan.
- Fix: add state/hist parity (at least hashes and max rel-L2) or explicitly amend the plan to say logits-only parity is the WP1 gate.

**M3 — Tokenizer pin conflicts with the project's existing tokenizer pins.**

- WP0 freezes `checkpoints/gdn340m/tokenizer.json`, SHA `1d5b9634c23bdd4540f633d327120e1fa4b57a2a723a56d7a92debfc4d15c061` (`gdn340m_wp0_geometry_20261209_012936.json:10-11`; `p8_gdn340m_wp0_geometry.py:57`).
- The dataset manifest pins `checkpoints/tokenizer/tokenizer.json`, SHA `8eea70c4866c4f1320ba096fc986ac82038a8374dbe135212ba7628835b4a6f1` (`dataset_manifest.json:10-20`). The E21 GDN-340M NLL gate uses the same global tokenizer (`quality_eval_g1q.py:87`; `:132` for sample generation; `g1q_nll_gate_gdn340m.json:5-6` pins the same checkpoint). `run_g1b_quality_eval.py:97` uses the checkpoint-local tokenizer, so both are in active use.
- Both are 32,000-vocab BPE but not interchangeable: 58,980 vs 61,249 merges; the same text encodes to `[1,415,2936,9060,285,1142,461,10575,754,272,17898,3914,28723]` (repo-local) vs `[1,450,4996,17354,1701,29916,432,17204,975,278,17366,11203,29889]` (global).
- WP1 uses random token IDs (`:37-166`), so its hashes are unaffected; any text-tokenized WP4/WP5 prompt would differ.
- Fix: declare the authoritative tokenizer, reconcile WP0 with `dataset_manifest.json` and the E21/G1B paths, and record the chosen SHA consistently.

**M4 — v2 manifest/protocol freeze is CRLF worktree-only; only 3/10 entries match a fresh LF checkout.**

- 10/10 raw worktree hashes/bytes match (Section 3.10), but 7/10 do not match the committed LF blob: WP0 JSON, WP1 JSON, oracle JSON, protocol, protocol sidecar, WP1 script, provenance.
- The protocol freeze sidecar records `protocol_sha256=3e974a92…` (worktree 3,730 B) and `canonical_prefill_sha256=bdec8f52…` (worktree 9,172 B). Fresh LF forms are `5af98c29…` (3,640 B) and `d2ffbc14…` (8,943 B). The sidecar itself is `7fd093ba…` (212 B) vs `d837a6f6…` (211 B) LF.
- `.gitattributes:3-4` forces `*.py`/`*.md` to LF, so a fresh checkout cannot reproduce the protocol/sidecar freeze. The v2 manifest has no `hash_mode`/`canonical_sha256`/`worktree_sha256` field (`build_phase_iii_wp01_manifest_v2.py` hashes raw bytes).
- Fix: record both canonical-LF and worktree-CRLF hashes/bytes, or normalize to LF before hashing; refreeze the protocol/sidecar with the canonical form.

**M5 — WP0 pytest log is thin.**

- 204 bytes: `20 passed in 9.12s`; SHA `6c7fed4c…`; pinned in manifest v2 `:29-30` and provenance `:24`.
- No command line, test file names, or test IDs. The protocol `:23` and plan `:197` require CPU/meta mapping tests; the log proves a pytest run passed 20 tests but not which tests or that they cover the 459/459 mapping report.
- Fix: include the command and test IDs (or a `pytest -v` log) in a new artifact.

**M6 — Protocol gate was amended after the v2 artifact/oracle run.**

- v2 artifact `17:44:54`; oracle `17:45:22`; protocol sidecar `frozen_utc=17:45:50`; closure commit `17:46:30`.
- The v2 protocol gate adds four named arms (`:71`) and FLA logits parity (`:72`); the v1 protocol (`fc3fbc…`) had only "Four arm initial state hashes are identical" and no parity requirement. The amended gate matches the v2 evidence and was frozen after the v2/oracle runs.
- Protocol line 3 still says "pre-registered before code smoke". That was true for the v1 protocol, not for the amended gate.
- Fix: add a dated amendment record with before/after protocol hashes and rationale, or increment the protocol version and state that the v2 gate is post-hoc; do not present it as pre-registered.

**M7 — Live worktree no longer matches the v2 script pins (snapshot drift; concurrent work).**

- At audit close the three WP0/WP1 scripts are modified in the worktree: prefill `bdec8f52…` → `1d440886…`; oracle `c557e645…` → `2653a747…`; WP0 `beb16d3f…` → `20be0ae5…` (§3.14).
- The v2 artifact/manifest/provenance bytes are unchanged and still match the `972b811` snapshot; current-worktree manifest verification is 7/10 (three script entries fail).
- The uncommitted diffs add `logits_finite` and state/conv parity and read `config.json`; they target M1/M2/L4 but are not committed, not pinned, and have no new artifact. They must not be cited as evidence yet.
- Fix: commit the new script revision, re-run WP0/WP1, and write a new artifact + manifest; or revert the scripts if the v2 snapshot is to remain current. Do not mix the live scripts with the v2 artifact.

### LOW

| ID | Finding | Evidence | Fix |
|---|---|---|---|
| L1 | v2 artifact schema is still `phase_iii_gdn340m_wp01_v1`, same as v1. | v2 `:2` | Bump to `wp01_v2` or add `supersedes`. |
| L2 | v2 run_id `20261209_014454` vs filename `014428` (26 s); oracle run_id `014522` vs filename `014502` (20 s). | v2 `:3`; oracle `:3` | Name files with the final run_id. |
| L3 | v2 provenance `git_head=ebbd1af` is 13 s before the closure commit; scripts were uncommitted. | `provenance_v2:4`; `git show -s 972b811` | Add `git_head_at_generation` + "scripts uncommitted, pinned by SHA". |
| L4 | v2 `config` block is hardcoded literals, not derived from `cfg`; the `geometry` block is derived and asserted. | `p8…:187-191` (config); `:133-138` (geometry) | Populate from `cfg` or remove. |
| L5 | State dtypes are not recorded; `sha_tensor` casts to float32, so the artifact cannot prove S/hist FP32. | `p8…:41-43,95-96`; v2 shapes only | Record `S_dtype`/`hist_dtype`. |
| L6 | The v2 manifest builder `build_phase_iii_wp01_manifest_v2.py` is not pinned in manifest/provenance. | `provenance_v2:15-19` | Add builder SHA/bytes. |
| L7 | WP0 `deviations` contains 6 strings, several cut mid-sentence. | WP0 `:8316-8324` | Complete or shorten. |
| L8 | v1 WP1 artifact `012830` is still tracked and not marked superseded in v2. | v2 manifest entries; v1 manifest `:14-17` | Add `superseded_by` pointer (part of H1). |

---

## 5. Conditions / recommendations

**Blocking for a WP1 PASS sign**

1. **C1 (M1)** — Record `logits_finite` for run1 and run2, include it in `all_finite`/`pass`, and write a new v3 artifact. The uncommitted prefill revision adds `logits_finite` (live-worktree line 207) but is not committed/re-run; do not treat it as evidence yet.
2. **C2 (H1)** — Mark v1 manifest/provenance/artifact as superseded and update protocol §4 to `_v2.json`; ensure a verifier following the protocol does not land on stale v1.

**Blocking for reproducibility / cross-phase claims**

3. **C3 (M4)** — Refreeze the protocol/sidecar with canonical LF hashes or record both LF and CRLF forms. A fresh LF checkout currently reproduces only 3/10 manifest entries and cannot verify the protocol freeze.
4. **C4 (M3)** — Resolve the tokenizer pin (`1d5b…` vs `8eea…`) before any text-tokenized WP4/WP5 run.
5. **C5 (M2)** — Add state/hist parity or amend the plan to logits-only parity.
6. **C6 (M6)** — Add a dated protocol amendment record; the v2 gate is not pre-registered relative to the v2 run.
7. **C7 (M5)** — Add a self-describing pytest command/log.
8. **C8 (H2)** — Re-validate WP2–WP4 against the v2 four-arm cache or mark them pre-closure; do not reuse them as gated results.
9. **C9 (M7)** — Freeze a clean snapshot: commit the script revision and generate/pin a new artifact+manifest, or revert to the v2 scripts. The current worktree is 7/10 against the v2 manifest.

**Non-blocking**: L1–L8 as time permits.

---

## 6. Overall

- **v2 WP1 data: PASS with one evidence gap.** Four named arms 4/4, 24/24 layers, determinism, checkpoint/geometry/prompt, v1→v2 canonical identity, 1713 MiB peak, 10.64 s prefill / 22.65 s total, and 10/10 worktree manifest pins at the v2 snapshot. FLA logits parity passes at `1.83e-6` max rel-L2 with 100 % top-1. The v1 three-arm gap is closed.
- **Gate: HOLD on M1.** The protocol's "full logits finite" item is still not recorded; `all_finite:true` covers states only. Do not sign WP1 as fully PASS until C1 closes.
- **Traceability: HOLD on H1/M4/M7.** The v1 manifest/protocol are stale, protocol §4 still points to v1, the v2 protocol freeze is CRLF worktree-only, and the live worktree has diverged from three v2 script pins (10/10 at snapshot, 7/10 live).
- **Process: H2.** WP2–WP4 were run before the v2 four-arm closure; treat their results as pre-closure until re-validated.
- **Verdict: CONDITIONAL.** The v2 numeric record is coherent and a substantial improvement over v1; the remaining blockers are evidence/packaging/sequencing/snapshot drift, not contradictory numbers.

---

## Appendix A — 24 layer S/hist SHA256 (v2; identical to v1)

Source: `gdn340m_canonical_prefill_20261209_014428.json:180-637`. All `S_shape=[1,4,1,256,256]`, `hist_shape=[1,3,3072]`, all finite, 24 unique S and 24 unique hist. The same list is byte-identical in all four arm entries (`:645-2497`); list digest `2e8e017d5bb6e56c9b4537f691f4c0b44a46ad6d55b6e9976a85f62ca3083953` (same as v1 `012830`).

| Layer | S SHA256 | hist SHA256 |
|---:|---|---|
| 0 | `46145d157743625bac94f5c27e977033e0e804cfe0c7b0d476e4e2043da5a7e6` | `55e7f7835209591ade9e14ea323c9da56225f96b50709d0a2eefc3aba247f928` |
| 1 | `37ef02663b6369ef341aebcf00ff5febb9fe65732a8d90c38c015216326560f2` | `3ef02465a89b56a298383405992b68c59c491bb4d8774da4735de40f90c453fa` |
| 2 | `1ff8ddbe81c1ba51008c43b8186e4a8ba763b90d05b7ca9ce88d33fbf3609e13` | `45ff95ecadc5cc60e5c84ce2a8d061592286600453910e86914d75c46bab304c` |
| 3 | `fcd4382aa49865201ad19e2b23b15a631e08de5236423c9e1987ec8cebd2c92d` | `8ca5966a67edfb7258704c7f6e2553978f0064a1f002da499745e1999163e3bf` |
| 4 | `1c6d522a59cf7a1b55033a29724fd878ca2b7f0dd09d74e2e6eb415d873fb1e2` | `a1e8acca85be9f7a30b67e15133a8230ca3731c6bb8e965bf4c61f0f99e02281` |
| 5 | `58ae290ba83afa89759d87796d9f4c8184511156a853bd7965418ace7f8d7b40` | `63d53031b5ac81d894cd2341583b47c6525861c213ed605f9dd3a103938f9862` |
| 6 | `01d2286479f40dda4e5c432ecee7ec6746c51a296ce766d148eb42d908944109` | `2cd2cb0bd72eff73726b067394b0c55d110ed77da43f94ba0aab055fd523c7b3` |
| 7 | `2373e3b134457d26a75a884891efbe453a840686e0bcdabd8d12203acc475d0d` | `15ad1dae05ba146c0b51db29148eec2b0d69c519ec27a2b25d82d3fc4c19c049` |
| 8 | `1e16eed0c005e009a8395a7d246b5d6df154fb8250eff4f128ee7890387447d7` | `5c85158a785b92a5a64b4a800c5c3375f164576cf7b8986637b54e5ad0a63724` |
| 9 | `8f8aa4cb53992d468c38a3678e04006e11b3f3da900e82a07e4a1b00010f0265` | `e39f5ca7a0962953d581bc0ba62751f8cd1957e5b01b69933236ab11202448b7` |
| 10 | `6988615826d285faf5ca057a26d36f113fbfc19388d531ae66750c60a794fbf5` | `1f135a30cd42d7a594e99a5299439e2ad83cb85bc17354ebe23576f45963fb9e` |
| 11 | `c7b0d27d9a17e557c93049ee4fc8ac3058f4fded5708cd1c96465ba67b239add` | `e0c3f410dc74e682557af494e3634c683eaa7e03c2c51904ad79f32a6591ffc5` |
| 12 | `bb237316698777f857bb60347886d4028d62d7fe422198e54eee28c189ac2780` | `85cf1e53a06e8782b7d8b4c31a5b1c99ad7ffeab7eb87e292b424a6a9dfa9937` |
| 13 | `942fe8c86775780f3615c206e879e8bc7dcd13aa2bff20cdefef9bec24002662` | `c55dd29fd1f4ec18617ceb1c13e452729b24b7a7b88d66ad1325deef2d5b9ff0` |
| 14 | `74a4af51fdc233cb115e10003115ae007d5804ba4dfc7176cd96aa261073d2c8` | `41d0d89edaefe5455924764c445c602ca595bcf81c3d54cfd55d997d82a0f247` |
| 15 | `758b7b1e675f54023ec2ae94eaa5d5cdb7f93fabcd4f965c4be89b5f1834be10` | `07f56617a108c13960e5cc92f3594ee317cc4aec6c5bd09dfa0f921ed04091b8` |
| 16 | `4bfe28bfa0d9a733d7f3ffcac288576b624a8db31570ebf3950b66a5eba71707` | `2023e083b20011f408cb54d74af4e36162373d1919c0fa92ac14e31756f3ca5d` |
| 17 | `999375e35ebf21cc1c9eae5dd4d001681b6f848ae607036d14d0630be564ec9c` | `4b6ce21d2679be357b56dec300671bc65442da3c216a3b9742bf0dfe101c33ad` |
| 18 | `ba4dc006880b6709ed5cd765c3093b2ce2e365b2cc203402ed60253aa92c883f` | `05089a0489cd5001804368ed46613fb3b98b4d63e80f007c28e28c2213cbaa91` |
| 19 | `47442eb42b5f72d8b8d1188f1c283189cb56570cadd9dcec6dd2b3f4bcd9d8f9` | `07f0a2c22232c984340c79d9f59dfad344f4e6234326adaa5d40249e7eaec821` |
| 20 | `fb30b5ace60244d64da388016fedc001d95d7afb2039a6747f99a20115ccdd2a` | `29879e89a2edd2679f7eb8944f38f6e7b0145cef5adf5e73994afaf5275ff8b9` |
| 21 | `5a4fd148340453efd9418b9ab2029ee21c2fcfd7a5dd22fd3aabbddfac53c027` | `f1131f5f790e65fa6ad2d4e975878c1b2a1bfd837e23d36a53e8e352bf1ec3bf` |
| 22 | `53d3aaa5abff85bf499b7597605ff3127fdf5890b846a1d2f0d6ded57e868a9e` | `25be7af21fe46d65b2d7d50c8cd41a23357bffac477a0b5308a624157759176f` |
| 23 | `7933d3d8cb55a7019b2ec773f6963acc797fe3a254f39a33a7eed892739abf9f` | `7154fa8547b7591cee474679716c394a1537ba69aa5d4a005712c615eee9ffdd` |

---

## Appendix B — Reproduction commands

```powershell
# File hashes (v2 manifest 10/10 worktree)
Get-FileHash -Algorithm SHA256 <path>   # compare to manifest_v2.json:8,15,22,29,36,43,50,57,64,71

# Checkpoint SHA/bytes
Get-FileHash -Algorithm SHA256 triadic-gdn-inference\checkpoints\gdn340m\model.safetensors
(Get-Item triadic-gdn-inference\checkpoints\gdn340m\model.safetensors).Length

# v1.9 immutability
git diff --name-status ba7ef977..HEAD

# Prompt hash (int64 LE)
python -c "import json,hashlib,numpy as np; d=json.load(open('triadic-gdn-inference/results/phase_iii/gdn340m_canonical_prefill_20261209_014428.json',encoding='utf-8')); print(hashlib.sha256(np.array(d['prompt']['token_ids'],dtype=np.int64).tobytes()).hexdigest())"

# Manifest LF-blob comparison
python -c "import hashlib,subprocess,json; m=json.load(open('triadic-gdn-inference/results/manifests/phase_iii_gdn340m_wp01_manifest_v2.json')); [print(e['path'], hashlib.sha256(subprocess.check_output(['git','cat-file','blob','HEAD:'+e['path']])).hexdigest()==e['sha256']) for e in m['entries']]"
```

No GPU benchmark was rerun; all checks are from stored JSON, raw checkpoint bytes, Git blobs, and static code reading. The full 1.6 GB checkpoint was read once for SHA256 and once for the finite/shape scan.
