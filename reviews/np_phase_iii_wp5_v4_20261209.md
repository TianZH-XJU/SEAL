# NP Final Sign — Phase III GDN-340M WP5 v4 (HEAD `8a2bc4d`)

**Role**: NP (planning/status) · **Date**: 2026-12-09 · **Audit pin**: `8a2bc4d` (“Phase III v4: defaults match protocol seeds; manifest refresh”)
**Mode**: read-only; no GPU rerun, no artifact/manifest edit. This report is the only write.

**Verdict**: **HOLD — NP sign withheld at `8a2bc4d`.** The v4 numbers and gate candidate are consistent, but the commit does not contain the claimed final status: its manifest pins a sidecar absent from the commit, and E32/E33 still carry the old text. This is a one-commit provenance/doc fix, not a rerun.

## 1. Verified

- **v4**: 50 seeds `20265802–20265851`; **2.848507290086187**, CI **[2.801066521301442, 2.9012468150167217]**; 50/50 correctness; 200/200 arm rows finite/pointer-stable; peak **1,658 MiB**; `pass=true`, `exit_code=0`.
- **Full-state v4**: seeds `20265902–20265906`; steps 1/2/4/8/16; **5/5**; max rel-L2 **0.0**; `exit_code=0`.
- **Gate v4b**: `SYSTEM_GATE_SUPPORTED`; health/correctness/full-state true; `n_seeds=50`; ckpt match; non-b v4 `INCONCLUSIVE`/quarantined.
- **Manifest content**: 27 entries, 11 quarantine; **26/27** canonical hashes verify at `8a2bc4d` (only the sidecar fails, §2).
- **Boundary**: WP6 exploratory; no Phase III number in `submission/paper/main.tex`; no Kestrel/cross-model claim; Direction C stopped.

## 2. Exact blockers

**B1 (HIGH, provenance) — manifest pins a sidecar that does not exist at HEAD.**  
Manifest v3 pins `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` as canonical **`44e72577…` / 610 B**; at `8a2bc4d` the committed sidecar is **`2ff7f203…` / 434 B**. This is EA v4’s B1: 26/27 entries verify. The 610-B version is an unstaged worktree edit.

**B2 (MEDIUM, status text) — `8a2bc4d` still has the old text.** E33:507 says **10 quarantined** (manifest 11); E32:38/42 say **Full-state v2 / WP5 v2**, E32:60 says **1,656 MiB**, E32:95 says **2.929×**. The fixes are not committed, so a sign “at `8a2bc4d`” would endorse bytes that do not contain the claimed status.

**B3 (MEDIUM, frozen sidecar) — the 610-B edit overwrites the frozen v4 sidecar in place.** RM F1 says do not commit that overwrite; issue a new addendum recording `8f3c22…` (frozen gate) → `ccbaf3…` (v4b gate), the frozen `INCONCLUSIVE`, and the `n_seeds` false-negative fix.

## 3. Exact fix (one commit, no rerun)

1. Restore the original 434-B `PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4.md.sha256` (`2ff7f203…`) as the freeze record.
2. Create **`PHASE_III_GDN340M_CONFIRMATORY_PROTOCOL_V4B.md.sha256`**: keep `protocol_sha256=6c411f…`, `four_arm_sha256=0805bef…`, `full_state_sha256=ddc080…` (run-time worktree hashes; `8a2bc4d` scripts differ only in default seeds), seeds and `frozen_utc`; add `gate_sha256_at_freeze=8f3c22…`, `gate_sha256_v4b=ccbaf3…`, `gate_hash_note=post-freeze condition-4 hardening; frozen v4 gate INCONCLUSIVE`.
3. In manifest v3, restore the sidecar entry to `2ff7f203…`/434 B and add the addendum as a new current entry (**28 entries**; update E32/E33 “27” → “28”), or document a replacement approved by all five roles. Rebuild provenance **on a commit that still contains the v4 scripts**; do not rebuild on `b4688cc`, which changed the pinned v4 harness/gate for v5.
4. Commit the already-correct E32/E33 label/count/peak/2.849 edits in the same commit; re-verify **28/28** (or 27/27) and 11/11 quarantine.
5. CA re-check B1 (defaults fixed at `8a2bc4d`) and re-sign; EA re-sign B1; RM confirm C8/C9/C10. Only then is the five-role v4 chain complete.

## 4. Five-role status / roadmap

- **DA v4**: PASS at `0697119` (artifacts unchanged).
- **EA v4**: withheld at `8a2bc4d` on B1.
- **CA v4**: withheld at `0697119` on stale defaults; fixed at `8a2bc4d`, re-sign pending.
- **RM v4**: SIGN for the v4 measurement and **v4b candidate**; F1/C8/C9/C10 remain.
- **NP**: HOLD (this report).

E32/E33 “five-role review pending” remains accurate. Do **not** call v4b a pre-registered or five-role-signed system gate.

**Live-HEAD note**: HEAD advanced during this audit to **`b4688cc`** (“Phase III WP5 v5: freeze fairness-fixed harness + fail-closed gate before run”); a v5 log is being written. This report is pinned to `8a2bc4d`. Because `b4688cc` changed the pinned v4 scripts/gate, the v4 manifest cannot verify at current HEAD without restoring old scripts or mis-pinning new ones. If v5 is now the confirmatory run, **mark v4 historical/candidate** rather than rebuilding its manifest; do not start Kestrel on v4. Kestrel WP7 waits for the confirmatory run’s five-role sign + a new Phase III red-line amendment.
