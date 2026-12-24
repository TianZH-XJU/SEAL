# Fact-check report — §6 Conclusion and Limitations (`paper-new/main.tex`)

**Checker scope**: `\section{Conclusion}` (main.tex L250) through the Limitations section, ending before `\bibliography{references}` (L263).
**Mode**: read-only. No source or artifact file was modified; only this report was written.

## Build identity

| Item | Expected | Observed | Verdict |
|---|---|---|---|
| `main.pdf` pages | 10 | 10 (`main.log` L1014: "Output written on main.pdf (10 pages, 324996 bytes)") | PASS |
| `main.pdf` size | 324,996 B | 324,996 B | PASS |
| `main.pdf` SHA256 | 18A325A3FF4B3482391B677BF2BD264FC244D7480020D186A9AA290ABAE55625 | 18A325A3FF4B3482391B677BF2BD264FC244D7480020D186A9AA290ABAE55625 | PASS |

## Sources checked

- `paper-new/main.tex`: audited text L250–261; cross-checked body L33, L69, L90–96, L105, L152, L155, L161, L164, L176, L202, L230.
- `submission/artifacts/E32_GDN340M_RUNTIME_EVIDENCE.md`, `E34_KESTREL_RUNTIME_EVIDENCE.md`, `E36_REAL_REQUEST_EVIDENCE.md`.
- `EXPERIMENT_LOG.md` E33 entry (L493–513).
- `triadic-gdn-inference/results/phase_iii/`: the six `gdn340m/kestrel_real_request_L{128,512,1024}_*.json` files; `gdn340m_amortization_v2_20261209_033520.json`; `kestrel_amortization_v2_20261209_043621.json`.
- Code: `triadic-gdn-inference/scripts/p8_gdn340m_real_request.py` (warmup count, request-time definition, `tensor_ms`).

## Requested checks

| # | Item | Verdict | Note |
|---|---|---|---|
| 1 | Conclusion numbers (1.06/1.13, 2.328/2.468, 2.621 [2.594, 2.650], 2.782 [2.748, 2.817], 50/50, 5/5, two D=256 checkpoints) | **PASS** | Every value reproduces from E32 §4, E34 §5, E32 §3/E34 §4 and Table `tab:speed`/`tab:correct`. |
| 2 | Conclusion claims (eager rebinding; A0 same pool) | **PASS for the pool claim; P2-1 for the rebinding wording** | "A0 already uses the same pool" is stated at L105/L152/L176. "are created or rebound" is stronger than Methods' "may" (L92) and is uncorrected by any control (L261). |
| 3 | Limitations item list | **PASS with P2-2** | All items reproduce; the 91–99% prefill share is the eager (A2) range and is quoted without its scope. Capture and warmups check out (see Observations). |
| 4 | New result/claim in Limitations; future-work promise | **PASS** | Every number in Limitations is reused from the body; no new result; no future-work promise. |
| 5 | No E4 4.774×/Phase I 1.809× composition; no all-linear-attention or quality claim | **PASS** | Neither number appears anywhere in `main.tex`; the text says "two same-family D=256 checkpoints" and "we make no quality claim". |

---

## Findings

### P0 (fatal)

None.

### P1 (must fix)

None.

### P2 (minor / wording / precision)

**P2-1 — The Conclusion states the eager-state rebinding categorically, while Methods hedges with "may" and no control is reported.**

- Quote (L253): *"in an unmodified eager path, $S/C$ and the token tensor are created or rebound every step, so capture records stale addresses and replay cannot follow the current binding."*
- Evidence:
  - Methods L92: *"Eager decode may create new state tensors or point $S/C$ at new objects, while a graph records device pointers…"* — a possibility, not a universal.
  - The Introduction (L33) already uses the categorical form (*"are recreated or re-pointed every step"*), so the paper is internally inconsistent between Intro/Conclusion and Methods.
  - No experiment measures an unmodified eager path: all four arms use the fixed-address pool and the static token buffer (L152, L96), and L261 admits *"We do not report a failure control for naive capture"*. The claim rests on the address contract, not on an observed rebinding.
- Why it matters: the last paragraph of the paper asserts as fact the mechanism the Limitations says is not controlled. A reviewer can ask for the naive-capture observation and not find it.
- Fix: align with Methods, e.g. *"…$S/C$ and the token tensor can be created or rebound every step, so a captured graph records stale addresses…"* (or restore "may"). Do not strengthen Methods unless the observation exists.

**P2-2 — The 91–99% prefill share is the eager (A2) number; the Limitations drops the scope.**

- Quote (L257): *"The stepwise FP32 prefill still occupies 91--99\% of request latency at N=16, so the decode ratios are not end-to-end request or serving-throughput gains…"*
- Evidence:
  - The body scopes the same range (L230): *"Prefill is 91--99\% of request time at N=16 and 55--91\% at N=128 for the eager (A2) request; the graph request leaves 76--96\% at N=128."*
  - Recomputed from the six real-request JSONs (`prefill_ms / request_ms`): eager at N=16 is 90.7–98.8% (rounds to 91–99); **graph at N=16 is 96.0–99.5%** (L=1024 exceeds the quoted 99% upper bound); eager at N=128 is 55.1–91.1%; graph at N=128 is 76.3–96.3%.
  - The request range 1.007–1.386× is exact (min GDN L=1024 N=16 1.0073; max GDN L=128 N=128 1.3865).
- Why it matters: the number is correct for A2 but not a general statement about the runtime's request; the graph arm's N=16 share is higher, not lower.
- Fix: restore the scope, e.g. *"…occupies 91--99\% of the eager (A2) request latency at N=16 (96--99.5\% for the graph request)…"*.

### Observations (no action required)

- **Capture cost.** L261's *"graph capture (about 20--25 ms)"* matches the request study's pure capture: the six `*_real_request_L*.json` files record 20.77–24.54 ms. The WP6 `*_amortization_v2_*.json` files contain 18.2–29.4 ms (GDN), but their own note says capture there includes graph warmup, so the two are not the same quantity. If the sentence is meant to cover all runs, say "18–29 ms across amortization runs"; as written it is accurate for the request study.
- **Two warmups per side.** Confirmed in `p8_gdn340m_real_request.py` L125–126 (`run_seq(..., 2, ...)` for eager and graph).
- **One English Markdown source.** `PAPER_DRAFT.md` (text SHA256 `dcc3acac…`), as recorded in every request JSON; "Markdown source" and the body's "project draft" are the same file.
- **n=1/cell, no prompt-level CI.** One timed row per L×N per checkpoint; no CI is computed anywhere in the request study.
- **50-seed CI covers the random-token distribution.** Confirmatory inputs are 128 tokens sampled uniformly from the vocabulary (L128), so the Limitations statement is exact.
- **Full-state steps 1/2/4/8/16.** Matches the gate protocol and E32 §3/E34 §4.

### Red-line check

- No composition with E4 4.774× or Phase I 1.809× (neither appears in `main.tex`).
- Both Phase III totals are reported separately; no pooling.
- No "all linear-attention models" claim ("two same-family D=256 checkpoints").
- No quality claim ("we make no quality claim"; the Limitations states non-inferiority is not established).
- E35 amendment conditions (scope, 50/50, full-state 5/5 at 1/2/4/8/16, separate reporting, request evidence not converted to request-level speedup) are met.

---

**PASS** — no P0/P1. Two P2 wording/precision fixes (P2-1 rebinding hedge; P2-2 prefill-share scope) are recommended before submission; they do not block the section.
