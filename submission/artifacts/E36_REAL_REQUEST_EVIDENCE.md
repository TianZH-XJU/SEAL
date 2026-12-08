# E36 — Real-Text Request Latency (Exploratory)

**Date**: 2026-12-09  
**Status**: exploratory; not gate-bearing; not a paper claim.  
**Scope**: batch=1, one RTX 3050 Ti Laptop 4GB, real text from `PAPER_DRAFT.md`, Kestrel/GDN-340M tokenizers, canonical stepwise FP32 prefill, 16/128 greedy decode tokens.

## 1. Why this exists

WP6 reported warm-request latency with random tokens. This E36 repeats the request measurement with **real text + tokenizer**, and separates model load, tokenizer, prefill, graph capture and decode. It answers whether the decode-only 2.6x can become a whole-request speedup.

## 2. Method

- Prompt: `PAPER_DRAFT.md`, tokenized with each checkpoint's `tokenizer.json`; truncate to L=128/512/1024 tokens.
- Prefill: canonical stepwise FP32 reference (127/511/1023 tokens), shared by both arms; one untimed warmup prefill.
- Decode: fused short-conv eager (A2) vs CUDA Graph (A3), 16 and 128 tokens; static input; 2 warmup decodes.
- Request time = tokenizer + prefill + decode. Cold = model load + capture + tokenizer + prefill + decode.
- Model load ~5.0 s; tokenizer 15–23 ms; capture 20–25 ms.

## 3. Results

**GDN-340M**

| L | Prefill | N=16 request | N=128 request | N=16 cold | N=128 cold |
|---|---|---|---|---|---|
| 128 | 4.24 s | **1.059x** | **1.386x** | 1.024x | 1.191x |
| 512 | 17.33 s | **1.017x** | **1.119x** | 1.013x | 1.092x |
| 1024 | 33.94 s | **1.007x** | **1.056x** | 1.006x | 1.049x |

**Kestrel**

| L | Prefill | N=16 request | N=128 request | N=16 cold | N=128 cold |
|---|---|---|---|---|---|
| 128 | 4.34 s | **1.058x** | **1.377x** | 1.025x | 1.198x |
| 512 | 16.90 s | **1.015x** | **1.112x** | 1.011x | 1.087x |
| 1024 | 34.12 s | **1.008x** | **1.059x** | 1.006x | 1.051x |

All generated token sequences match between eager and graph.

## 4. Interpretation

- The decode-only **2.6x is real**, but it is not a request-level speedup.
- For a 16-token response, the whole request gains only **0.7–5.9%** because 4–34 s of stepwise prefill dominates.
- For a 128-token response, the gain rises to **5.6–38.6%**, still below 2.6x because prefill remains large.
- Cold requests (model load + graph capture) gain only **0.6–19.9%**; model load (~5 s) and prefill dominate.
- To obtain a true request-level/system speedup, the next step is **prefill optimization** (validated chunk prefill / chunk-size sweep on SM86), not more decode graph work.

## 5. Artifacts

- `gdn340m_real_request_L128_20261209_052626.json`
- `gdn340m_real_request_L512_20261209_052626.json`
- `gdn340m_real_request_L1024_20261209_052933.json`
- `kestrel_real_request_L128_20261209_052626.json`
- `kestrel_real_request_L512_20261209_052626.json`
- `kestrel_real_request_L1024_20261209_052933.json`
- Script: `triadic-gdn-inference/scripts/p8_gdn340m_real_request.py`

## 6. Boundary

Exploratory only; no gate, no paper claim, no composition with E4 4.774x, GDN 2.621x, Kestrel 2.782x, or Phase I 1.809x. The stepwise prefill is a correctness-first fallback forced by the SM86 shared-memory limit; a chunk-prefill optimization would be a separate, audited experiment.
