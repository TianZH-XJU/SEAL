# ACL 100-Paper Writing Corpus

This folder contains the evidence for the 100-paper writing/style study used to revise the StateArena paper.

## Composition

| Venue | Long papers |
|---|---:|
| ACL 2025 | 25 |
| EMNLP 2025 | 25 |
| NAACL 2025 | 25 |
| EACL 2024 | 25 |
| **Total** | **100** |

- `items.json`: 100 paper IDs, venues, titles, URLs.
- `corpus.json`: 100 records with abstract + first 3 pages of PDF text.
- `pdfs/`: 100 downloaded PDFs (ACL Anthology).
- `texts/`: extracted first-3-page text for each paper.
- `analysis.json`: aggregate writing statistics (abstract length, sentence count, gap/method/result markers, move order, section presence).
- `exemplars.txt`: close-reading excerpts for EcomScriptBench, CheckEval, PEARL, GloCOM, HARP.
- `efficiency_exemplars.txt`: close-reading excerpts for zFLoRA, Cross-MoE, Diversity Explains Inference Scaling Laws.

The summary and actionable templates are in `../ACL_100_WRITING_STYLE.md`.

## Reproduce

```bash
python research/acl100/analyze.py
```

Note: PDFs and extracted text are for internal writing analysis only; do not redistribute.
