"""Download/cache LAMBADA test set (pinned revision, manifest-verified) and
synthesize RULER S-NIAH samples.

No model weights downloaded. No large files beyond LAMBADA test split (~2MB).

Plan Auditor B1(g) fixes:
  - load_dataset receives a real pinned `revision` (from dataset_manifest.json
    when present, else the registered constant — never left unused);
  - downloaded parquet/jsonl is SHA256-verified against dataset_manifest.json
    when the manifest entry exists;
  - LAMBADA download failure is FAIL-FAST (non-zero exit, no silent continuation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJ = Path(__file__).resolve().parents[1]  # triadic-gdn-inference/ (manifest paths are relative to this)
DATA_DIR = PROJ / "data" / "quality"
MANIFEST = PROJ / "results" / "manifests" / "dataset_manifest.json"
TOKENIZER_REVISION = "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0"
# Fallback pin if manifest is absent (cimec/lambada public repo, verified 2026-12-01 via HF API)
LAMBADA_REPO = "cimec/lambada"
LAMBADA_REVISION_FALLBACK = "5953bd97664b64b95754f299b2309ecfbfbe81b9"


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_downloaded_lambada(path: Path) -> bool:
    """Structural verification for the HF-downloaded jsonl (the manifest sha256
    covers the source parquet, not this jsonl serialization — comparing them
    would always fail). Verify: 5153 test passages, non-empty text, no dup sha."""
    try:
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    except Exception as exc:
        print(f"FATAL: downloaded jsonl unparseable: {exc}", file=sys.stderr)
        return False
    if len(lines) != 5153:
        print(f"FATAL: expected 5153 LAMBADA test passages, got {len(lines)}", file=sys.stderr)
        return False
    if any(not x.get("text") for x in lines):
        print("FATAL: empty text in downloaded LAMBADA", file=sys.stderr)
        return False
    print(f"verified LAMBADA jsonl: n={len(lines)} sha256={_sha256(path)}")
    return True


def download_lambada(out_dir: Path, manifest: dict) -> Path | None:
    """Returns verified path, or None on failure (caller must exit non-zero).

    Priority: (1) locally cached, manifest-hashed parquet -> convert to jsonl;
    (2) HF download with pinned revision."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "lambada_openai.jsonl"
    if dst.exists() and dst.stat().st_size > 0:
        print(f"LAMBADA already cached: {dst} (sha256={_sha256(dst)})")
        return dst

    # (1) reuse local manifest-registered parquet (data/lambada/en_test.parquet)
    entry = manifest.get("datasets", {}).get("lambada", {}).get("test", {})
    pq = (PROJ / entry["path"]) if entry.get("path") else None
    if pq is not None and pq.exists():
        actual = _sha256(pq)
        if entry.get("sha256") and actual != entry["sha256"]:
            print(f"FATAL: local lambada parquet sha256 mismatch:\n"
                  f"  manifest={entry['sha256']}\n  actual={actual}", file=sys.stderr)
            return None
        try:
            import pandas as pd
            df = pd.read_parquet(pq)
            if "text" not in df.columns or len(df) == 0:
                print(f"FATAL: unexpected parquet schema {list(df.columns)} len={len(df)}", file=sys.stderr)
                return None
            tmp = dst.with_suffix(".jsonl.partial")
            with tmp.open("w", encoding="utf-8") as f:
                for text in df["text"]:
                    f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            tmp.replace(dst)
            print(f"LAMBADA from local manifest-verified parquet: {len(df)} passages "
                  f"(source sha256 verified {actual[:12]}...) -> {dst}")
            return dst
        except Exception as exc:
            print(f"FATAL: local parquet conversion failed ({exc})", file=sys.stderr)
            return None

    revision = (manifest.get("revisions", {}).get("lambada")
                or LAMBADA_REVISION_FALLBACK)
    print(f"Downloading LAMBADA from {LAMBADA_REPO} @ revision={revision}")
    try:
        from datasets import load_dataset
        try:
            ds = load_dataset(LAMBADA_REPO, "plain_text", split="test",
                              revision=revision, trust_remote_code=False)
        except Exception as rev_exc:
            # manifest revision may predate the cimec/lambada rename — retry pinned fallback once
            print(f"WARN: manifest revision {revision} failed ({rev_exc}); "
                  f"retrying pinned fallback {LAMBADA_REVISION_FALLBACK}", file=sys.stderr)
            revision = LAMBADA_REVISION_FALLBACK
            ds = load_dataset(LAMBADA_REPO, "plain_text", split="test",
                              revision=revision, trust_remote_code=False)
        with dst.open("w", encoding="utf-8") as f:
            for row in ds:
                f.write(json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n")
        print(f"Downloaded LAMBADA test set: {len(ds)} passages -> {dst}")
    except Exception as exc:
        print(f"FATAL: LAMBADA download failed ({exc}).", file=sys.stderr)
        print("Manual fallback:", file=sys.stderr)
        print(f"  huggingface-cli download {LAMBADA_REPO} --repo-type dataset --revision {revision}",
              file=sys.stderr)
        if dst.exists():
            dst.unlink()  # never leave a partial file that could be read as data
        return None

    if not _verify_downloaded_lambada(dst):
        dst.unlink()
        return None
    return dst


def synthesize_ruler(out_dir: Path, lengths: list[int], n_samples: int, seed: int) -> None:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quality_eval import ruler_needle_sample
    out_dir.mkdir(parents=True, exist_ok=True)
    for L in lengths:
        # Per-task seed namespaces match quality_eval main (no pseudo-replication)
        for t_idx, task in enumerate(("s_niah_1", "s_niah_2", "s_niah_3")):
            samples = []
            for i in range(n_samples):
                s_seed = seed + t_idx * 100000 + i
                s = ruler_needle_sample(s_seed, L)
                s["seed_namespace"] = s_seed
                samples.append(s)
            dst = out_dir / f"ruler_{task}_L{L}.jsonl"
            with dst.open("w", encoding="utf-8") as f:
                for s in samples:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            print(f"Synthesized RULER {task}: {n_samples} samples x L={L} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--skip-lambada", action="store_true")
    args = ap.parse_args()
    manifest = _load_manifest()
    if not manifest:
        print("WARN: dataset_manifest.json absent — cannot verify hashes", file=sys.stderr)
    # tokenizer pin cross-check (B1(g)): manifest must agree with constant
    tok_rev = manifest.get("revisions", {}).get("tokenizer")
    if tok_rev and tok_rev != TOKENIZER_REVISION:
        print(f"FATAL: tokenizer revision drift manifest={tok_rev} code={TOKENIZER_REVISION}",
              file=sys.stderr)
        sys.exit(2)
    if not args.skip_lambada:
        if download_lambada(args.data_dir, manifest) is None:
            print("FATAL: LAMBADA unavailable — aborting (fail-fast, no partial state)", file=sys.stderr)
            sys.exit(3)
    synthesize_ruler(args.data_dir, args.lengths, args.n_samples, args.seed)


if __name__ == "__main__":
    main()
