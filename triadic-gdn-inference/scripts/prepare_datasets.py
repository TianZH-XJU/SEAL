"""Pin Llama-2 tokenizer and prepare <5GB evaluation datasets (Windows only).

Downloads pinned HF files, builds RULER/NIAH samples with a fixed seed, and
writes dataset_manifest.json with hashes, lengths and preprocessing settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "triadic-gdn-inference"
DATA = BASE / "data"
TOK = BASE / "checkpoints" / "tokenizer"

REV = {
    "tokenizer": "d02ad6cb9dd2c2296a6332199fa2fdca5938fef0",
    "wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "lambada": "900124bf3b8235c6daf21033af9948b3f07346c4",
    "pg19": "4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b",
}
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model")
SEED = 20261126


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def hf_model(path: str, rev: str, file: str, repo_type: str = "models") -> str:
    prefix = "/datasets" if repo_type == "datasets" else ""
    return f"https://huggingface.co{prefix}/{path}/resolve/{rev}/{file}"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tokenizer + small files only")
    ap.add_argument("--pg19-books", type=int, default=3)
    args = ap.parse_args()

    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": SEED, "revisions": REV,
                "tokenizer": {"source": "hf-internal-testing/llama-tokenizer",
                              "type": "Llama-2 tokenizer", "vocab_size_expected": 32000,
                              "revision": REV["tokenizer"], "files": {}},
                "datasets": {}, "preprocessing": {
                    "bos": False, "eos": "document boundary only",
                    "cross_document_concat": False,
                    "document_boundary_resets_recurrent_state": True,
                    "note": "token-id evaluations use identical sequences for all decode modes"}}

    for f in TOK_FILES:
        p = fetch(hf_model("hf-internal-testing/llama-tokenizer", REV["tokenizer"], f), TOK / f)
        manifest["tokenizer"]["files"][f] = {"path": f"checkpoints/tokenizer/{f}",
                                              "bytes": p.stat().st_size, "sha256": sha256(p)}

    from transformers import LlamaTokenizerFast
    tok = LlamaTokenizerFast(tokenizer_file=str(TOK / "tokenizer.json"))
    # Manifest declares bos=False: make the tokenizer agree before any encoding.
    tok.add_bos_token = False
    manifest["tokenizer"]["add_bos_token"] = tok.add_bos_token
    manifest["tokenizer"]["vocab_size"] = len(tok)
    if len(tok) != 32000:
        raise RuntimeError(f"tokenizer vocab {len(tok)} != 32000")
    roundtrip = tok.decode(tok.encode("The quick brown fox jumps over the lazy dog."))
    manifest["tokenizer"]["roundtrip"] = roundtrip

    w2 = DATA / "wikitext2"
    for split in ("validation", "test"):
        f = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
        p = fetch(hf_model("Salesforce/wikitext", REV["wikitext"], f, "datasets"), w2 / Path(f).name)
        manifest["datasets"].setdefault("wikitext2", {})[split] = {
            "path": f"data/wikitext2/{p.name}",
            "bytes": p.stat().st_size, "sha256": sha256(p)}
    if not args.smoke:
        w103 = DATA / "wikitext103"
        w103_files = {
            "validation": "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
            "test": "wikitext-103-raw-v1/test-00000-of-00001.parquet",
            # HF ships identical validation/test files for wikitext2 and 103;
            # one distinct train shard makes the 103 directory unambiguous.
            "train_shard_0": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        }
        for split, f in w103_files.items():
            p = fetch(hf_model("Salesforce/wikitext", REV["wikitext"], f, "datasets"),
                      w103 / (f"train_shard_0.parquet" if split == "train_shard_0" else Path(f).name))
            manifest["datasets"].setdefault("wikitext103", {})[split] = {
                "path": f"data/wikitext103/{p.name}",
                "bytes": p.stat().st_size, "sha256": sha256(p)}
        if (manifest["datasets"]["wikitext103"]["train_shard_0"]["sha256"]
                == manifest["datasets"]["wikitext2"]["validation"]["sha256"]):
            raise RuntimeError("wikitext103 train shard unexpectedly equals wikitext2 validation")
        lam = DATA / "lambada"
        p = fetch(hf_model("EleutherAI/lambada_openai", REV["lambada"], "en/test/en.parquet", "datasets"),
                  lam / "en_test.parquet")
        manifest["datasets"]["lambada"] = {"test": {
            "path": f"data/lambada/{p.name}",
            "bytes": p.stat().st_size, "sha256": sha256(p)}}
        pg = DATA / "pg19_subset"
        listing = fetch(hf_model("deepmind/pg19", REV["pg19"], "data/validation_files.txt", "datasets"),
                        pg / "validation_files.txt")
        names = [x.strip() for x in listing.read_text().splitlines() if x.strip().endswith(".txt")]
        books = []
        for name in names[:args.pg19_books]:
            # PG19 stores book text in GCS (see its pg19.py), not in the HF repo.
            p = fetch(f"https://storage.googleapis.com/deepmind-gutenberg/{name}",
                      pg / Path(name).name)
            books.append({"name": name, "path": f"data/pg19_subset/{p.name}",
                          "bytes": p.stat().st_size, "sha256": sha256(p)})
        manifest["datasets"]["pg19_subset"] = {"books": books, "selection": f"first {args.pg19_books} validation files"}

    ruler = DATA / "ruler_generated"
    ruler.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    filler = "The quick brown fox jumps over the lazy dog. "
    base_ids = tok.encode(filler)
    groups = []
    for length in (4096, 16384, 32768, 65536):
        rows = []
        for pos_name, frac in (("start", 0.1), ("middle", 0.5), ("end", 0.9)):
            for n_needle in (1, 2):
                needle = f"NEEDLE_{length}_{pos_name}_{n_needle}_7F3A"
                nid = tok.encode(needle)
                seq = (base_ids * ((length // len(base_ids)) + 2))[:length]
                at = int(length * frac)
                for k in range(n_needle):
                    off = min(length - len(nid), at + k * (len(nid) + 4))
                    seq[off:off + len(nid)] = nid
                seq = seq[:length]
                rows.append({"sample_id": f"niah_{length}_{pos_name}_{n_needle}",
                             "context_length": length, "needle_count": n_needle,
                             "position": pos_name, "answer": needle,
                             "input_ids": seq})
        p = ruler / f"niah_{length}.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        groups.append({"length": length, "samples": len(rows),
                       "path": f"data/ruler_generated/{p.name}",
                       "bytes": p.stat().st_size, "sha256": sha256(p),
                       "sample_ids": [r["sample_id"] for r in rows]})
    manifest["datasets"]["ruler_generated"] = {"groups": groups, "seed": SEED,
                                               "generator": "striped filler + deterministic needle ids"}

    total = sum(x["bytes"] for x in manifest["tokenizer"]["files"].values())
    for d in manifest["datasets"].values():
        for v in d.values():
            if isinstance(v, dict) and "bytes" in v:
                total += v["bytes"]
            elif isinstance(v, list):
                total += sum(x.get("bytes", 0) for x in v)
    manifest["total_bytes"] = total
    manifest["within_5GB"] = total < 5 * 1024**3
    if not manifest["within_5GB"]:
        raise RuntimeError(f"dataset budget exceeded: {total}")
    out = BASE / "results" / "manifests" / "dataset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"total_bytes": total, "within_5GB": manifest["within_5GB"],
                      "vocab": len(tok), "roundtrip": roundtrip,
                      "datasets": list(manifest["datasets"])}, indent=2))


if __name__ == "__main__":
    main()
