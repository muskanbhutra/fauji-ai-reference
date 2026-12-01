"""
EXAM STEP 1 - pick the chunks held out of SFT (once; never change them).

From data/pretrain_all.jsonl, picks ~5% of the chunks at random (fixed seed),
spread evenly over the sources (USAF/NATO/India PDFs, old web text, HTML docs),
skipping short chunks. These chunks stay in PRETRAINING, but 06_build_sft.py
never turns them into SFT questions; the exam asks about them instead.

Writes data/eval/holdout_chunks.txt: one line per chunk = md5(text) <TAB> doc_id <TAB> source.
06_build_sft.py reads this file automatically.

Run:
    python scripts/eval/make_holdout.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "holdout_chunks.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default=str(ROOT / "data" / "pretrain_all.jsonl"))
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--min-words", type=int, default=150, help="skip chunks shorter than this")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="overwrite an existing hold-out (normally never)")
    args = ap.parse_args()

    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} already exists. The hold-out must never change; use --force only if "
                         f"no SFT data or exam has been built from it yet.")
    groups = {}
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if len(c["text"].split()) < args.min_words:
                continue
            groups.setdefault(c.get("source", "?"), []).append(c)
    rng = random.Random(args.seed)
    picked = []
    for src in sorted(groups):
        g = groups[src]
        rng.shuffle(g)
        k = max(1, round(len(g) * args.frac))
        picked += g[:k]
        print(f"{src:<8} {len(g):6} eligible chunks -> {k} held out")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(f"{hashlib.md5(c['text'].encode()).hexdigest()}\t{c['doc_id']}\t{c.get('source', '')}\n"
                           for c in picked), encoding="utf-8")
    print(f"{len(picked)} chunks held out -> {OUT}  (keep this file; never regenerate it)")


if __name__ == "__main__":
    main()
