"""
USI STEP 4 - add the USI chunks to the document library (search + training), WITHOUT touching existing chunks.

  1. Backs up data/pretrain_all.jsonl, data/pretrain_all_val.jsonl, data/eval/holdout_chunks.txt and
     data/usaf/orgs.csv once (*.bak_before_usi).
  2. APPENDS data/usi/pretrain.jsonl -> data/pretrain_all.jsonl and data/usi/pretrain_val.jsonl ->
     data/pretrain_all_val.jsonl. Old chunks are never rewritten, so the hold-out list and exam_v1 stay valid.
     Chunks already in the library are skipped, so running it twice is safe.
  3. Adds every USI document to data/usaf/orgs.csv as "USI of India" (source group: indian).
  4. Puts 5% of the new training chunks in the hold-out (data/eval/holdout_chunks.txt). They stay in the
     search library; they are only kept out of fine-tuning answers, so they can be used for Indian test questions.

    python scripts/usi/04_add_to_library.py --dry-run     # show what would be added
    python scripts/usi/04_add_to_library.py
"""
from __future__ import annotations

import argparse
import csv
import shutil

from common_usi import ROOT, USI, md5, read_jsonl

LIB = ROOT / "data" / "pretrain_all.jsonl"
LIB_VAL = ROOT / "data" / "pretrain_all_val.jsonl"
HOLDOUT = ROOT / "data" / "eval" / "holdout_chunks.txt"
ORGS = ROOT / "data" / "usaf" / "orgs.csv"
ORG_NAME = "USI of India"
HOLDOUT_PCT = 5


def ensure_newline(p):
    """Appending to a file whose last line has no newline would glue two records together."""
    if p.exists() and p.stat().st_size > 0:
        with p.open("rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                with p.open("a", encoding="utf-8") as g:
                    g.write("\n")


def backup(p):
    b = p.with_name(p.name + ".bak_before_usi")
    if p.exists() and not b.exists():
        shutil.copy2(p, b)
        print(f"backup: {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    new_train = read_jsonl(USI / "pretrain.jsonl")
    new_val = read_jsonl(USI / "pretrain_val.jsonl") if (USI / "pretrain_val.jsonl").exists() else []
    have = set()
    for f in (LIB, LIB_VAL):
        if f.exists():
            have |= {md5(r["text"]) for r in read_jsonl(f)}
    add_train = [r for r in new_train if md5(r["text"]) not in have]
    add_val = [r for r in new_val if md5(r["text"]) not in have]
    hold = [r for r in add_train if int(md5(r["text"])[:8], 16) % 100 < HOLDOUT_PCT]
    docs = sorted({r["doc_id"] for r in add_train + add_val})
    print(f"to add: {len(add_train)} training chunks, {len(add_val)} validation chunks, from {len(docs)} documents; "
          f"{len(hold)} of them go to the hold-out; "
          f"{len(new_train) + len(new_val) - len(add_train) - len(add_val)} already in the library")
    if args.dry_run or not (add_train or add_val):
        return

    for p in (LIB, LIB_VAL, HOLDOUT, ORGS):
        backup(p)
        ensure_newline(p)
    import json
    with LIB.open("a", encoding="utf-8") as f:
        for r in add_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with LIB_VAL.open("a", encoding="utf-8") as f:
        for r in add_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
    with HOLDOUT.open("a", encoding="utf-8") as f:
        for r in hold:
            f.write(f"{md5(r['text'])}\t{r['doc_id']}\tusi\n")

    known = set()
    fields = ["doc_id", "org"]
    if ORGS.exists():
        with ORGS.open(newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            fields = rd.fieldnames or fields
            known = {row["doc_id"] for row in rd}
    new_orgs = [d for d in docs if d not in known]
    write_header = not ORGS.exists()
    with ORGS.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for d in new_orgs:
            w.writerow({"doc_id": d, "org": ORG_NAME})
    print(f"added {len(add_train)} + {len(add_val)} chunks to the library, {len(hold)} to the hold-out, "
          f"{len(new_orgs)} documents to orgs.csv")
    print("Restart the chatbot server so search loads the bigger library.")


if __name__ == "__main__":
    main()
