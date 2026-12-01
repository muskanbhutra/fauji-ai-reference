"""
Paragraph-quality audit over data/usaf/clean/*.json. Flags the typical
mistakes of PDF paragraph rebuilding, so you can find them in ALL documents
instead of reading every file:

  split       a paragraph that starts in lower case (a sentence cut in two)
  bad_head    a "heading" that looks like a piece of a sentence
  glued       several bullets / numbered items stuck in one paragraph
  long        a paragraph over 2,500 characters (usually missed breaks)

Run:
    python scripts/usaf/audit_paragraphs.py            # summary per document
    python scripts/usaf/audit_paragraphs.py --show 5   # + 5 examples per problem
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

from common import CLEAN

STOP = {"and", "or", "the", "of", "to", "in", "for", "with", "a", "an", "by", "on", "that", "which", "as", "at"}


def audit(d):
    issues = defaultdict(list)
    for s in d["sections"]:
        for h in s["heading"].split(" — "):        # joined headings: check each part
            if h and not re.match(r"^[A-Z]?\d", h):
                last = h.rstrip(".").split()[-1].lower() if h.split() else ""
                if h[:1].islower() or last in STOP or len(h.split()) > 14:
                    issues["bad_head"].append(h)
        for p in s["paras"]:
            t = p["text"]
            if p["kind"] == "table":
                continue
            if t[:1].islower() and not re.match(r"^([a-z]\.|o)\s", t):
                issues["split"].append(t[:160])
            if t.count("•") >= 3 or len(re.findall(r"\s\d{1,2}\.\d{1,2}(\.\d{1,2})*\.\s+[A-Z]", t)) >= 3:
                issues["glued"].append(t[:160])
            if len(t) > 2500:
                issues["long"].append(t[:160])
    n = sum(len(s["paras"]) for s in d["sections"])
    return n, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    kinds = ["split", "bad_head", "glued", "long"]
    print(f"{'document':<24}{'paras':>7}" + "".join(f"{k:>10}" for k in kinds))
    tot = defaultdict(int)
    for p in sorted(CLEAN.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "error" in d:
            continue
        n, iss = audit(d)
        for k in kinds:
            tot[k] += len(iss[k])
        print(f"{d['doc_id']:<24}{n:>7}" + "".join(f"{len(iss[k]):>10}" for k in kinds))
        if args.show:
            for k in kinds:
                for ex in iss[k][: args.show]:
                    print(f"      [{k}] {ex}")
    print(f"{'TOTAL':<24}{'':>7}" + "".join(f"{tot[k]:>10}" for k in kinds))


if __name__ == "__main__":
    main()
