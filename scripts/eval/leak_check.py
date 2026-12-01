"""
EXAM STEP 6 - check the exam did not leak into the SFT data.

For every exam item of type question/task:
  - its question must not appear in sft.jsonl / sft_val.jsonl (exact, after normalising), and
  - no SFT question or answer may share a long word sequence (8 words in a row) with
    the exam question or reference answer more than a little (overlap > 50% -> leak).
For fake items: the invented name (acronym / publication) must not appear anywhere in the SFT data.
Acronym items are KNOWN glossary pairs and are in SFT on purpose, so they are not checked.

Run:
    python scripts/eval/leak_check.py            # must end with "0 leaks"
    python scripts/eval/leak_check.py --sft data/sft_v2/sft_v2_pilot.jsonl,data/sft_v2/sft_v2_pilot_val.jsonl
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from evalcommon import EVAL, ROOT, read_jsonl, words

N = 8
COMMON = {"USAF", "NATO", "AFI", "AFMAN", "AFDP", "AFDD", "AFH", "AFPD", "AJP", "DOD", "DOD", "IAF", "USA", "UK", "US"}


def grams(ws):
    return {" ".join(ws[i:i + N]) for i in range(len(ws) - N + 1)}


def question_of(user_msg):
    """Open-book (v2) examples carry excerpts: only the part after 'Question: ' is the question."""
    if "\n---\nQuestion: " in user_msg:
        return user_msg.split("\n---\nQuestion: ", 1)[1].split("\n\nAnswer the question using the excerpts")[0]
    return user_msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", help="comma-separated SFT files (default: data/usaf/sft.jsonl + sft_val.jsonl)")
    ap.add_argument("--fix-sft", action="store_true", help="remove the leaking TRAINING examples from the --sft files "
                    "(use once models have been tested and the exam can no longer change)")
    args = ap.parse_args()
    exam_p = EVAL / "exam_v1.jsonl"
    if not exam_p.exists():
        raise SystemExit("data/eval/exam_v1.jsonl not found. Run build_exam.py --finalize first.")
    exam = read_jsonl(exam_p)
    sft = []
    paths = ([ROOT / x for x in args.sft.split(",")] if args.sft else
             [ROOT / "data" / "usaf" / n for n in ("sft.jsonl", "sft_val.jsonl")])
    for p in paths:
        if Path(p).exists():
            sft += read_jsonl(p)
    if not sft:
        raise SystemExit("No SFT data found in data/usaf/.")

    sft_q = {" ".join(words(question_of(r["messages"][1]["content"]))) for r in sft}
    index = {}                                   # 8-gram -> number of SFT records containing it
    all_text = []
    for r in sft:
        t = question_of(r["messages"][1]["content"]) + " " + r["messages"][2]["content"]
        all_text.append(t.lower())
        for g in grams(words(t)):
            index[g] = index.get(g, 0) + 1
    blob = "\n".join(all_text)

    leaks = []
    for e in exam:
        if e["type"] in ("question", "task"):
            q = " ".join(words(e["question"]))
            if q in sft_q:
                leaks.append((e["id"], "question appears word-for-word in SFT"))
                continue
            for part in ("question", "reference"):
                g = grams(words(e[part]))
                if len(g) >= 3:
                    hit = sum(1 for x in g if x in index) / len(g)
                    if hit > 0.5:
                        leaks.append((e["id"], f"{part}: {hit:.0%} of its 8-word sequences are in SFT"))
        elif e["type"] == "fake":
            q = e["question"]
            names = re.findall(r"\b[A-Z]{2,6}[ -]?\d+(?:[-.]\d+)+\b", q)          # publication numbers
            rest = re.sub(r"\b[A-Z]{2,6}[ -]?\d+(?:[-.]\d+)+\b", " ", q)
            caps = [w.strip("-/&") for w in re.findall(r"\b[A-Z][A-Z0-9&/-]{2,}\b", rest)]   # "USAF-led" -> "USAF"
            names += [w for w in caps if len(w) >= 3 and w not in COMMON]
            for n in names:
                if re.search(r"\b" + re.escape(n.lower()) + r"\b", blob):
                    leaks.append((e["id"], f"fake name '{n}' appears in the SFT data"))

    for i, why in leaks:
        print(f"LEAK {i}: {why}")
    print(f"\n{len(exam)} exam items checked against {len(sft)} SFT records: {len(leaks)} leaks")
    if leaks and args.fix_sft and args.sft:
        import json
        leaked = {i for i, _ in leaks}
        bad = [grams(words(e["question"])) | grams(words(e["reference"])) for e in exam if e["id"] in leaked]
        names = [w for e in exam if e["id"] in leaked and e["type"] == "fake"
                 for w in re.findall(r"\b[A-Z][A-Z0-9&/-]{2,}\b", e["question"]) if w not in COMMON]

        def leaks_into(r):
            t = question_of(r["messages"][1]["content"]) + " " + r["messages"][2]["content"]
            g = grams(words(t))
            return any(b and len(b & g) / len(b) > 0.25 for b in bad) or any(n.lower() in t.lower() for n in names)
        for p in paths:
            recs = read_jsonl(p)
            keep = [r for r in recs if not leaks_into(r)]
            with open(p, "w", encoding="utf-8") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {Path(p).name}: removed {len(recs) - len(keep)} leaking training examples")
        print("Re-run the same command without --fix-sft: it should now report 0 leaks.")
    elif leaks and args.sft:
        print("Fix: re-run with --fix-sft to remove the leaking TRAINING examples (the exam stays frozen).")
    elif leaks:
        print("Fix: drop these items in exam_review.csv and re-run build_exam.py --finalize --force "
              "(allowed only before any model has been tested).")
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    main()
