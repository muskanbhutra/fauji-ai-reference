"""
STEP 5 - Pretraining data. Turns data/usaf/clean/*.json into
    data/usaf/pretrain.jsonl       (training)
    data/usaf/pretrain_val.jsonl   (held out, ~4%, to measure loss on unseen text)

One line = one chunk of ~800 tokens (your training MAX_LEN is 1024):
    {"text": "AFI 10-401, Operations Planning. Chapter 2—Planning Process.\n\n2.1. General. ...",
     "source": "usaf", "doc_id": "afi10-401", "prefix": "afi", "family": "directive",
     "chapter": "...", "n_tokens": 781}

How chunks are made:
  - whole paragraphs are packed in reading order until the next one would
    exceed --max-tokens; a chunk never crosses a chapter boundary
  - section headings are kept inline, so the model sees the structure
  - every chunk starts with a context line (publication, title, chapter), so
    the model learns WHICH publication a rule comes from
  - a single paragraph longer than the limit is split at sentence boundaries
  - tables are included as clean row-by-row text ("Columns: A | B" then
    "A: x; B: y" per row); --no-tables leaves them out
  - tokens are counted with the real Qwen tokenizer when transformers is
    installed; otherwise approximated (words x 1.4) and flagged in the output

Documents with duplicate_of set, exclude=yes, or a release_flag in the
manifest are skipped. After checking a flagged document by hand, set its
exclude column to "no" to include it.

Run:
    python scripts/usaf/05_build_pretrain.py --pilot
    python scripts/usaf/05_build_pretrain.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re

from common import CLEAN, USAF, selected_docs, write_jsonl


def get_counter(name):
    if name:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(name)
            return (lambda s: len(tok(s, add_special_tokens=False)["input_ids"])), True
        except Exception as e:
            print(f"[tokenizer] could not load {name} ({e}); using word-count approximation")
    return (lambda s: int(len(s.split()) * 1.4) + 1), False


def split_long(text, count, limit):
    """Split an over-long paragraph/table: at row breaks, then sentence ends,
    then (last resort) every N words, so no piece exceeds the limit."""
    pieces = []
    for part in text.split("\n"):
        if count(part) <= limit:
            pieces.append(part)
            continue
        for s in re.split(r"(?<=[.;:!?])\s+(?=[A-Z0-9(])", part):
            if count(s) <= limit:
                pieces.append(s)
            else:
                words, n = s.split(), max(20, int(limit / 1.6))
                pieces += [" ".join(words[k:k + n]) for k in range(0, len(words), n)]
    out, cur = [], ""
    for s in pieces:
        sep = "\n" if "\n" in text else " "
        cand = (cur + sep + s) if cur else s
        if cur and count(cand) > limit:
            out.append(cur)
            cur = s
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def doc_chunks(d, count, max_tok, min_tok, include_tables):
    head_bits = [d["pub_id"]]
    if d.get("title"):
        head_bits.append(d["title"])
    base_head = ", ".join(head_bits)
    if d.get("parent_pub"):
        base_head += f" (changes {d['parent_pub']})"

    chunks = []
    # group sections by chapter, in order
    groups, cur_ch = [], None
    for s in d["sections"]:
        if not groups or s["chapter"] != cur_ch:
            groups.append((s["chapter"], []))
            cur_ch = s["chapter"]
        groups[-1][1].append(s)

    for chapter, secs in groups:
        header = base_head + (f". {chapter}." if chapter else ".")
        htok = count(header) + 2
        budget = max_tok - htok
        units = []                                   # (text) pieces in order
        for s in secs:
            first = True
            for p in s["paras"]:
                if p["kind"] == "table" and not include_tables:
                    continue
                txt = p["text"]
                if first and s["heading"] and not txt.startswith(s["heading"].rstrip(".")):
                    units.append(s["heading"])
                first = False
                if count(txt) > budget:
                    units.extend(split_long(txt, count, budget))
                else:
                    units.append(txt)
        buf, btok = [], 0
        for u in units:
            ut = count(u) + 1
            if buf and btok + ut > budget:
                chunks.append((chapter, header, buf))
                buf, btok = [], 0
            buf.append(u)
            btok += ut
        if buf:
            chunks.append((chapter, header, buf))

    out = []
    for chapter, header, buf in chunks:
        text = header + "\n\n" + "\n\n".join(buf)
        n = count(text)
        if n < min_tok:
            # merge a tiny tail into the previous chunk of the same chapter if it fits
            if out and out[-1]["chapter"] == chapter and out[-1]["n_tokens"] + n <= max_tok:
                out[-1]["text"] += "\n\n" + "\n\n".join(buf)
                out[-1]["n_tokens"] = count(out[-1]["text"])
            continue
        out.append({"text": text, "source": "usaf", "doc_id": d["doc_id"], "pub_id": d["pub_id"],
                    "prefix": d["prefix"], "family": d["family"], "chapter": chapter, "n_tokens": n})
    return out


def is_val(rec, frac):
    h = int(hashlib.md5(rec["text"].encode()).hexdigest()[:8], 16)
    return (h % 10000) < frac * 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no-tokenizer", action="store_true", help="use the word-count approximation")
    ap.add_argument("--no-tables", action="store_true", help="leave tables out")
    ap.add_argument("--val-frac", type=float, default=0.04)
    args = ap.parse_args()

    count, exact = get_counter(None if args.no_tokenizer else args.tokenizer)
    train, val, skipped = [], [], []
    per_prefix = {}
    for r in selected_docs(args):
        if r["release_flag"] and r.get("exclude", "").lower() != "no":
            skipped.append((r["doc_id"], "release_flag - check, then set exclude=no"))
            continue
        p = CLEAN / f"{r['doc_id']}.json"
        if not p.exists():
            skipped.append((r["doc_id"], "not cleaned"))
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "error" in d:
            skipped.append((r["doc_id"], d["error"]))
            continue
        for c in doc_chunks(d, count, args.max_tokens, args.min_tokens, not args.no_tables):
            c["tokens_exact"] = exact
            (val if is_val(c, args.val_frac) else train).append(c)
            pp = per_prefix.setdefault(c["prefix"], [0, 0])
            pp[0] += 1
            pp[1] += c["n_tokens"]

    n1 = write_jsonl(USAF / "pretrain.jsonl", train)
    n2 = write_jsonl(USAF / "pretrain_val.jsonl", val)
    print(f"pretrain.jsonl: {n1} chunks   pretrain_val.jsonl: {n2} chunks   "
          f"(tokens {'exact' if exact else 'APPROXIMATE'})")
    print(f"{'prefix':<12}{'chunks':>8}{'tokens':>12}")
    for k, (c, t) in sorted(per_prefix.items(), key=lambda x: -x[1][1]):
        print(f"{k:<12}{c:>8}{t:>12,}")
    print(f"{'TOTAL':<12}{sum(v[0] for v in per_prefix.values()):>8}{sum(v[1] for v in per_prefix.values()):>12,}")
    for s in skipped:
        print(f"[skipped] {s[0]}: {s[1]}")


if __name__ == "__main__":
    main()
