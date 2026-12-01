"""
USI STEP 3 - cut the cleaned USI documents into ~800-token chunks, in the same format as data/pretrain_all.jsonl.

Every chunk starts with ONE header line naming the publication, the article and its author (with the author's
designation from the bio), then the article text:
    "USI Strategic Year Book (Strategic Year Book 2024). Geopolitical Scan 2024: Strategic Implications for India.
     Major General BK Sharma, AVSM, SM** (Retd) is the Director General of USI of India."

Paragraphs are packed in reading order; a chunk never mixes two articles; an over-long paragraph is split at
sentence ends. ~4% of chunks go to the validation file (same rule as the USAF chunks).

    python scripts/usi/03_build_chunks.py

-> data/usi/pretrain.jsonl, data/usi/pretrain_val.jsonl
   {"text", "source": "usi", "doc_id", "category", "title", "url", "n_tokens", "tokens_exact"}
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from common_usi import CATEGORY_NAMES, CLEAN, USI, md5, write_jsonl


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
    out, cur = [], ""
    for s in re.split(r"(?<=[.;:!?])\s+(?=[A-Z0-9(“\"'])", text):
        if count(s) > limit:                                       # last resort: every N words
            w, n = s.split(), max(20, int(limit / 1.6))
            parts = [" ".join(w[k:k + n]) for k in range(0, len(w), n)]
        else:
            parts = [s]
        for p in parts:
            cand = f"{cur} {p}" if cur else p
            if cur and count(cand) > limit:
                out.append(cur)
                cur = p
            else:
                cur = cand
    if cur:
        out.append(cur)
    return out


def first_sentence(s, maxw=40):
    s = " ".join(s.split())
    m = re.match(r"(.+?[a-z)][.;])(\s|$)", s)
    s = m.group(1) if m else s
    w = s.split()
    return " ".join(w[:maxw]) + ("…" if len(w) > maxw else "")


def header(doc, art):
    pub = CATEGORY_NAMES.get(doc["category"], "USI of India")
    dt = " ".join((doc.get("title") or "").split())
    at = " ".join((art.get("title") or "").split())
    if at and dt and at.lower() not in dt.lower():
        h = f"{pub} ({dt}). {at}."
    else:
        h = f"{pub}. {at or dt}."
    author = art.get("author") or (doc.get("author") if len(doc.get("articles", [])) <= 1 else "")
    who = first_sentence(art["bio"]) if art.get("bio") else (f"By {author}." if author else "")
    return " ".join(f"{h} {who}".split())


def is_val(text, frac):
    return (int(md5(text)[:8], 16) % 10000) < frac * 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--val-frac", type=float, default=0.04)
    args = ap.parse_args()

    count, exact = get_counter(args.tokenizer)
    train, val, skipped = [], [], []
    per_cat = Counter()
    for p in sorted(CLEAN.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if "error" in doc or not doc.get("articles"):
            skipped.append((doc.get("doc_id", p.stem), doc.get("error", "no text")))
            continue
        for art in doc["articles"]:
            head = header(doc, art)
            budget = args.max_tokens - count(head) - 2
            units = []
            for para in art["paras"]:
                units += split_long(para, count, budget) if count(para) > budget else [para]
            chunks, buf, bt = [], [], 0
            for u in units:
                ut = count(u) + 1
                if buf and bt + ut > budget:
                    chunks.append(buf)
                    buf, bt = [], 0
                buf.append(u)
                bt += ut
            if buf:
                if chunks and bt < args.min_tokens and sum(count(x) + 1 for x in chunks[-1]) + bt <= budget:
                    chunks[-1] += buf                                 # tiny tail joins the previous chunk
                else:
                    chunks.append(buf)
            for c in chunks:
                text = head + "\n\n" + "\n\n".join(c)
                n = count(text)
                if n < args.min_tokens and len(chunks) > 1:
                    continue
                rec = {"text": text, "source": "usi", "doc_id": doc["doc_id"], "category": doc["category"],
                       "title": art.get("title") or doc.get("title", ""), "url": doc.get("url", ""),
                       "n_tokens": n, "tokens_exact": exact}
                (val if is_val(text, args.val_frac) else train).append(rec)
                per_cat[doc["category"]] += n
    n1 = write_jsonl(USI / "pretrain.jsonl", train)
    n2 = write_jsonl(USI / "pretrain_val.jsonl", val)
    print(f"data/usi/pretrain.jsonl: {n1} chunks, pretrain_val.jsonl: {n2} chunks "
          f"(tokens {'exact' if exact else 'APPROXIMATE'})")
    for k, v in per_cat.most_common():
        print(f"  {k:<16}{v:>12,} tokens")
    for s in skipped:
        print(f"[skipped] {s[0]}: {s[1]}")


if __name__ == "__main__":
    main()
