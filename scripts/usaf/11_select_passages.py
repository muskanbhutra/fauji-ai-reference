"""
STYLE DATA STEP 1 - cut every training chunk into passages and keep the ones that are real writing.

Every chunk of data/pretrain_all.jsonl (except the hidden exam chunks) is cut into passages of
~80-350 words along paragraph boundaries. Short paragraphs are MERGED with their neighbours and
long ones are SPLIT at sentence boundaries, so length alone never throws text away.

Quality filter = only removes text that would teach the model bad habits:
  A. rules (instant, no GPU), applied to each PARAGRAPH before merging, so junk never takes good text with it:
       toc       : contents / index pages (dot leaders, many page numbers)
       numeric   : mostly numbers/symbols (tables, figure data)
       garbled   : broken PDF text (many glued or 1-letter "words")
     and to each merged passage:
       fragment  : no complete sentences and not a bullet list
       too_short : a tiny leftover that had nothing to merge with
  B. judge (Qwen via vLLM) labels every remaining passage:
       kind   = doctrine | staff | encyclopedic | admin | junk
       origin = indian | nato | us | other   (used only when the document has no organisation in orgs.csv)
     Nothing is dropped here except kind = junk. 'admin' (distribution lists, change summaries) and
     'encyclopedic' (Wikipedia-style) passages are KEPT in the file and listed in the report; the SFT
     builder uses doctrine + staff by default (all text stays in the search library either way).

    python scripts/usaf/11_select_passages.py --rules-only     # step A only, no GPU: check the report first
    python scripts/usaf/11_select_passages.py                  # A + B (vLLM server running)

-> data/style/passages.jsonl        one line per passage kept (text, doc_id, org, group, kind, chunk_md5)
-> data/style/filter_report.txt     counts per source and per reason + 5 dropped examples per reason
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, call_llm, check_server, hidden_md5s, load_orgs, md5,  # noqa: E402
                        org_group, parse_json, read_jsonl)

OUT_DIR = ROOT / "data" / "style"
CACHE = OUT_DIR / "cache"
MIN_W, TARGET_W, MAX_W = 80, 200, 350

SYSTEM = "You classify passages of military and government documents. Return only JSON."
LABEL = """<passage>
{text}
</passage>

Classify this passage.
- "kind":
   "doctrine"     = explains or prescribes military doctrine, principles, concepts, organisation, responsibilities or procedures
   "staff"        = reads like military staff writing (orders, directives, reports, briefs, instructions)
   "encyclopedic" = general/historical/descriptive text in encyclopedia or news style
   "admin"        = administrative boilerplate (distribution lists, change summaries, publication/approval notices, contact details)
   "junk"         = garbled, broken, meaningless or unusable text
- "origin": which armed forces/organisation the text belongs to: "indian", "nato", "us" or "other"
Return ONLY JSON: {{"kind": "...", "origin": "..."}}"""

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'•])")


def nwords(s):
    return len(s.split())


def split_long(p):
    """Split a paragraph longer than MAX_W at sentence boundaries into ~TARGET_W pieces."""
    if nwords(p) <= MAX_W:
        return [p]
    out, buf = [], []
    for s in SENT_RE.split(p):
        if buf and nwords(" ".join(buf + [s])) > TARGET_W:
            out.append(" ".join(buf))
            buf = []
        buf.append(s)
    if buf:
        out.append(" ".join(buf))
    return out


def paragraphs_of(chunk_text):
    """Header line + body -> paragraphs (long ones split at sentence boundaries)."""
    body = chunk_text.split("\n\n", 1)[1] if "\n\n" in chunk_text else chunk_text
    return [x for p in body.split("\n\n") if p.strip() for x in split_long(p.strip())]


def merge(paras):
    """Merge consecutive clean paragraphs into passages of MIN_W..MAX_W words."""
    out, buf = [], []
    for p in paras:
        if buf and nwords("\n\n".join(buf + [p])) > MAX_W:
            out.append("\n\n".join(buf))
            buf = []
        buf.append(p)
        if nwords("\n\n".join(buf)) >= TARGET_W:
            out.append("\n\n".join(buf))
            buf = []
    if buf:
        tail = "\n\n".join(buf)
        if out and nwords(tail) < MIN_W and nwords(out[-1] + "\n\n" + tail) <= MAX_W + MIN_W:
            out[-1] += "\n\n" + tail                     # short tail joins the previous passage
        else:
            out.append(tail)
    return out


def junk_reason(p):
    """Paragraph level, BEFORE merging (so junk never drags good text down with it):
    '' if the paragraph is text, else why it is clearly not text."""
    if len(re.findall(r"\.{4,}|…{2,}|(?:\s\.){4,}", p)) >= 2 or len(re.findall(r"\b\d{1,3}\s*$", p, re.M)) >= 4:
        return "toc"
    chars = [c for c in p if not c.isspace()]
    if sum(c.isalpha() for c in chars) / max(1, len(chars)) < 0.65:
        return "numeric"
    ws = p.split()
    if len(ws) >= 8 and (sum(len(w) > 25 for w in ws) / len(ws) > 0.03 or
                         sum(len(w) == 1 and w.isalpha() and w not in "aAI" for w in ws) / len(ws) > 0.15):
        return "garbled"
    return ""


def passage_reason(p):
    """Passage level, AFTER merging: '' if usable, else why not."""
    if nwords(p) < MIN_W // 2:
        return "too_short"                                # a tiny chunk that had nothing to merge with
    sentences = len(re.findall(r"[a-z)][.!?](\s|$)", p))
    bullets = len(re.findall(r"(^|\n|\s)[•\-–]\s|\(\w\)\s|\b\d+\.\s[A-Z]", p))
    if sentences < 2 and bullets < 3:
        return "fragment"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-only", action="store_true", help="step A only (no GPU) - writes the report")
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()

    hidden = hidden_md5s()
    orgs = load_orgs()
    # every chunk of the library except the hidden exam chunks - including pretrain_all_val.jsonl
    # (only needed for pretraining loss; the data is small, so it is used for SFT passages too)
    chunks = []
    for name in ("pretrain_all.jsonl", "pretrain_all_val.jsonl"):
        f = ROOT / "data" / name
        if f.exists():
            chunks += [c for c in read_jsonl(f) if md5(c["text"]) not in hidden]
    print(f"{len(chunks)} training chunks incl. pretrain_all_val ({len(hidden)} hidden exam chunks left out)")

    cands, dropped = [], defaultdict(list)
    words_in = words_kept = 0
    for c in chunks:
        org = "" if c.get("source") == "old" else orgs.get(c["doc_id"], "")
        header = c["text"].split("\n", 1)[0]
        base = {"doc_id": c["doc_id"], "source": c.get("source", ""), "org": org,
                "group": org_group(org) if org else "", "header": header, "chunk_md5": md5(c["text"])}
        clean = []
        for para in paragraphs_of(c["text"]):
            words_in += nwords(para)
            why = junk_reason(para)
            if why:
                dropped[why].append({**base, "text": para})
            else:
                clean.append(para)
        for p in merge(clean):
            why = passage_reason(p)
            if why:
                dropped[why].append({**base, "text": p})
            else:
                cands.append({**base, "text": p})
                words_kept += nwords(p)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rep = [f"Passages kept from {len(chunks)} chunks: {len(cands)}",
           f"Kept by rules: {len(cands)} passages = {100 * words_kept / max(1, words_in):.1f}% of all words",
           "Dropped by rules (paragraphs or passages): " + ", ".join(
               f"{k} {len(v)} ({sum(nwords(r['text']) for r in v)} words)" for k, v in sorted(dropped.items())), ""]
    per_src = Counter(c["source"] for c in cands)
    rep.append("Kept per source file: " + ", ".join(f"{k} {v}" for k, v in per_src.most_common()))
    rng = random.Random(1)
    for k, v in sorted(dropped.items()):
        rep.append(f"\n===== dropped: {k} ({len(v)}) - 5 random examples =====")
        for r in rng.sample(v, min(5, len(v))):
            rep.append(f"--- {r['doc_id']}\n{r['text'][:500]}")

    if not args.rules_only:
        check_server(args.base_url)

        def label(r):
            j = parse_json(call_llm(args.base_url, args.model, SYSTEM, LABEL.format(text=r["text"][:3000]),
                                    max_tokens=60, temperature=0.0, cache=CACHE)) or {}
            r["kind"] = j.get("kind", "doctrine") if j.get("kind") in ("doctrine", "staff", "encyclopedic", "admin",
                                                                       "junk") else "doctrine"
            if not r["group"]:
                r["group"] = j.get("origin") if j.get("origin") in ("indian", "nato", "us") else "other"
            # USI of India articles are analysis/commentary: the judge calls them "encyclopedic", which would keep
            # them out of training. Label them "analysis" instead (no extra judge call, cached labels stay valid).
            if r.get("source") == "usi" and r["kind"] == "encyclopedic":
                r["kind"] = "analysis"
            return r

        with ThreadPoolExecutor(args.workers) as ex:
            cands = list(tqdm(ex.map(label, cands), total=len(cands), desc="judge labels"))
        junk = [r for r in cands if r["kind"] == "junk"]
        cands = [r for r in cands if r["kind"] != "junk"]
        with (OUT_DIR / "passages.jsonl").open("w", encoding="utf-8") as f:
            for r in cands:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        table = Counter((r["group"], r["kind"]) for r in cands)
        rep.insert(3, f"Dropped by judge as junk: {len(junk)}")
        rep.insert(4, "\nKept passages by source group x kind (training uses doctrine + staff + analysis):")
        kinds = ("doctrine", "staff", "analysis", "encyclopedic", "admin")
        rep.insert(5, f"  {'group':<8}" + "".join(f"{k:>14}" for k in kinds))
        for i, g in enumerate(("indian", "nato", "us", "other")):
            rep.insert(6 + i, f"  {g:<8}" + "".join(f"{table[(g, k)]:>14}" for k in kinds))
        rep.append(f"\n===== judge: junk ({len(junk)}) - 5 random examples =====")
        for r in rng.sample(junk, min(5, len(junk))):
            rep.append(f"--- {r['doc_id']}\n{r['text'][:500]}")
        print(f"-> {OUT_DIR / 'passages.jsonl'}: {len(cands)} passages")

    (OUT_DIR / "filter_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep[:12]))
    print(f"\nFull report with dropped examples: {OUT_DIR / 'filter_report.txt'}")


if __name__ == "__main__":
    main()
