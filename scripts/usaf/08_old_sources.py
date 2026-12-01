"""
STEP 8 - Reuse the OLD collected sources (data/clean_text/*.txt, made by the
earlier extract_text.py / process_new_sources.py / collect_web_sources.py)
for pretraining, without the problems of the old data/pretrain.jsonl:

  - NATO files are skipped (they are now in data/usaf/pretrain.jsonl)
  - off-topic pages are dropped (DROP list below - edit it if needed)
  - duplicates are removed: the same text saved under several URLs is kept
    once (e.g. one MoD document was saved 20 times)
  - tiny pages (< --min-chars, mostly navigation stubs) are dropped
  - common web boilerplate phrases are removed
  - text is re-chunked to ~800 tokens at sentence boundaries, NO overlap,
    with a short source line on top, in the same format as the USAF chunks

Writes:
    data/old/pretrain_old.jsonl        (training)
    data/old/pretrain_old_val.jsonl    (~4% held out)
    data/old/old_sources_report.csv    (what was kept / dropped / duplicate, and why)

Run:
    python scripts/usaf/08_old_sources.py --dry-run     # only the report, no chunks
    python scripts/usaf/08_old_sources.py
    python scripts/usaf/08_old_sources.py --skip-list data/usaf/raw_pdfs/india/pdf_sources.txt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "data" / "clean_text"
OUT_DIR = ROOT / "data" / "old"

# NATO publications: already handled by the USAF/NATO pipeline
NATO_RE = re.compile(r"^(ajp|nato)", re.I)

# Off-topic sources (matched anywhere in the file name, case-insensitive)
DROP = [
    "babynames", "check_for_flooding", "visas_immigration", "apply_to_come_to_the_uk",
    "invest_in_uk", "ethnicity_facts", "oxfordshire", "companieshouse", "civilservice_blog",
    "nationalarchives_gov_uk_help", "protocol_dfat", "oasis_dfat", "business_gov_uk",
    "scribd_com", "cne_siar", "transportation_affairs",
    # borderline - uncomment to drop:
    # "dfat_gov_au_sites_default_files_minisite",     # Australia's India economic strategy
    # "human_rights", "hrrpt",                        # US human-rights country reports
]

# Web boilerplate phrases removed from the text
BOILER = re.compile(
    r"(skip to (main )?content|share (this|on) (page|facebook|twitter|x|linkedin)|"
    r"back to top|cookie (settings|policy|preferences)|accept (all )?cookies|"
    r"\(?intentionally (left )?blank\)?|print this page|last updated on [^.]{0,40})", re.I)

ORGS = [  # (pattern in file name, readable source)
    ("wiki_", "Wikipedia"),
    ("indiannavy_gov_in", "Indian Navy"),
    ("mod_gov_in", "Ministry of Defence, India"),
    ("mea_gov_in", "Ministry of External Affairs, India"),
    ("pib_gov_in", "Press Information Bureau, India"),
    ("drdo_gov_in", "DRDO, India"),
    ("idsa_in", "Manohar Parrikar Institute for Defence Studies and Analyses"),
    ("usiofindia", "United Service Institution of India"),
    ("bharatshakti", "Bharat Shakti"),
    ("spacesecurityportal", "Space Security Portal"),
    ("media_defense_gov", "US Department of Defense"),
    ("state_gov", "US Department of State"),
    ("dfat_gov_au", "Australian Department of Foreign Affairs and Trade"),
    ("defence_gov_au", "Australian Department of Defence"),
    ("ncsc_gov_uk", "UK National Cyber Security Centre"),
    ("gov_uk", "UK Government"),
    ("ethz_ch", "ETH Zurich Center for Security Studies"),
]


def source_line(stem: str) -> str:
    if stem.startswith("wiki_"):
        return "Wikipedia: " + stem[5:].replace("_", " ").title() + "."
    for pat, org in ORGS:
        if pat in stem.lower():
            return f"Source: {org}."
    return ""


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def count_tokens(s: str) -> int:
    return int(len(s.split()) * 1.4) + 1


def chunks_of(text: str, head: str, max_tok: int, min_tok: int):
    sents = re.split(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])", text)
    out, buf, n = [], [], count_tokens(head)
    budget = max_tok - count_tokens(head)
    for s in sents:
        ns = count_tokens(s)
        if ns > budget:                      # a run-on "sentence": cut by words
            w = s.split()
            step = max(int(budget / 1.4), 50)
            pieces = [" ".join(w[i:i + step]) for i in range(0, len(w), step)]
        else:
            pieces = [s]
        for p in pieces:
            np_ = count_tokens(p)
            if buf and n + np_ > max_tok:
                out.append(" ".join(buf))
                buf, n = [], count_tokens(head)
            buf.append(p)
            n += np_
    if buf:
        tail = " ".join(buf)
        if out and count_tokens(tail) < min_tok and count_tokens(out[-1] + " " + tail) <= max_tok + min_tok:
            out[-1] += " " + tail
        else:
            out.append(tail)
    return [(head + "\n\n" + c) if head else c for c in out if count_tokens(c) >= 20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="write only the report")
    ap.add_argument("--min-chars", type=int, default=800)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--skip-list", help="file with source names to leave out (one per line), e.g. "
                                        "data/usaf/raw_pdfs/india/pdf_sources.txt from 09_fetch_old_pdfs.py")
    args = ap.parse_args()
    skip = set()
    if args.skip_list:
        skip = {l.strip() for l in Path(args.skip_list).read_text(encoding="utf-8").splitlines() if l.strip()}

    files = sorted(IN_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {IN_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report, kept, seen = [], [], {}
    # shorter names first, so the kept copy of a duplicate has the simplest name
    for p in sorted(files, key=lambda f: (len(f.stem), f.stem)):
        stem = p.stem
        text = p.read_text(encoding="utf-8", errors="ignore")
        row = {"source": stem, "chars": len(text), "decision": "keep", "reason": "",
               "long_word_pct": "", "first_200_chars": re.sub(r"\s+", " ", text[:200])}
        words = text.split()
        if words:   # words > 25 letters = glued words from bad PDF extraction
            row["long_word_pct"] = round(100 * sum(len(w) > 25 and w.isalpha() for w in words) / len(words), 2)
        if NATO_RE.match(stem):
            row.update(decision="drop", reason="NATO - in the new pipeline")
        elif any(d.lower() in stem.lower() for d in DROP):
            row.update(decision="drop", reason="off-topic (DROP list)")
        elif len(text) < args.min_chars:
            row.update(decision="drop", reason=f"too short (< {args.min_chars} chars)")
        else:
            n = norm(text)
            key = hashlib.md5(n.encode()).hexdigest()
            near = hashlib.md5((n[:3000] + str(len(n) // 1000)).encode()).hexdigest()
            dup = seen.get(key) or seen.get(near)
            if dup:
                row.update(decision="duplicate", reason=f"same text as {dup}")
            else:
                seen[key] = seen[near] = stem
                if stem in skip:     # now comes from the clean PDF pipeline; its duplicates stay out too
                    row.update(decision="drop", reason="re-extracted as PDF (clean pipeline)")
                else:
                    kept.append((stem, text))
        report.append(row)

    with (OUT_DIR / "old_sources_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(sorted(report, key=lambda r: (r["decision"], -r["chars"])))

    by = {}
    for r in report:
        by.setdefault(r["decision"], [0, 0])
        by[r["decision"]][0] += 1
        by[r["decision"]][1] += r["chars"]
    for k, (n, c) in sorted(by.items()):
        print(f"{k:<10} {n:5} sources {c:>12,} chars")
    glued = [r for r in report if r["decision"] == "keep" and (r["long_word_pct"] or 0) > 1]
    for r in glued:
        print(f"[check] {r['source']}: {r['long_word_pct']}% glued words - consider dropping")
    print(f"Report: {OUT_DIR / 'old_sources_report.csv'}")
    if args.dry_run:
        return

    train, val = [], []
    for stem, text in kept:
        text = re.sub(r"\s+", " ", BOILER.sub(" ", text)).strip()
        head = source_line(stem)
        prefix = "wiki" if stem.startswith("wiki_") else ("pdf" if "pdf" in stem.lower() else "web")
        for c in chunks_of(text, head, args.max_tokens, args.min_tokens):
            rec = {"text": c, "source": "old", "doc_id": stem, "pub_id": "", "prefix": prefix,
                   "family": "web", "chapter": "", "n_tokens": count_tokens(c), "tokens_exact": False}
            h = int(hashlib.md5(c.encode()).hexdigest()[:8], 16)
            (val if (h % 10000) < args.val_frac * 10000 else train).append(rec)
    for name, recs in (("pretrain_old.jsonl", train), ("pretrain_old_val.jsonl", val)):
        with (OUT_DIR / name).open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["text"]) for r in train + val)
    print(f"pretrain_old.jsonl: {len(train)} chunks   pretrain_old_val.jsonl: {len(val)} chunks   "
          f"{chars:,} chars")


if __name__ == "__main__":
    main()
