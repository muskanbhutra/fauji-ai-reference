"""
STEP 1 - Inventory. Looks at every PDF in data/usaf/raw_pdfs/ WITHOUT
extracting anything yet, and writes data/usaf/manifest.csv:

    doc_id, file, prefix, pub_id, family, pages, chars_per_page, scanned,
    release_flag, duplicate_of, size_mb, exclude

You may edit three columns by hand; re-running this script keeps your edits:
    exclude  yes = never use this document (no = use it despite a release flag)
    title    the publication title, if the automatic guess is wrong
    pub_id   the publication number, e.g. CYBERWAROPS -> CFETP 1B4X1

Why: before cleaning you need to know what you have. How many of each type,
which PDFs are scanned images (need OCR), which are exact duplicates, and
which carry a restricted-distribution marking.

With --pick-pilot it also chooses the test sample (pilot_list.txt): one
typical-sized document of every prefix, plus the largest document overall and
up to two scanned ones, because those are the hard cases.

Run:
    python scripts/usaf/01_inventory.py
    python scripts/usaf/01_inventory.py --pick-pilot
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict

import pymupdf

from common import (MANIFEST, PILOT_LIST, RAW_PDFS, USAF, doc_id_from_path,
                    family_from_text, parse_name, release_flag)

FIELDS = ["doc_id", "file", "prefix", "pub_id", "title", "family", "pages",
          "chars_per_page", "scanned", "release_flag", "duplicate_of",
          "size_mb", "exclude"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inspect_pdf(path):
    """Page count, average text chars per page (sampled) and first-page text."""
    doc = pymupdf.open(path)
    n = doc.page_count
    sample = list(range(min(n, 12)))
    if n > 12:
        sample += list(range(n // 2, min(n, n // 2 + 4)))
    chars = [len(doc[i].get_text("text").strip()) for i in sample]
    first = "\n".join(doc[i].get_text("text") for i in range(min(n, 3)))
    doc.close()
    cpp = sum(chars) / max(len(chars), 1)
    return n, cpp, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick-pilot", action="store_true",
                    help="also write pilot_list.txt (one doc per prefix + hard cases)")
    ap.add_argument("--scanned-threshold", type=int, default=200,
                    help="avg chars/page below which a PDF is treated as scanned")
    args = ap.parse_args()

    # Sort so that Drive copies like "x (1).pdf" / "Copy of x.pdf" come after the
    # original: the original then keeps its clean name and the copy is the duplicate.
    copy_re = re.compile(r"\(\d+\)|copy of|_copy|-copy", re.I)
    pdfs = sorted((p for p in RAW_PDFS.rglob("*") if p.suffix.lower() == ".pdf"),
                  key=lambda p: (bool(copy_re.search(p.name)), str(p).lower()))
    if not pdfs:
        raise SystemExit(f"No PDFs under {RAW_PDFS}. Copy the Drive folder there first.")

    # keep the 'exclude' column if you already edited the manifest by hand
    old_exclude, old_title, old_pub = {}, {}, {}
    if MANIFEST.exists():
        with MANIFEST.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                old_exclude[r["doc_id"]] = r.get("exclude", "")
                old_title[r["doc_id"]] = r.get("title", "")
                # a pub_id you edited by hand (differs from the automatic one) is kept
                auto = parse_name(r["doc_id"])["pub_id"]
                if r.get("pub_id") and r["pub_id"] != auto and not r["pub_id"].startswith("OTHER"):
                    old_pub[r["doc_id"]] = r["pub_id"]

    rows, seen_hash, seen_ids = [], {}, Counter()
    for p in pdfs:
        doc_id = doc_id_from_path(p)
        seen_ids[doc_id] += 1
        if seen_ids[doc_id] > 1:                      # same name in two sub-folders
            doc_id = f"{doc_id}__{seen_ids[doc_id]}"
        info = parse_name(doc_id)
        h = sha256(p)
        dup = seen_hash.get(h, "")
        seen_hash.setdefault(h, doc_id)
        try:
            pages, cpp, first = inspect_pdf(p)
            fam = info["family_by_name"] or family_from_text(first)
            flag = release_flag(first)
        except Exception as e:                        # corrupt / encrypted
            print(f"[error] {p.name}: {e}")
            pages, cpp, fam, flag = 0, 0, "unreadable", "UNREADABLE"
        rows.append({
            "doc_id": doc_id,
            "file": str(p.relative_to(RAW_PDFS)),
            "prefix": info["prefix"],
            "pub_id": old_pub.get(doc_id, info["pub_id"]),
            "title": old_title.get(doc_id) or info.get("known_title", ""),
            "family": fam,
            "pages": pages,
            "chars_per_page": round(cpp),
            "scanned": "yes" if pages and cpp < args.scanned_threshold else "",
            "release_flag": flag,
            "duplicate_of": dup,
            "size_mb": round(p.stat().st_size / 1e6, 2),
            "exclude": old_exclude.get(doc_id, ""),
        })

    USAF.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # ---- summary -----------------------------------------------------------
    by_prefix = defaultdict(list)
    for r in rows:
        by_prefix[r["prefix"]].append(r)
    print(f"\n{len(rows)} PDFs -> {MANIFEST}\n")
    print(f"{'prefix':<12}{'family':<11}{'docs':>5}{'pages':>8}{'scanned':>9}{'dups':>6}{'flagged':>9}")
    for pre in sorted(by_prefix):
        rs = by_prefix[pre]
        print(f"{pre:<12}{rs[0]['family']:<11}{len(rs):>5}"
              f"{sum(int(r['pages']) for r in rs):>8}"
              f"{sum(1 for r in rs if r['scanned']):>9}"
              f"{sum(1 for r in rs if r['duplicate_of']):>6}"
              f"{sum(1 for r in rs if r['release_flag']):>9}")
    flagged = [r for r in rows if r["release_flag"]]
    if flagged:
        print("\nReleasability markings found, check these by hand and put 'yes' in the "
              "'exclude' column of manifest.csv for any you must not train on:")
        for r in flagged:
            print(f"  {r['doc_id']:<30} {r['release_flag']}")

    # ---- pilot sample ------------------------------------------------------
    if args.pick_pilot:
        usable = [r for r in rows if not r["duplicate_of"] and int(r["pages"]) > 0]
        pick = []
        for pre, rs in sorted(by_prefix.items()):
            rs = [r for r in rs if r in usable and not r["scanned"]] or [r for r in rs if r in usable]
            if not rs:
                continue
            rs = sorted(rs, key=lambda r: int(r["pages"]))
            pick.append(rs[len(rs) // 2]["doc_id"])            # median-sized one
        biggest = max(usable, key=lambda r: int(r["pages"]))["doc_id"]
        scanned = [r["doc_id"] for r in usable if r["scanned"]][:2]
        for d in [biggest] + scanned:
            if d not in pick:
                pick.append(d)
        PILOT_LIST.write_text("\n".join(pick) + "\n")
        print(f"\nPilot sample ({len(pick)} docs) -> {PILOT_LIST}")
        print("  " + ", ".join(pick))
        print("Edit that file if you want to swap in specific documents.")


if __name__ == "__main__":
    main()
