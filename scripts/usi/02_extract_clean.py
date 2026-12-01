"""
USI STEP 2 - extract and clean the USI PDFs (one script; the USAF pipeline is built around USAF layouts).

For every PDF in data/usi/sources.csv:
  1. Scanned PDFs (no text layer: Journal 1931-2000, papers.php) are OCR'd first with ocrmypdf -> data/usi/ocr/.
  2. Text is read line by line with font size and position (PyMuPDF).
  3. Removed (each with a reason, counted in the review file):
       header_footer  running heads/footers that repeat on several pages, page numbers
       front_matter   contents pages, copyright/publisher/subscription pages
       superscript    footnote numbers glued to words ("Family'.3" -> "Family'.")
       notes          endnotes / references / bibliography after each article
       footnote       numbered footnotes at the bottom of a page
       disclaimer     "views expressed are the author's own", "uploaded on ..."
       duplicate      pull-quote boxes that repeat a sentence of the body
  4. Moved, NOT deleted: author bios ("About the Author", "@" footnotes, "The author is ...") go into the
     article's 'bio' field, which the chunk builder puts in the chunk header.
  5. Lines are rebuilt into paragraphs (hyphenated words re-joined, paragraphs continued across pages).
  Multi-article PDFs (Year Book) are split into articles at the big article titles.

    python scripts/usi/02_extract_clean.py --pilot        # 3 documents per section -> check data/usi/review.md
    python scripts/usi/02_extract_clean.py                # everything (OCR is slow: run in screen)
    python scripts/usi/02_extract_clean.py --only usi_yearbook_xxx --force

-> data/usi/clean/<doc_id>.json   {doc_id, category, title, url, scanned, articles:[{title, author, bio, paras}], stats}
-> data/usi/clean/<doc_id>.txt    readable version
-> data/usi/review.md             one table: OK / CHECK per document; details only for documents to check
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

import pymupdf
from tqdm import tqdm

from common_usi import CLEAN, OCR_DIR, RAW_PDFS, USI, read_sources

pymupdf.TOOLS.mupdf_display_errors(False)

NOTES_HEAD = re.compile(r"^\s*(end\s*-?\s*notes|notes(\s+and\s+references)?|references|bibliography|sources|"
                        r"works\s+cited|footnotes)\s*:?\s*$", re.I)
BIO_HEAD = re.compile(r"^\s*about\s+the\s+authors?\s*:?\s*$", re.I)
BIO_START = re.compile(r"^\s*(the\s+authors?\s+(is|was|are|were)\b|@)", re.I)
DISCLAIMER = re.compile(r"(views\s+expressed|do(es)?\s+not\s+necessarily\s+(reflect|represent)|"
                        r"^\s*(article\s+)?uploaded\s+on|^\s*disclaimer\b)", re.I)
FRONT_KEYS = re.compile(r"(copyright|isbn|all rights reserved|published by|printed (at|by)|post bag|rao tularam|"
                        r"subscription|membership|tariff|advertisement|editorial board|editor-in-chief|\beditors\b|\bpatrons?\b|"
                        r"price\s*:|rs\.\s*\d)", re.I)
PAGE_NO = re.compile(r"^[\s\divxlcIVXLC|.\-–—]{1,12}$")
ENDS_NUM = re.compile(r"(\.{2,}|\t|\s)\s*(\d{1,3}|[ivxlc]{1,6})\s*$", re.I)
BULLET = re.compile(r"^\s*[¾•▪●■◆♦➢✓-]\s*$")
SUPER_JUNK = re.compile(r"^[\d,\-–*†‡\s]+$")
NUM_ONLY = re.compile(r"^\s*(\d{1,3}|[ivxlc]{1,6})\.?\s*$", re.I)
TERMINAL = re.compile(r"[.!?:;”\"’')\]]\s*$")


COMMON = set("the of and to in a is that for on as with by be was it are this which from at an or has have not were "
             "his their its he they been will would".split())
CHAPTER_START = re.compile(r"^\s*(chapter|part|section|introduction|conclusions?|preface|foreword|summary|abstract)\b", re.I)
REF_START = re.compile(r"^\s*(\[?\d{1,3}[\].)]?\s|\d{1,3}$|ibid|op\.?\s*cit)", re.I)
PRICE_LIST = re.compile(r"price\s*:?\s*rs", re.I)


def norm_line(t: str) -> str:
    t = re.sub(r"\d+|\b[ivxlc]+\b", "", t.lower())
    return re.sub(r"[^a-z]+", " ", t).strip()


def ocr_if_needed(src, doc_id):
    doc = pymupdf.open(src)
    n = min(6, len(doc))
    sample = " ".join(doc[i].get_text() for i in range(min(len(doc), 12)))
    chars = sum(len(doc[i].get_text().strip()) for i in range(n)) / max(1, n)
    doc.close()
    toks = re.findall(r"[a-z]+", sample.lower())
    english = sum(t in COMMON for t in toks) / max(1, len(toks))     # ~0.35-0.45 in real English text
    bad_layer = chars >= 100 and len(toks) > 200 and english < 0.15  # text layer from a poor old OCR
    if chars >= 100 and not bad_layer:
        return src, False
    out = OCR_DIR / f"{doc_id}.pdf"
    if out.exists():
        return out, True
    if not shutil.which("ocrmypdf"):
        raise RuntimeError("scanned PDF but ocrmypdf is not installed (sudo apt install ocrmypdf)")
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    # --output-type pdf: plain PDF output. The default archival PDF/A conversion (Ghostscript) fails on some USI
    # scans ("unusual color", old papers.php files) and is not needed: only the text is used.
    r = subprocess.run(["ocrmypdf", "--force-ocr" if bad_layer else "--skip-text", "--output-type", "pdf", "--quiet",
                        "-l", "eng", "--optimize", "0", str(src), str(out)], capture_output=True, text=True)
    if r.returncode in (0, 6) and out.exists():
        return out, True
    # ocrmypdf renders pages with Ghostscript, which crashes on some old USI scans ("rangecheck in setscreen").
    # Fallback: render the pages with PyMuPDF instead and run Tesseract directly on each page.
    lines = [l for l in r.stderr.splitlines() if l.strip() and "Artifex" not in l and "software is supplied" not in l]
    try:
        ocr_with_tesseract(src, out)
        return out, True
    except Exception as e:
        raise RuntimeError(f"ocrmypdf failed ({' | '.join(lines[-2:])[-200:]}) and Tesseract fallback failed ({e})")


def ocr_with_tesseract(src, out, dpi=300):
    """OCR without Ghostscript: each page -> image (PyMuPDF) -> one-page searchable PDF (tesseract) -> merged."""
    import tempfile
    if not shutil.which("tesseract"):
        raise RuntimeError("tesseract not found (export PATH=\"$HOME/ocr-tools/bin:$PATH\")")
    doc = pymupdf.open(src)
    merged = pymupdf.open()
    with tempfile.TemporaryDirectory() as tmp:
        for i, page in enumerate(doc):
            img = f"{tmp}/p{i}.png"
            page.get_pixmap(dpi=dpi).save(img)
            r = subprocess.run(["tesseract", img, f"{tmp}/p{i}", "-l", "eng", "pdf"], capture_output=True, text=True)
            if r.returncode != 0 or not Path(f"{tmp}/p{i}.pdf").exists():
                raise RuntimeError(f"tesseract failed on page {i + 1}: {r.stderr[-200:]}")
            with pymupdf.open(f"{tmp}/p{i}.pdf") as one:
                merged.insert_pdf(one)
    doc.close()
    merged.save(out)
    merged.close()


def read_pages(path):
    """-> list of pages; page = {h, blocks:[[line]]}, line = {t, s, b, x0, y0, x1, y1, small}"""
    doc = pymupdf.open(path)
    pages = []
    for page in doc:
        blocks = []
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b.get("type") != 0:
                continue
            lines = []
            for ln in b["lines"]:
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                parts, nsup = [], 0
                for s in ln["spans"]:
                    if (s["flags"] & 1) and SUPER_JUNK.match(s["text"]):   # superscript note number
                        nsup += 1
                        continue
                    parts.append(s["text"])
                text = " ".join("".join(parts).split())
                sizes = Counter()
                for s in spans:
                    sizes[round(s["size"] * 2) / 2] += len(s["text"].strip())
                bold = sum(len(s["text"]) for s in spans if (s["flags"] & 16) or "bold" in s["font"].lower())
                x0, y0, x1, y1 = ln["bbox"]
                lines.append({"t": text, "s": sizes.most_common(1)[0][0], "b": bold >= 0.7 * sum(len(s["text"]) for s in spans),
                              "x0": x0, "y0": y0, "x1": x1, "y1": y1, "sup": nsup,
                              "at": spans[0]["text"].strip().startswith("@")})
            if lines:
                blocks.append(lines)
        pages.append({"h": page.rect.height, "w": page.rect.width, "blocks": blocks})
    doc.close()
    return pages


class Doc:
    def __init__(self):
        self.articles = [{"title": "", "author": "", "bio": "", "paras": []}]
        self.drop = defaultdict(list)       # reason -> removed texts
        self.open = None                    # paragraph still being built (can continue on the next page)

    @property
    def art(self):
        return self.articles[-1]

    def close(self):
        if self.open and self.open.strip():
            self.art["paras"].append(self.open.strip())
        self.open = None

    def add_line(self, t, new_para=False):
        if new_para or self.open is None:
            self.close()
            self.open = t
            return
        if re.search(r"[A-Za-z]-$", self.open) and re.match(r"^[a-z]", t):
            self.open = self.open[:-1] + t                       # re-join hyphenated word
        else:
            self.open += " " + t

    def new_article(self, title):
        self.close()
        if self.art["paras"] or self.art["title"]:
            self.articles.append({"title": "", "author": "", "bio": "", "paras": []})
        self.art["title"] = title


def clean_doc(pages, scanned=False):
    d = Doc()
    n = len(pages)
    sizes = Counter()
    for p in pages:
        for bl in p["blocks"]:
            for ln in bl:
                sizes[ln["s"]] += len(ln["t"])
    body = sizes.most_common(1)[0][0] if sizes else 11.0
    big_title = 1.45 * body if not scanned else 1e9          # OCR font sizes are unreliable on scans
    head_size = 1.08 * body if not scanned else 1e9

    # repeated running heads / footers (top or bottom 9% of the page, same text on several pages)
    def edge_ids(p):
        """Lines that can be a running head/footer: top/bottom 9% of the page; for scans (big blank margins)
        also the first and last two lines of the page."""
        ls = sorted((ln for bl in p["blocks"] for ln in bl), key=lambda ln: ln["y0"])
        ids = {id(ln) for ln in ls if ln["y0"] < 0.09 * p["h"] or ln["y1"] > 0.91 * p["h"]}
        if scanned:
            ids |= {id(ln) for ln in ls[:2] + ls[-2:]}
        return ids

    rep = Counter()
    for p in pages:
        seen = set()
        edges = edge_ids(p)
        for bl in p["blocks"]:
            for ln in bl:
                if id(ln) in edges:
                    k = norm_line(ln["t"])
                    if k and k not in seen:
                        seen.add(k)
                        rep[k] += 1
    min_rep = max(2, min(3, n // 2))

    mode = "body"                 # body | notes | bio  (lasts across pages); atbio lasts one block
    dropcap = None
    numprefix = None
    last_title = None
    for pi, p in enumerate(pages):
        all_lines = [ln for bl in p["blocks"] for ln in bl]
        if not all_lines:
            continue
        txt = " ".join(ln["t"] for ln in all_lines)
        ends = sum(1 for ln in all_lines if (ENDS_NUM.search(ln["t"]) and len(ln["t"].split()) <= 20)
                   or NUM_ONLY.match(ln["t"]) or (re.match(r"^\s*\d{1,3}\s+[A-Z]", ln["t"]) and len(ln["t"].split()) <= 12))
        keys = {m.group(0).lower() for m in FRONT_KEYS.finditer(txt)}
        nw = len(txt.split())
        contents = ends >= 5 and ends >= 0.3 * len(all_lines)
        if contents or (len(keys) >= 3 and nw < 350) or (len(keys) >= 2 and nw < 150) \
                or len(PRICE_LIST.findall(txt)) >= 4:                # contents, copyright/masthead, price lists
            d.close()
            d.drop["front_matter"].append(txt[:300])
            top = sorted(all_lines, key=lambda ln: ln["y0"])[:5]
            if not contents and any(NOTES_HEAD.match(ln["t"]) for ln in top):
                mode = "notes"                                       # a page that starts the endnotes
            continue
        if scanned and len(re.findall(r"[A-Za-z]{3,}", txt)) < 60:  # cover, blank or advert-only scan page
            d.close()
            d.drop["front_matter"].append(txt[:300])
            continue
        edges = edge_ids(p)
        if mode == "notes" and scanned:
            # scans: article titles are not detectable, so endnotes end at the first page that does not
            # begin with numbered references
            first = [ln for ln in sorted(all_lines, key=lambda ln: ln["y0"]) if id(ln) not in edges][:4]
            if not any(REF_START.match(ln["t"]) for ln in first):
                mode = "body"
        atbio_y = None                                               # "@" bio footnote: rest of the page below it
        for bl in p["blocks"]:
            first = True
            left = min(ln["x0"] for ln in bl)
            for ln in bl:
                t = ln["t"].strip()
                if ln["sup"]:
                    d.drop["superscript"].extend(["(note number)"] * ln["sup"])
                if not t:
                    continue
                if id(ln) in edges and not NOTES_HEAD.match(t) \
                        and not BIO_HEAD.match(t) and (PAGE_NO.match(t) or rep.get(norm_line(t), 0) >= min_rep):
                    d.drop["header_footer"].append(t)
                    continue
                if atbio_y is not None and ln["y0"] >= atbio_y:
                    d.art["bio"] += " " + t
                    continue
                if ln["at"] and ln["s"] < body and not scanned:      # "@ Major General X is ..." bio footnote
                    atbio_y = ln["y0"]
                    d.art["bio"] += " " + t.lstrip("@ \t")
                    continue
                if NUM_ONLY.match(t) and mode == "body":             # paragraph number on its own line: "1."
                    d.close()
                    numprefix = t.strip()
                    continue
                if len(t) <= 2 and ln["s"] >= 2.5 * body and not scanned:            # drop cap: glue to the next line
                    dropcap = t
                    continue
                words = len(t.split())
                # article title (Year Book etc.): big font; consecutive big lines extend the title
                if ln["s"] >= big_title and words >= 2:
                    adjacent = last_title is not None and last_title[0] == pi and ln["y0"] - last_title[1] < 1.6 * (ln["y1"] - ln["y0"])
                    if adjacent and not d.art["paras"] and d.open is None and not d.art["author"]:
                        d.art["title"] += " " + t
                    else:
                        d.new_article(t)
                    last_title = (pi, ln["y1"])
                    mode = "body"
                    continue
                # author line right under the title (bigger than body, often ending in "@")
                if d.art["title"] and not d.art["paras"] and d.open is None and not d.art["author"] \
                        and ln["s"] > 1.05 * body and words <= 20 and re.search(r"[A-Za-z]{3}", t) and not scanned:
                    d.art["author"] = t.replace("@", "").strip(" *")
                    continue
                if NOTES_HEAD.match(t):
                    d.close()
                    mode = "notes"
                    d.drop["notes"].append(t)
                    continue
                if BIO_HEAD.match(t):
                    d.close()
                    mode = "bio"
                    continue
                heading = (ln["b"] or ln["s"] >= head_size) and words <= 12 and not t.endswith((".", ",")) and not scanned
                if mode == "notes" and heading and CHAPTER_START.match(t):
                    mode = "body"                                    # "Chapter 2", "Introduction": notes are over
                if mode == "notes":
                    d.drop["notes"].append(t)
                    continue
                if mode == "bio":
                    if heading and words <= 6:                       # a new section ends the bio
                        mode = "body"
                    else:
                        d.art["bio"] += " " + t
                        continue
                if DISCLAIMER.search(t):
                    d.drop["disclaimer"].append(t)
                    continue
                if ln["s"] <= 0.8 * body and re.match(r"^\d{1,3}[.)\s]", t) and ln["y0"] > 0.6 * p["h"]:
                    d.drop["footnote"].append(t)
                    continue
                if BULLET.match(t):
                    d.close()
                    d.open = "-"
                    first = False
                    continue
                if dropcap:
                    sep = "" if len(dropcap) == 1 and dropcap not in "AI" and re.match(r"^[a-z]", t) else " "
                    d.close()
                    d.open = dropcap + sep + t
                    dropcap = None
                    first = False
                    continue
                if heading:
                    d.close()
                    d.art["paras"].append(t)                         # section heading kept as its own line
                    first = False
                    continue
                if d.open == "-":
                    d.open = "- " + t
                    first = False
                    continue
                if numprefix:
                    d.close()
                    d.open = numprefix + " " + t
                    numprefix = None
                    first = False
                    continue
                indent = ln["x0"] > left + 8
                if first:
                    # a block continues the open paragraph only if that paragraph did not end a sentence
                    new_para = d.open is None or bool(TERMINAL.search(d.open))
                else:
                    new_para = indent and d.open is not None and bool(TERMINAL.search(d.open))
                d.add_line(t, new_para=new_para)
                first = False
    d.close()

    # "The author is ..." paragraphs -> bio
    for a in d.articles:
        keep = []
        for para in a["paras"]:
            if BIO_START.match(para):
                a["bio"] += " " + para.lstrip("@ ")
            else:
                keep.append(para)
        a["paras"] = keep
        a["bio"] = " ".join(a["bio"].split())

    # leftover reference lines (a URL in a short paragraph, e.g. a numbered note or a figure source)
    for a in d.articles:
        keep = []
        for para in a["paras"]:
            if re.search(r"https?://|www\.", para) and (re.match(r"^\d{1,3}\s", para) or len(para.split()) < 60):
                d.drop["notes"].append(para)
            else:
                keep.append(para)
        a["paras"] = keep

    # short fragments of a pull-quote box: a short paragraph whose text is contained in a nearby longer one
    for a in d.articles:
        nt = [" ".join(re.findall(r"\w+", x.lower())) for x in a["paras"]]
        keep = []
        for i, para in enumerate(a["paras"]):
            w = nt[i]
            if 0 < len(w.split()) <= 12 and any(len(nt[j]) > len(w) + 20 and w in nt[j]
                                                for j in range(max(0, i - 8), min(len(nt), i + 9)) if j != i):
                d.drop["duplicate"].append(para)
            else:
                keep.append(para)
        a["paras"] = keep

    # pull quotes / repeated text: drop a paragraph whose 5-word shingles are mostly inside a longer paragraph
    allp = [(ai, pi, para) for ai, a in enumerate(d.articles) for pi, para in enumerate(a["paras"])]
    sh, index = [], defaultdict(set)
    for k, (_, _, para) in enumerate(allp):
        w = re.findall(r"\w+", para.lower())
        s = {" ".join(w[i:i + 5]) for i in range(len(w) - 4)}
        sh.append(s)
        for x in s:
            index[x].add(k)
    dropk = set()
    for k, (_, _, para) in enumerate(allp):
        s = sh[k]
        if len(s) < 6:
            continue
        hits = Counter(j for x in s for j in index[x] if j != k and j not in dropk)
        for j, c in hits.items():
            lj = len(allp[j][2])
            if (lj > len(para) or (lj == len(para) and j < k)) and c >= 0.8 * len(s):
                dropk.add(k)
                d.drop["duplicate"].append(para)
                break
    gone = {(allp[k][0], allp[k][1]) for k in dropk}
    for ai, a in enumerate(d.articles):
        a["paras"] = [para for pi, para in enumerate(a["paras"]) if (ai, pi) not in gone]
    d.articles = [a for a in d.articles if a["paras"]]
    return d, body


def review_entry(r, d, npages, scanned, kept, bio_words, removed):
    """Status for one document: OK, or CHECK with the reason."""
    rem = {k: v for k, v in removed.items() if k != "superscript"}
    total = kept + bio_words + sum(rem.values())
    pct = 100 * kept / max(1, total)
    why = []
    if kept < 200:
        why.append("almost no text kept")
    elif pct < 70:
        why.append(f"only {pct:.0f}% of the text kept")
    if rem.get("front_matter", 0) > 0.25 * max(1, total):
        why.append("many pages removed as contents/cover/copyright pages")
    if rem.get("duplicate", 0) > 0.10 * max(1, total):
        why.append("a lot removed as repeated text")
    if rem.get("notes", 0) > 0.30 * max(1, total):
        why.append("a lot removed as endnotes")
    big = max(rem, key=rem.get) if rem else ""
    ex = [x for x in d.drop.get(big, []) if x != "(note number)"][:2] if big else []
    a0 = d.articles[0] if d.articles else {"paras": []}
    return {"doc": r["doc_id"], "title": r["title"] or r["doc_id"], "cat": r["category"], "pages": npages,
            "ocr": scanned, "pct": pct, "kept": kept, "why": why, "big": big, "big_words": rem.get(big, 0),
            "examples": ex, "start": "\n\n".join(a0["paras"])[:500]}


def review_text(entries):
    n_check = sum(1 for e in entries if e["why"])
    out = ["# USI cleaning check\n\n",
           "**How to read this:** look at the *Status* column. **OK** = nothing to do. **CHECK** = open that "
           "document's section further down; it shows what was removed and how the cleaned text starts. "
           "The full cleaned text of any document is in `data/usi/clean/<document>.txt`.\n\n",
           f"**Result: {len(entries) - n_check} OK, {n_check} to check.**\n\n",
           "| # | Document | Section | Pages | Text kept | Status |\n|---|---|---|---|---|---|\n"]
    for i, e in enumerate(entries, 1):
        status = "OK" if not e["why"] else "**CHECK**: " + "; ".join(e["why"])
        out.append(f"| {i} | {e['title'][:70]} | {e['cat']}{' (scan)' if e['ocr'] else ''} | {e['pages']} | "
                   f"{e['pct']:.0f}% | {status} |\n")
    checks = [e for e in entries if e["why"]]
    if checks:
        out.append("\n---\n\n## Documents to check\n")
        for i, e in enumerate(entries, 1):
            if not e["why"]:
                continue
            out.append(f"\n### #{i} {e['title'][:90]}\n\n")
            out.append(f"- **Why:** {'; '.join(e['why'])}\n")
            if e["big"]:
                out.append(f"- **Most removed as** `{e['big']}` ({e['big_words']} words), for example:\n")
                for x in e["examples"]:
                    out.append(f"  - `{x[:150]}`\n")
                out.append("- **Question for you:** is that real article text (then tell me) or junk (then it is fine)?\n")
            out.append(f"- **Cleaned text starts with:**\n\n> {e['start'][:400].replace(chr(10), ' ')}\n")
    ok = [e for e in entries if not e["why"] and e["start"]]
    if ok:
        e = ok[0]
        out.append(f"\n---\n\n## Spot check: one OK document\n\n**{e['title'][:90]}** ({e['cat']}). "
                   f"Does this read like normal article text, without page numbers or references mixed in?\n\n"
                   f"> {e['start'].replace(chr(10), ' ')}\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="3 documents per section")
    ap.add_argument("--only", help="comma-separated doc ids")
    ap.add_argument("--force", action="store_true", help="redo documents already cleaned")
    args = ap.parse_args()

    rows = read_sources()
    if args.only:
        want = set(args.only.split(","))
        rows = [r for r in rows if r["doc_id"] in want]
    elif args.pilot:
        by = defaultdict(list)
        for r in rows:
            by[r["category"]].append(r)
        rng = random.Random(7)
        rows = [r for c in sorted(by) for r in rng.sample(by[c], min(3, len(by[c])))]
    CLEAN.mkdir(parents=True, exist_ok=True)
    entries = []                           # one per cleaned document, for review.md
    tot = Counter()
    for r in tqdm(rows, desc="clean"):
        out = CLEAN / f"{r['doc_id']}.json"
        if out.exists() and not args.force and not args.pilot and '"error"' not in out.read_text(encoding="utf-8")[:300]:
            continue                                   # already cleaned (documents that failed are tried again)
        try:
            src, scanned = ocr_if_needed(RAW_PDFS / r["file"], r["doc_id"])
            pages = read_pages(src)
            d, body = clean_doc(pages, scanned)
        except Exception as e:
            tqdm.write(f"[error] {r['doc_id']}: {e}")
            out.write_text(json.dumps({"doc_id": r["doc_id"], "error": str(e)}), encoding="utf-8")
            continue
        kept = sum(len(p.split()) for a in d.articles for p in a["paras"])
        removed = {k: sum(len(x.split()) for x in v) for k, v in d.drop.items()}
        bio_words = sum(len(a["bio"].split()) for a in d.articles)
        stats = {"pages": len(pages), "body_size": body, "articles": len(d.articles), "words_kept": kept,
                 "words_moved_to_bio": bio_words, "words_removed": removed}
        tot["kept"] += kept
        tot["bio"] += bio_words
        for k, v in removed.items():
            tot[k] += v
        rec = {"doc_id": r["doc_id"], "category": r["category"], "title": r["title"], "author": r.get("author", ""),
               "date": r["date"],
               "url": r["url"], "scanned": scanned, "articles": d.articles, "stats": stats}
        out.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        with (CLEAN / f"{r['doc_id']}.txt").open("w", encoding="utf-8") as f:
            for a in d.articles:
                f.write(f"### {a['title'] or r['title']}\n" + (f"Author: {a['author']}\n" if a["author"] else "") +
                        (f"Bio: {a['bio']}\n" if a["bio"] else "") + "\n" + "\n\n".join(a["paras"]) + "\n\n")
        entries.append(review_entry(r, d, len(pages), scanned, kept, bio_words, removed))
    if args.pilot or args.only:
        (USI / "review.md").write_text(review_text(entries), encoding="utf-8")
        print(f"Review: {USI / 'review.md'}")
    if tot:
        allw = sum(tot.values())
        print(f"Words kept {tot['kept']} ({100 * tot['kept'] / max(1, allw):.1f}%), moved to bio {tot['bio']}, removed: "
              + ", ".join(f"{k} {v}" for k, v in tot.items() if k not in ('kept', 'bio')))


if __name__ == "__main__":
    main()
