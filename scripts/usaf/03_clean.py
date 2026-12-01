"""
STEP 3 - Clean + structure. Reads data/usaf/raw_pages/<doc>.jsonl and writes:

    data/usaf/clean/<doc>.json   structured: metadata, chapters/sections/paragraphs,
                                 glossary (acronyms + terms), stats, warnings
    data/usaf/clean/<doc>.txt    the same thing as readable text, for eyeballing
    data/usaf/trace/<doc>.json   for every raw line: kept, or the reason it was removed
    data/usaf/clean/_stats.csv   one row per document: sizes, % removed, warnings

Principle: REMOVE ONLY WHAT IS KNOWN NOISE, KEEP ALL CONTENT. Content before
Chapter 1 (purpose/scope, foreword, preface, terms explained, summary of
changes) is kept, in a "Front Matter" chapter. Only the administrative lines
(cover-page title block, ACCESSIBILITY/RELEASABILITY/OPR/Certified by/...,
memo letterhead) and the table of contents are removed.

Steps, in order:
    A. normalise characters          (ligatures, odd quotes, symbol-font bullets)
    B. body font size + text width   (to recognise headings)
    C. running headers/footers, page numbers, footnotes, "Last updated" lines
    D. tables -> clean row-by-row text (merged cells de-duplicated, form grids reduced)
    E. table of contents / list of figures
    F. where the body starts -> lines before it form the front matter zone
    G. glossary (Attachment 1 / GLOSSARY) cut out and parsed into acronym/term pairs
    H. rebuild paragraphs            (wrapped lines, hyphen splits, bullets, page breaks)
    I. drop administrative paragraphs + standard boilerplate sentences + junk
    J. chapters and sections
    K. metadata                      (title, date, parent publication for memos)

Run:
    python scripts/usaf/03_clean.py --pilot
    python scripts/usaf/03_clean.py
    python scripts/usaf/03_clean.py --only afi10-401
Options:
    --keep-tier-tags   keep "(T-1)" style waiver-tier tags (default: strip them)
    --drop-tables      drop tables instead of keeping them as text
"""
from __future__ import annotations

import argparse
import csv
import html as htmllib
import json
import re
import unicodedata
from collections import Counter, defaultdict

from tqdm import tqdm

from common import CLEAN, RAW_PAGES, TRACE, parse_name, read_jsonl, selected_docs

MONTHS = ("january|february|march|april|may|june|july|august|september|"
          "october|november|december")
DATE_RE = re.compile(rf"\b(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}|(?:{MONTHS})\s+\d{{1,2}},?\s+\d{{4}}|(?:{MONTHS})\s+\d{{4}})\b", re.I)
PAGE_NUM_RE = re.compile(r"^(page\s*)?(\d{1,4}|[ivxlc]{1,7})(\s*(of|/)\s*\d{1,4})?$", re.I)
# NATO-style page labels in the margins: "Lex-4", "C-2" (page numbers) and
# "Annex C to" / "Lexicon to" (running header above the publication name).
PAGE_LABEL_RE = re.compile(r"^(lex|lexicon|[A-Z]{1,2})\s?-\s?\d{1,3}$", re.I)
RUNNING_TO_RE = re.compile(r"^(annex|appendix|lexicon|attachment|enclosure|chapter)\b[\w .\-]{0,12}\bto$", re.I)
CLASSIF_RE = re.compile(r"^((nato|nato/pfp|nato/eapc)\s+)?(unclassified|uclassified|unclassifed|cui|controlled unclassified information)$", re.I)
DOTS_RE = re.compile(r"(\.\s?){5,}\s*[\divxlcA-Z\-]{0,6}\s*$|\.{3}\s*\d{1,3}\s*$|(\s\.){4,}|…{2,}|(_\s?){8,}\s*\d*\s*$")
NUMISH_RE = re.compile(r"^([\divxlc]{1,4}|[A-Z]?\d{1,3}(\.\d{1,3})*\.?|[A-Z]\d+(\.\d+)*\.?)$", re.I)
TOC_HEAD_RE = re.compile(r"^\s*((table of )?contents|catalog of doctrine topics|list of (figures|tables))\s*$", re.I)
CHAPTER_RE = re.compile(r"^(chapter|part|appendix|annex)\s+(\d+|[ivx]+|[A-Z]|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b\.?\s*[—–:\-]?\s*(.*)$", re.I)
CHAPTER1_RE = re.compile(r"^(chapter|part)\s+(1|i|one)\b\.?\s*([—–:\-]|$|[A-Z])", re.I)
ATTACH_RE = re.compile(r"^attachment\s+(\d+)\b\.?\s*[—–:\-]?\s*(.*)$", re.I)
SECTION_RE = re.compile(r"^section\s+\d+[a-z]?\s*[—–:\-]\s*\S", re.I)
STRUCT_RE = re.compile(r"^(chapter|part|attachment|section|appendix|annex)\s+\S+", re.I)
BACK_END_RE = re.compile(r"^(appendix|annex|attachment|chapter|part|glossary)\b", re.I)
CAPTION_RE = re.compile(r"^(figure|table)\s+[A-Z]?\d+([.\-]\d+)*\b", re.I)
FIG_CAPTION_RE = re.compile(r"^figure\s+[A-Z]?\d+([.\-]\d+)*\b", re.I)
NUMPARA_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,3})*)\.\s+(.*)$")
BULLET = "•"
PARA_START_RE = re.compile(
    r"^(\d{1,2}(\.\d{1,3})*\.|[A-Z]\d{1,2}(\.\d{1,3})+\.?|[a-z]\.|\(\d{1,2}\)|\([a-z]\)|[•▪■◦·\-–]|o(?=\s+[A-Z])|Table\s+[A\d]|Figure\s+[A\d]|"
    r"Chapter\s+\d|Attachment\s+\d|Section\s+\d|Note:|NOTE:|WARNING:|CAUTION:|\((Added|Change|Deleted)[^)]*\))\s*")
TIER_RE = re.compile(r"\s*\((?:T-[0-3])(?:\s*[/,]\s*T-[0-3])*\)")
SENT_END = tuple('.:;!?")\'')
GLOSS_START_RE = re.compile(r"glossary of references and supporting information|^attachment\s+1\s*[—–:\-]\s*(glossary|references and supporting)", re.I)
GLOSS_HEAD_RE = re.compile(r"^(part\s+([iv]+|\d+)\s*[—–\-:]\s*)?(glossary|abbreviations[, ]|acronyms|lexicon\b(?!\s+to$))", re.I)
GLOSS_SUB = [
    (re.compile(r"^(references|prescribed forms|adopted forms|forms adopted|forms prescribed|related publications|reference publications)\b", re.I), "skip"),
    (re.compile(r"(abbreviation|acronym|initialism|office symbol)", re.I), "acr"),
    (re.compile(r"^((lexicon|glossary)\s*[—–\-:,]?\s*)?(part\s+([iv]+|\d+)\s*[—–\-:]\s*)?(terms|definitions|definitons|terms and definitions)\b", re.I), "terms"),
]
BACK_MATTER_RE = re.compile(r"^(references|bibliography|suggested readings?|recommended readings?|endnotes|notes)$", re.I)
SIG_RE = re.compile(r"^[A-Z][A-Z.\-' ]+,\s*(?:Lt Gen|Maj Gen|Brig Gen|Gen|Col|SES|Colonel|General|Lieutenant General|Major General)\b.*$")
ACR_DASH_RE = re.compile(r"^(\S.{0,40}?)\s*[—–]\s*(.+)$")
ACR_SPACE_RE = re.compile(r"^([A-Z][A-Za-z0-9/&\-]{0,3}[A-Z0-9][A-Z0-9/&\-]{0,9})\s+([A-Za-z(][a-z].+)$")
TERM_DOT_RE = re.compile(r"^((?:\([A-Za-z ]+\)\s*)?[A-Z][A-Za-z0-9 ,/()'&\-]{1,80}?)\.\s+((?:\((?:joint|DOD|DoD|AF|USAF)\)\s*)?\S.+)$")
LOWER_DOT_RE = re.compile(r"^([a-z0-9][a-z0-9 ,/'&()\-]{1,80}?)\.\s+(\S.+)$")
TERM_DASH_RE = re.compile(r"^((?:\([A-Za-z ]+\)\s*)?[^—–]{2,90}?)\s*[—–]\s*(.+)$")
DROP_LINE_RE = re.compile(r"^(last updated:.*|last reviewed:.*|click here.*|return to top.*|[_\-=]{10,}|\(?(this page )?(is )?intentionally (left )?blank\.?\)?)$", re.I)
FOOTNOTE_START_RE = re.compile(r"^\d{1,3}\s+\S")
FN_MARK_RE = re.compile(r"(?<=[A-Za-z)\"'])([.,;:])\d{1,3}(?=\s|$)")

# Administrative paragraphs (dropped when they are in the front-matter zone,
# memo letterhead anywhere before the body).
ADMIN_PARA_RE = re.compile(
    r"^((accessibility|releasability|releasibility|opr|certified by|supersedes|pages)\b|compliance with this publication|"
    r"by (the )?order of|(distribution|from|subject|references?|attachments?|notice)\s*:|memorandum for|"
    r"department of (the )?air force\s*$|(by order of )?(the )?secretary of the air force\s*$|headquarters\b.{0,60}$|washington,? d\.?c|this publication is available)", re.I)

# Standard sentences printed in nearly every AF publication. They teach the
# model nothing about the subject and would be memorised verbatim, so they are
# removed wherever they occur.
BOILERPLATE_SENTENCES = [re.compile(p, re.I) for p in [
    r"ensure (that )?all records (created|generated|maintained) as a result of processes",
    r"maintain and dispose of records created as a result of",
    r"^submit (recommended )?changes (and questions )?(about this publication )?to\b",
    r"refer recommended changes and questions about this publication",
    r"route (af|daf) (form|imt)s? 847",
    r"this publication may (not )?be supplemented",
    r"requests? for waivers must be (submitted|processed)",
    r"the authorities to waive (wing|unit)",
    r"identified with a tier \(\"?t-0",
    r"use of the name or mark of any specific manufacturer",
    r"compliance with this publication is mandatory",
    r"see attachment 1 for a glossary",
    r"publications and forms are available (for downloading|on the e-publishing)",
    r"there are no releasa?b?i?l?ity restrictions",
    r"this publication applies to .{0,40}unless otherwise (noted|stated)",
    r"disposed of in accordance with (the )?(air force )?records disposition schedule",
    r"the doctrine in this document is authoritative but not directive",
]]


# --------------------------------------------------------------------------- A
def norm_chars(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    # symbol-font bullets (Wingdings/Symbol, private use area) -> "•"
    s = re.sub("[\ue000-\uf8ff\x80-\x9f]", BULLET, s)
    s = re.sub(r"(?<=[A-Za-z0-9/)])X{4}(?=\s)", " —", s)
    s = re.sub(r"^o\s+(?=[A-Z(])", BULLET + " ", s)
    s = re.sub(r"(?:^|(?<=\s))μ(?=\s+[A-Z(•μ]|$)", BULLET, s)       # Symbol-font bullet read as "μ"
    s = re.sub(rf"{BULLET}(\s*{BULLET})+(?=\s*[A-Za-z0-9(])", BULLET, s)  # "• • Item" -> "• Item"                 # "o Item" bullets          # "DISAXXXX Defense..." separators
    s = s.replace("­", "").replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"').replace("•", BULLET)
    s = re.sub(r"[ \t ]+", " ", s).strip()
    s = re.sub(rf"\s*{BULLET}\s*", f" {BULLET} ", s).strip()
    return s


def margin_key(t: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"\d+", "#", t.lower()))


# --------------------------------------------------------------------------- D
def table_rows(tb) -> list[list[str]]:
    """Rows from step 2 (new format), or parsed back from markdown (old format)."""
    if "rows" in tb:
        return [[c or "" for c in r] for r in tb["rows"]]
    rows = []
    for line in htmllib.unescape(htmllib.unescape(tb.get("md", ""))).splitlines():
        line = line.strip()
        if not line.startswith("|") or re.match(r"^\|(\s*:?-+:?\s*\|)+$", line):
            continue
        rows.append([c for c in line.strip("|").split("|")])
    return rows


def linearize_table(tb):
    """
    Turn a detected table into training text. Returns (kind, [texts]):
      ("para",  [...])  the "table" is really a boxed text block -> paragraphs
      ("table", [text]) one text block, one line per row
      (None, [])        nothing worth keeping (empty / pure form grid)
    - merged cells repeat their text in every spanned column: de-duplicated
    - identical repeated rows (headers repeated by merged cells) dropped
    - in wide form-like grids (8+ columns: training records, checklists)
      short codes (A, 3c, X, -) are dropped and only the text is kept
    """
    raw = table_rows(tb)
    if not raw:
        return None, []
    ncols = max(len(r) for r in raw)
    formlike = ncols >= 8
    rows, prev = [], None
    for r in raw:
        cells = []
        for c in r:
            c = htmllib.unescape(htmllib.unescape(c))
            c = re.sub(r"<br\s*/?>|\n", " ", c).replace("**", "")
            c = re.sub(r"^_+|_+$", "", c)
            c = norm_chars(c)
            if re.fullmatch(r"Col\d+", c):
                c = ""
            if c and cells and c == cells[-1]:
                continue                          # horizontally merged cell
            if c:
                cells.append(c)
        if formlike:
            cells = [c for c in cells if len(c) > 3 or re.search(r"[a-z]{3}", c)]
        if not cells or cells == prev:
            continue
        rows.append(cells)
        prev = cells
    if not rows:
        return None, []
    maxc = max(len(r) for r in rows)
    avg = sum(len(c) for r in rows for c in r) / sum(len(r) for r in rows)
    if maxc <= 2 and avg >= 80:                   # a boxed text block, not a table
        return "para", [c for r in rows for c in r]
    header = rows[0] if len(rows) > 2 and len(rows[0]) >= 2 and all(len(c) <= 60 for c in rows[0]) else None
    lines = []
    for r in rows[1:] if header else rows:
        if header and len(r) == len(header):
            lines.append("; ".join(f"{h}: {v}" for h, v in zip(header, r)))
        else:
            lines.append(" | ".join(r))
    if header:
        lines.insert(0, "Columns: " + " | ".join(header))
    text = "\n".join(lines)
    if sum(c.isalpha() for c in text) < 30:
        return None, []
    return "table", [text]


def clean_doc(doc_id: str, family: str, keep_tier: bool, drop_tables: bool, title_override: str = "",
              pub_id_override: str = "") -> dict:
    pages = read_jsonl(RAW_PAGES / f"{doc_id}.jsonl")
    npages = len(pages)
    L = []
    for pg in pages:
        for ln in pg["lines"]:
            t = norm_chars(ln["t"])
            if t:
                L.append({**ln, "t": t, "page": pg["page"], "h": pg["h"], "w": pg.get("w", 612),
                          "status": "keep", "zone": "body"})
    # Broken ligatures: some PDFs (e.g. the Indian Navy book) lose the "Th"
    # ligature and split "fi"/"fl"/"ff" from the rest of the word: "Te authors",
    # "fi rst", "offi cers", "diff erent". Repaired only in documents where this
    # happens a lot, so normal documents are untouched.
    joined = " ".join(x["t"] for x in L)
    lig_fix = len(re.findall(r"\b(fi|fl) [a-z]|\bT e\b|\bTe [a-z]", joined)) >= max(30, 0.2 * len({x["page"] for x in L}))
    vocab = set(re.findall(r"[a-z]{4,}", joined.lower())) if lig_fix else set()
    th = {"Te": "The", "Tey": "They", "Tese": "These", "Tis": "This", "Tus": "Thus", "Tere": "There",
          "Terefore": "Therefore", "Tird": "Third", "Tose": "Those", "Teir": "Their", "Tereafter": "Thereafter"}

    def fix_lig(t: str) -> str:
        t = re.sub(r"\bT (?=[a-z])", "Th", t)                                  # "T e" -> "The"
        t = re.sub(r"\b(" + "|".join(th) + r")\b", lambda m: th[m.group(1)], t)
        t = re.sub(r"(fi|fl) (?=[a-z])", r"\1", t)                             # "fi rst" -> "first"
        return re.sub(r"\b([A-Za-z]*ff) ([a-z]+)",                             # "diff erent" -> "different"
                      lambda m: m.group(1) + m.group(2) if (m.group(1) + m.group(2)).lower() in vocab
                      else m.group(0), t)
    if lig_fix:
        for x in L:
            x["t"] = fix_lig(x["t"])
    # Drop caps: the big first letter of a section ("T" + "he United States")
    # is a separate text object. Glue it onto the first line next to it.
    drop = set()
    for k, x in enumerate(L):
        if len(x["t"]) == 1 and x["t"].isupper() and x["s"] >= 20:
            cands = [y for y in L if y is not x and y["page"] == x["page"] and y["s"] < 0.6 * x["s"]
                     and -12 <= y["x0"] - x["x1"] < 40 and x["y0"] - 6 <= y["y0"] <= x["y1"]
                     and y["t"][:1].islower()]
            if cands:
                y = min(cands, key=lambda c: c["y0"])
                gap = y["x0"] - x["x1"]
                y["t"] = x["t"] + ("" if gap > -3 else " ") + y["t"]
                drop.add(k)
    if drop:
        L = [x for k, x in enumerate(L) if k not in drop]
    # A list marker printed as its own text object ("1." / "•" / "a.") sits on
    # the same baseline as its text: join them into one line.
    merged = []
    for x in L:
        pv = merged[-1] if merged else None
        if (pv and pv["page"] == x["page"] and abs(pv["y0"] - x["y0"]) < 3 and x["x0"] > pv["x1"]
                and re.fullmatch(r"([\divxlc]{1,3}|[a-zA-Z]|[A-Z]?\d{1,2}(\.\d{1,3})*)[.)]|[•\-–o]", pv["t"])):
            joined = x["t"] if pv["t"] == BULLET and x["t"].startswith(BULLET) else pv["t"] + " " + x["t"]
            pv.update({"t": joined, "x1": x["x1"], "s": x["s"], "b": x["b"]})
            continue
        merged.append(x)
    L = merged
    raw_chars = sum(len(x["t"]) for x in L)
    warnings = []
    if raw_chars < 200:
        return {"doc_id": doc_id, "error": "no text (scanned? run 02_extract.py --ocr)",
                "stats": {"raw_chars": raw_chars}, "warnings": ["no text extracted"]}

    by_page = defaultdict(list)
    for i, x in enumerate(L):
        by_page[x["page"]].append(i)

    # ----------------------------------------------------------------------- B
    size_chars = Counter()
    for x in L:
        size_chars[x["s"]] += len(x["t"])
    body = size_chars.most_common(1)[0][0]
    rights = sorted(x["x1"] for x in L if abs(x["s"] - body) < 0.6 and len(x["t"]) > 40)
    body_right = rights[int(len(rights) * 0.9)] if rights else 540
    body_lines = [x for x in L if abs(x["s"] - body) < 0.6]
    bold_ratio = sum(len(x["t"]) for x in body_lines if x["b"]) / max(sum(len(x["t"]) for x in body_lines), 1)
    bold_is_heading = bold_ratio < 0.3        # in bold-heavy documents bold means nothing

    def is_heading_line(x) -> bool:
        t = x["t"]
        words = len(t.split())
        if len(t) > 110 or t.endswith((",", ";")) or t[:1].islower() or t.startswith(BULLET):
            return False
        if CAPTION_RE.match(t):
            return False                     # "Figure 2.1. ..." / "Table 3.4. ..." are captions
        full_width = x["x1"] >= body_right - 25
        if x["s"] >= body + 1.0 and words <= 20:
            return True
        if bold_is_heading and x["b"] and words <= 14 and not full_width and not t.endswith("."):
            return True
        if t.isupper() and 1 <= words <= 12 and not full_width and sum(c.isalpha() for c in t) >= 4:
            return True
        return False

    # ----------------------------------------------------------------------- C
    # Running headers/footers: text (digits ignored) repeating in the page
    # margins on many pages. Structural lines ("Chapter 3") are never headers,
    # even when every chapter starts at the top of a page.
    cand = defaultdict(list)
    for p, idxs in by_page.items():
        idxs_sorted = sorted(idxs, key=lambda i: L[i]["y0"])
        edge = set(idxs_sorted[:2] + idxs_sorted[-2:])
        for i in idxs_sorted:
            x = L[i]
            if i in edge or x["y0"] < 0.08 * x["h"] or x["y1"] > 0.92 * x["h"]:
                cand[margin_key(x["t"])].append(i)
    thresh = max(3, 0.25 * npages) if npages > 4 else 2
    for key, idxs in cand.items():
        pages_with = len({L[i]["page"] for i in idxs})
        for i in idxs:
            t = L[i]["t"]
            label = pages_with >= 2 and (PAGE_LABEL_RE.match(t) or RUNNING_TO_RE.match(t))
            if STRUCT_RE.match(t) and not PAGE_NUM_RE.match(t) and not label:
                continue
            if pages_with >= thresh or PAGE_NUM_RE.match(t) or CLASSIF_RE.match(t) or label:
                L[i]["status"] = "header_footer"
    for x in L:
        if CLASSIF_RE.match(x["t"]):
            x["status"] = "header_footer"
        elif x["status"] == "keep" and DROP_LINE_RE.match(x["t"]):
            x["status"] = "boilerplate"
    # Footnotes: small-font block in the lower part of a page starting with a number.
    for p, idxs in by_page.items():
        in_fn = False
        for i in sorted(idxs, key=lambda i: L[i]["y0"]):
            x = L[i]
            small = x["s"] <= body - 1.0
            if not in_fn and small and x["y0"] > 0.55 * x["h"] and FOOTNOTE_START_RE.match(x["t"]):
                in_fn = True
            if in_fn and small and x["status"] == "keep":
                x["status"] = "footnote"

    # ----------------------------------------------------------------------- C3
    # Figures: an area covered by drawings/images that has a "Figure x" caption
    # inside it or right next to it (within ~40pt above/below) is a figure.
    # The labels inside it are dropped; the caption is kept. Areas without a
    # Figure caption (tables, boxed text, quote boxes) are not touched.
    for pg in pages:
        idxs = by_page[pg["page"]]
        for fx0, fy0, fx1, fy1 in pg.get("figs", []):
            def overlaps_x(x):
                return min(x["x1"], fx1) - max(x["x0"], fx0) > 0
            caps = [i for i in idxs if FIG_CAPTION_RE.match(L[i]["t"]) and overlaps_x(L[i])
                    and fy0 - 40 <= L[i]["y0"] <= fy1 + 40]
            if not caps:
                continue
            inside = [i for i in idxs if L[i]["status"] == "keep"
                      and fx0 - 3 <= (L[i]["x0"] + L[i]["x1"]) / 2 <= fx1 + 3
                      and fy0 - 3 <= (L[i]["y0"] + L[i]["y1"]) / 2 <= fy1 + 3]
            # Diagram labels are fragments (1-4 words per line). If half or more of
            # the text inside is in lines of 6+ words, it is a text panel / boxed
            # text with a Figure caption (e.g. AFH 14-133 technique boxes): keep it.
            text_in = [i for i in inside if not FIG_CAPTION_RE.match(L[i]["t"])]
            long_chars = sum(len(L[i]["t"]) for i in text_in if len(L[i]["t"].split()) >= 6)
            if long_chars >= 0.5 * max(sum(len(L[i]["t"]) for i in text_in), 1):
                continue
            keep_cap = set()
            for c in caps:                           # caption + its wrapped continuation lines
                keep_cap.add(c)
                last = L[c]
                for j in sorted(idxs, key=lambda j: L[j]["y0"]):
                    x = L[j]
                    lh = max(last["y1"] - last["y0"], 1)
                    if (x["y0"] > last["y0"] and 0 <= x["y0"] - last["y1"] < 0.8 * lh
                            and abs(x["s"] - L[c]["s"]) < 0.6 and overlaps_x(x) and len(keep_cap) < 4):
                        keep_cap.add(j)
                        last = x
            for i in inside:
                if i not in keep_cap:
                    L[i]["status"] = "figure"

    # ----------------------------------------------------------------------- D
    table_blocks = {}                     # anchor line index -> (kind, [texts])
    for pg in pages:
        if pg["page"] == 1:
            continue          # cover page: boxed title blocks are not tables; cover rules handle them
        for tb in pg.get("tables", []):
            x0, y0, x1, y1 = tb["bbox"]
            inside = [i for i in by_page[pg["page"]]
                      if x0 - 2 <= (L[i]["x0"] + L[i]["x1"]) / 2 <= x1 + 2
                      and y0 - 2 <= (L[i]["y0"] + L[i]["y1"]) / 2 <= y1 + 2
                      and L[i]["status"] == "keep"]
            if not inside:
                continue
            if any(L[i]["status"] == "figure" for i in by_page[pg["page"]]
                   if x0 - 2 <= (L[i]["x0"] + L[i]["x1"]) / 2 <= x1 + 2
                   and y0 - 2 <= (L[i]["y0"] + L[i]["y1"]) / 2 <= y1 + 2):
                continue          # a diagram also detected as a "table": already handled as a figure
            kind, texts = linearize_table(tb)
            if kind == "para" or (kind == "table" and not drop_tables):
                for i in inside:
                    L[i]["status"] = "table"
                table_blocks[inside[0]] = (kind, texts)
            elif kind is None:
                for i in inside:
                    L[i]["status"] = "table"   # empty grid / form: drop its debris

    # ----------------------------------------------------------------------- E
    # TOC pages: headed "Contents"/"Catalog of doctrine topics", or with many
    # dot-leader lines. On such a page, entry lines (numbers, dotted titles,
    # short titles) are removed; if the real Chapter 1 starts lower on the
    # same page, removal stops there.
    toc_pages = set()
    for p, idxs in by_page.items():
        live = [i for i in idxs if L[i]["status"] == "keep"]
        if not live:
            continue
        dotted = sum(1 for i in live if DOTS_RE.search(L[i]["t"]))
        if (dotted >= 3 and dotted >= 0.12 * len(live)) or any(TOC_HEAD_RE.match(L[i]["t"]) for i in live[:5]):
            toc_pages.add(p)
    # Removal starts where the TOC starts on the page (its heading, or the
    # first dotted entry plus the entry lines just above it). Anything above
    # that point - e.g. the purpose paragraph on a cover page that also holds
    # the start of the TOC - is left alone.
    ENTRY_RE = re.compile(r"^(chapter|attachment|section|part|table|figure|appendix|annex)\b|^[A-Z]?\d", re.I)
    for p in sorted(toc_pages):
        live = [i for i in by_page[p] if L[i]["status"] == "keep"]
        k0 = next((k for k, i in enumerate(live) if TOC_HEAD_RE.match(L[i]["t"])), None)
        if k0 is None:
            k0 = next((k for k, i in enumerate(live) if DOTS_RE.search(L[i]["t"])), len(live))
            for _ in range(4):                            # entry lines just above the first dots
                if k0 == 0:
                    break
                t_up = L[live[k0 - 1]]["t"]
                if len(t_up.split()) < 12 and (ENTRY_RE.match(t_up) or NUMISH_RE.match(t_up)):
                    k0 -= 1
                else:
                    break
        for k, i in enumerate(live):
            if k < k0:
                continue
            t = L[i]["t"]
            if CHAPTER1_RE.match(t) and not DOTS_RE.search(t):
                nxt = [L[j]["t"] for j in live[k + 1:k + 5]]
                if any(len(n.split()) >= 10 and not DOTS_RE.search(n) for n in nxt):
                    break                              # body starts here
            if len(t.split()) >= 14 and not DOTS_RE.search(t):
                continue
            L[i]["status"] = "toc"
    for x in L:
        if x["status"] == "keep" and DOTS_RE.search(x["t"]):
            x["status"] = "toc"

    live = [i for i, x in enumerate(L) if x["status"] == "keep"]

    # ----------------------------------------------------------------------- F
    # Where does the body start? Lines before it are the FRONT zone: its
    # administrative lines are removed later, its content is kept.
    def headingish(i):
        x = L[i]
        return is_heading_line(x) or x["b"] or x["t"].isupper() or len(x["t"].split()) <= 6

    start, subject = None, ""
    if family in ("directive", "doctrine", "generic"):
        for i in live:
            if CHAPTER1_RE.match(L[i]["t"]) and len(L[i]["t"]) < 90 and headingish(i):
                start = i
                break
    if start is None and family in ("directive", "memo", "generic"):
        for i in live:
            t = L[i]["t"]
            if re.match(r"^1\.(1\.)?\s+\S", t) and not ADMIN_PARA_RE.match(t):
                start = i
                break
    if family == "memo":
        subj_i = next((i for i in live if L[i]["t"].upper().startswith("SUBJECT:")), None)
        if subj_i is not None:
            k0 = live.index(subj_i)
            parts = [L[subj_i]["t"][8:].strip()]
            for j in live[k0 + 1:k0 + 4]:
                if (start is not None and j >= start) or re.match(r"^(references?:|1\.)", L[j]["t"], re.I):
                    break
                parts.append(L[j]["t"])
            subject = " ".join(parts).strip()
    if start is None:
        toc_idx = [i for i, x in enumerate(L) if x["status"] == "toc"]
        if toc_idx and toc_idx[-1] < 0.4 * len(L):
            start = next((i for i in live if i > toc_idx[-1]), None)
    if start is None:                                   # no structure: page 1 is the cover
        start = next((i for i in live if L[i]["page"] > 1), live[0] if live else 0)
    for i in live:
        if i < start:
            L[i]["zone"] = "front"
    front_pages = {L[i]["page"] for i in live if i < start}
    for p in front_pages:
        pl = [i for i in by_page[p] if L[i]["status"] == "keep" and L[i]["zone"] == "front"]
        # cover / title / signature pages: no real sentence on the page
        if p == 1:
            # Cover page: drop the title block and short admin lines, but keep
            # every line that belongs to a sentence (a long line, a line ending
            # in "." or ":", a line ending in "," / ";" that starts a sentence,
            # or a short line that directly continues the previous kept line).
            prev_keep = None
            for i in pl:
                x, t = L[i], L[i]["t"]
                w = len(t.split())
                keep = w >= 10 or t.endswith((".", ":")) or (w >= 6 and t.endswith((",", ";")))
                if not keep and prev_keep is not None:
                    px = L[prev_keep]
                    gap = x["y0"] - px["y1"]
                    if -2 <= gap < 0.8 * max(px["y1"] - px["y0"], 1) and \
                            (len(px["t"].split()) >= 10 or px["t"].endswith((",", ";", "-"))):
                        keep = True
                if keep:
                    prev_keep = i
                else:
                    L[i]["status"] = "front_matter"
                    prev_keep = None
        elif not any(len(L[i]["t"].split()) >= 10 for i in pl):
            for i in pl:                       # title / signature pages: no real sentence
                L[i]["status"] = "front_matter"
    if family == "memo":                                # letterhead: all of it goes
        for i in live:
            if i < start:
                L[i]["status"] = "front_matter"
    live = [i for i in live if L[i]["status"] == "keep"]
    front_n = sum(1 for i in live if L[i]["zone"] == "front")
    if npages > 10 and front_n > 0.35 * max(len(live), 1):
        warnings.append(f"{front_n / len(live):.0%} of lines are before the body start - check")

    # ----------------------------------------------------------------------- G
    # Glossary: the LAST "GLOSSARY OF REFERENCES AND SUPPORTING INFORMATION"
    # (the first ones are TOC / cross-references), or a "GLOSSARY" heading in
    # the last 40% for doctrine. Runs until the next Attachment.
    g_start = None
    for k in range(len(live) - 1, -1, -1):
        i = live[k]
        if GLOSS_START_RE.search(L[i]["t"]) and len(L[i]["t"]) < 120:
            prev = L[live[k - 1]]["t"] if k else ""
            g_start = live[k - 1] if ATTACH_RE.match(prev) else i
            break
    if g_start is None and live:
        cut = live[int(len(live) * 0.6)]
        for i in live:
            if i > cut and is_heading_line(L[i]) and GLOSS_HEAD_RE.match(L[i]["t"]):
                g_start = i
                break
    # A document that IS a glossary (e.g. AFDD 1-2, the Air Force dictionary):
    # the GLOSSARY heading comes early and the list fills most of the document.
    whole_doc = False
    if g_start is None and live:
        g_start = next((i for i in live if is_heading_line(L[i]) and GLOSS_HEAD_RE.match(L[i]["t"])), None)
        whole_doc = g_start is not None
    g_end = None
    glossary = {"acronyms": [], "terms": []}
    if g_start is not None:
        for i in live:
            if i > g_start + 1 and ATTACH_RE.match(L[i]["t"]) and headingish(i) \
                    and not re.match(r"^attachment\s+1\b", L[i]["t"], re.I):
                g_end = i
                break
        g_idx = [i for i in live if i >= g_start and (g_end is None or i < g_end)]
        if whole_doc:
            parsed = parse_glossary([L[i] for i in g_idx])
            n_ent = len(parsed["acronyms"]) + len(parsed["terms"])
            if len(g_idx) > 0.5 * len(live) and n_ent >= 0.25 * len(g_idx):
                for i in g_idx:
                    L[i]["status"] = "glossary"
                glossary = parsed
                live = [i for i in live if L[i]["status"] == "keep"]
            # otherwise it was just a heading in the body: no glossary
        elif len(g_idx) > 0.5 * len(live) and len(live) > 200:
            warnings.append("glossary region looked too large - not treated as glossary")
        else:
            for i in g_idx:
                L[i]["status"] = "glossary"
            glossary = parse_glossary([L[i] for i in g_idx])
            live = [i for i in live if L[i]["status"] == "keep"]

    if family == "doctrine" and live:
        cut = live[int(len(live) * 0.7)]
        for i in live:
            if i > cut and is_heading_line(L[i]) and BACK_MATTER_RE.match(L[i]["t"]):
                for j in live:
                    if j <= i:
                        continue
                    if (g_start is not None and j >= g_start) or \
                            (BACK_END_RE.match(L[j]["t"]) and headingish(j) and len(L[j]["t"]) < 90):
                        break
                    L[j]["status"] = "back_matter"
                L[i]["status"] = "back_matter"
                break
        live = [i for i in live if L[i]["status"] == "keep"]

    for k, i in enumerate(live):
        if SIG_RE.match(L[i]["t"]):
            L[i]["status"] = "signature"
            for j in live[k + 1:k + 3]:
                if len(L[j]["t"]) < 70 and not PARA_START_RE.match(L[j]["t"]):
                    L[j]["status"] = "signature"
    live = [i for i in live if L[i]["status"] == "keep"]

    # ----------------------------------------------------------------------- H
    anchors = {i for i in table_blocks
               if L[i]["status"] == "table"
               and not (g_start is not None and i >= g_start and (g_end is None or i < g_end))}
    order = sorted(set(live) | anchors)
    paras, cur, prev = [], None, None

    def flush():
        nonlocal cur
        if cur:
            paras.append(cur)
        cur = None

    STOPW = {"and", "or", "the", "of", "to", "in", "for", "with", "a", "an", "by", "on", "that", "which", "as", "at", "is", "are"}

    def continues(x, nx):
        """True if line nx obviously continues the sentence of line x."""
        if nx is None or nx["page"] != x["page"]:
            return False
        lh = max(x["y1"] - x["y0"], 1)
        if nx["y0"] - x["y1"] > 0.9 * lh:
            return False
        last = x["t"].rstrip().split()[-1].lower() if x["t"].split() else ""
        return nx["t"][:1].islower() or last in STOPW or x["t"].endswith(",")

    for pos, i in enumerate(order):
        x = L[i]
        nxt = L[order[pos + 1]] if pos + 1 < len(order) and order[pos + 1] not in anchors else None
        if i in anchors:
            flush()
            kind, texts = table_blocks[i]
            for t in texts:
                paras.append({"text": t, "page": x["page"], "kind": kind, "bold": False, "zone": x["zone"]})
            prev = None
            continue
        t = x["t"]
        head = is_heading_line(x) and not continues(x, nxt)
        new = (cur is None or head or cur["kind"] == "heading" or PARA_START_RE.match(t)
               or x["zone"] != cur["zone"])
        if not new and x["zone"] == "front" and prev is not None:
            if ADMIN_PARA_RE.match(t):
                new = True                     # "RELEASABILITY: ..." starts its own paragraph
            elif (ADMIN_PARA_RE.match(cur["text"]) and t[:1].isupper()
                  and prev["x1"] < body_right - 45):
                new = True                     # admin line ended short; real text follows
        if not new and prev is not None and abs(x["s"] - prev["s"]) >= 1.0:
            new = True
        if not new and prev is not None and CAPTION_RE.match(cur["text"]):
            if prev["page"] != x["page"] or x["y0"] - prev["y1"] > 0.5 * max(prev["y1"] - prev["y0"], 1):
                new = True                     # a caption stands alone
        if not new and prev is not None:
            if prev["page"] == x["page"]:
                gap = x["y0"] - prev["y1"]
                lh = max(prev["y1"] - prev["y0"], 1)
                if gap > 0.7 * lh and cur["text"].endswith(SENT_END):
                    new = True
                # previous line stopped well short of the right margin after a
                # full stop -> it was the last line of its paragraph
                elif (prev["x1"] < body_right - 45 and cur["text"].endswith((".", "!", "?", ":", '."'))
                      and t[:1].isupper() and abs(x["s"] - body) < 0.6):
                    new = True
            elif cur["text"].endswith((".", "!", "?", ":")) and t[:1].isupper():
                new = True
        if new:
            flush()
            kind = "heading" if head else ("sidebar" if x["s"] <= body - 1.0 else "para")
            cur = {"text": t, "page": x["page"], "kind": kind, "bold": x["b"], "zone": x["zone"]}
        else:
            c = cur["text"]
            if c.endswith("-") and len(c) > 2 and c[-2].isalpha() and t[:1].islower():
                cur["text"] = c[:-1] + t
            else:
                cur["text"] = c + " " + t
        prev = x
    flush()

    # ----------------------------------------------------------------------- I
    kept, dropped, seen_blocks = [], [], set()
    for p in paras:
        key = re.sub(r"\W+", " ", p["text"].lower()).strip()
        if len(key) > 150:
            if key in seen_blocks:
                dropped.append({**p, "why": "repeat"})
                continue
            seen_blocks.add(key)
        t = p["text"]
        if p["kind"] != "table":
            if not keep_tier:
                t = TIER_RE.sub("", t)
            t = FN_MARK_RE.sub(r"\1", t)
            t = re.sub(r"\s+([.,;:])", r"\1", t)
            t = re.sub(r"\s{2,}", " ", t).strip()
            if p["zone"] == "front" and ADMIN_PARA_RE.match(t):
                dropped.append({**p, "why": "admin"})
                continue
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t)
            keep_s = [s for s in sents if not any(rx.search(s) for rx in BOILERPLATE_SENTENCES)]
            if len(keep_s) != len(sents):
                t = " ".join(keep_s).strip()
            body_t = re.sub(r"^[A-Z]?\d{1,2}(\.\d{1,3})*\.?\s*", "", t)
            letters = sum(c.isalpha() for c in body_t)
            words = len(t.split())
            if not t or letters < 0.45 * max(len(body_t), 1):
                dropped.append({**p, "text": t or p["text"], "why": "junk"})
                continue
            if words < 3 and p["kind"] != "heading" and not NUMPARA_RE.match(t) and not STRUCT_RE.match(t) \
                    and not CAPTION_RE.match(t):
                if kept and kept[-1]["kind"] in ("para", "sidebar") and kept[-1]["zone"] == p["zone"]:
                    kept[-1]["text"] += " " + t          # page-break fragment: re-attach
                else:
                    dropped.append({**p, "text": t, "why": "junk"})
                continue
        p["text"] = t
        kept.append(p)

    # ----------------------------------------------------------------------- J
    sections, chapter, sec = [], "", None

    def new_section(heading):
        nonlocal sec
        # A heading directly followed by another heading (sub-heading): join
        # them ("HEADING — Sub-heading") instead of losing the first one.
        if (sec is not None and not sec["paras"] and sec["heading"] and heading
                and sec["chapter"] == chapter and chapter != "Front Matter"):
            parts = sec["heading"].split(" — ") + [heading]
            sec["heading"] = " — ".join(parts[-2:])
            return
        sec = {"chapter": chapter, "heading": heading, "paras": []}
        sections.append(sec)

    def is_struct_heading(p):
        t = p["text"]
        return len(t) < 100 and (p["kind"] == "heading" or p["bold"] or t.isupper()
                                 or re.fullmatch(r"(chapter|attachment|part)\s+\S+\.?", t, re.I))

    in_front = True
    k = 0
    while k < len(kept):
        p = kept[k]
        t = p["text"]
        if in_front and p["zone"] == "front" and not sections:
            chapter = "Front Matter"
        if p["zone"] == "body" and in_front:
            in_front = False
            if chapter == "Front Matter":
                chapter = ""
                new_section("")
        textual = p["kind"] not in ("table",)
        m_ch = CHAPTER_RE.match(t) if textual and not RUNNING_TO_RE.match(t) else None
        m_at = ATTACH_RE.match(t) if textual else None
        if (m_ch or m_at) and is_struct_heading(p):
            label = t
            rest = (m_ch.group(3) if m_ch else m_at.group(2)).strip()
            if not rest and k + 1 < len(kept) and kept[k + 1]["kind"] == "heading":
                label = f"{t}—{kept[k + 1]['text']}"
                k += 1
            chapter = label
            new_section("")
            k += 1
            continue
        if textual and SECTION_RE.match(t) and is_struct_heading(p):
            new_section(t)
            k += 1
            continue
        m_num = NUMPARA_RE.match(t) if textual else None
        title = looks_like_title(m_num.group(2)) if m_num else ""
        if family in ("directive", "memo", "generic") and m_num and (m_num.group(1).count(".") == 0
                                                                     or (m_num.group(1).count(".") == 1 and title)):
            new_section(f"{m_num.group(1)}. {title}" if title else f"{m_num.group(1)}.")
            if title and len(m_num.group(2).strip()) <= len(title) + 1:
                k += 1
                continue
        elif p["kind"] == "heading":
            new_section(t)
            k += 1
            continue
        if sec is None:
            new_section("")
        sec["paras"].append({"text": t, "page": p["page"], "kind": p["kind"]})
        k += 1
    sections = [s for s in sections if s["paras"]]

    # ----------------------------------------------------------------------- K
    first_lines = [x for x in L if x["page"] <= 3]
    title = title_override or (subject if family == "memo" and subject else guess_title(first_lines, family))
    date_m = DATE_RE.search(" ".join(x["t"] for x in L if x["page"] <= 2))
    parent = ""
    if subject:
        pm = re.search(r"\b((?:DAF|AF)[A-Z]{0,6})\s?(\d{1,3}-\d{1,4}[A-Z]?)", subject)
        parent = f"{pm.group(1)} {pm.group(2)}" if pm else ""

    clean_chars = sum(len(p["text"]) for s in sections for p in s["paras"])
    gloss_chars = sum(len(e["term"]) + len(e["definition"]) for v in glossary.values() for e in v)
    status_count = Counter(x["status"] for x in L)
    removed = 1 - (clean_chars + gloss_chars) / max(raw_chars, 1)
    junk = sum(len(p["text"]) for p in dropped if p["why"] == "junk")
    if junk > 0.15 * max(clean_chars + junk, 1):
        warnings.append(f"{junk / (clean_chars + junk):.0%} of text dropped as junk - check trace")
    if npages > 6 and len(sections) < 3:
        warnings.append("very few sections detected")
    if family == "directive" and npages > 8 and not (glossary["acronyms"] or glossary["terms"]):
        warnings.append("no glossary entries parsed")
    if clean_chars < 500:
        warnings.append("very little clean text")
    if removed > 0.5:
        warnings.append(f"{removed:.0%} of raw text removed - check")

    info = parse_name(doc_id)
    trace = defaultdict(list)
    for x in L:
        st = x["status"]
        trace[x["page"]].append([x["t"], "front" if st == "keep" and x["zone"] == "front" else st])
    TRACE.mkdir(parents=True, exist_ok=True)
    (TRACE / f"{doc_id}.json").write_text(json.dumps(
        {"pages": trace, "dropped_paras": [f"[{p['why']}] {p['text'][:300]}" for p in dropped], "body_size": body},
        ensure_ascii=False), encoding="utf-8")

    if lig_fix:                     # table cells and words split across lines
        for sec in sections:
            sec["heading"] = fix_lig(sec["heading"])
            for p in sec["paras"]:
                p["text"] = fix_lig(p["text"])
    return {
        "doc_id": doc_id, "pub_id": pub_id_override or info["pub_id"], "prefix": info["prefix"],
        "type_name": info["type_name"], "family": family, "title": title,
        "date": date_m.group(1) if date_m else "", "subject": subject, "parent_pub": parent,
        "sections": sections, "glossary": glossary,
        "stats": {"pages": npages, "raw_chars": raw_chars, "clean_chars": clean_chars,
                  "glossary_chars": gloss_chars, "removed_pct": round(100 * removed, 1),
                  "sections": len(sections), "paras": sum(len(s["paras"]) for s in sections),
                  "tables": sum(1 for s in sections for p in s["paras"] if p["kind"] == "table"),
                  "front_chars": sum(len(p["text"]) for s in sections if s["chapter"] == "Front Matter" for p in s["paras"]),
                  "acronyms": len(glossary["acronyms"]), "terms": len(glossary["terms"]),
                  "dropped_paras": len(dropped),
                  **{f"lines_{k}": v for k, v in status_count.items()}},
        "warnings": warnings,
    }


SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


def smart_title(t: str) -> str:
    """Title-case an ALL-CAPS title but keep acronyms: '(CBRN)', 'AFSOF', 'SERE'."""
    out = []
    for k, w in enumerate(t.split()):
        core = re.sub(r"[^A-Za-z0-9]", "", w)
        if (w.startswith("(") and core.isupper()) or (core.isupper() and len(core) <= 5 and not core.isalpha()) \
                or re.search(r"\d", core):
            out.append(w)
        elif k and core.lower() in SMALL_WORDS:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:].lower())
    return " ".join(out)


def looks_like_title(rest: str) -> str:
    """'Responsibilities. The MAJCOM will...' -> 'Responsibilities'; a plain
    sentence ('The Deputy Chief ... will develop guidance.') -> ''."""
    m = re.match(r"^([^.]{2,70})\.", rest)
    if not m:
        return ""
    words = [w for w in m.group(1).split() if w.isalpha() and w.lower() not in
             ("of", "and", "the", "for", "to", "in", "on", "a", "an", "or", "with", "by")]
    caps = sum(w[0].isupper() for w in words)
    return m.group(1).strip() if words and len(words) <= 8 and caps >= 0.8 * len(words) else ""


def guess_title(lines, family) -> str:
    """Cover-page title: longest multi-word ALL-CAPS line that isn't boilerplate,
    else the biggest-font short line(s)."""
    skip = re.compile(r"(by (the )?order of|secretary of the air force|air force (instruction|manual|handbook|policy|doctrine|"
                      r"guidance|mission|tactics|pamphlet)|department of the air force|compliance|accessibility|"
                      r"releasa?b?i?lity|certified|supersedes|incorporating|numbering|headquarters|^\d|"
                      r"\bcommand(er)?\s*$|^instruction\b|" + MONTHS + ")", re.I)
    top = [x for x in lines if x["y0"] < 0.7 * x["h"] and not skip.search(x["t"]) and len(x["t"].split()) <= 10
           and sum(c.isalpha() for c in x["t"]) >= 4 and not x["t"].startswith(("OPR", "Cover Sheet"))]
    # directives: the title is the ALL-CAPS block on the cover, often wrapped
    # over 2-3 lines -> join consecutive caps lines of the same size
    p1 = [x for x in lines if x["page"] == 1]
    blocks, cur = [], []
    for x in p1:
        ok = (x["t"].isupper() and not skip.search(x["t"]) and sum(c.isalpha() for c in x["t"]) >= 3
              and len(x["t"].split()) <= 10)
        if ok and cur and x["t"] == cur[-1]["t"]:
            continue                                        # same line printed twice
        if ok and cur and abs(x["s"] - cur[-1]["s"]) < 0.6 and 0 <= x["y0"] - cur[-1]["y1"] < 1.6 * (x["y1"] - x["y0"]):
            cur.append(x)
            continue
        if cur:
            blocks.append(cur)
        cur = [x] if ok else []
    if cur:
        blocks.append(cur)
    blocks = [b for b in blocks if sum(len(x["t"].split()) for x in b) >= 2]
    if blocks and family == "directive":
        best = max(blocks, key=lambda b: sum(len(x["t"]) for x in b))
        return smart_title(" ".join(x["t"] for x in best))
    if top:
        mx = max(x["s"] for x in top)
        best = [x for x in top if x["s"] == mx]
        best = [x for x in best if x["page"] == best[0]["page"]][:2]      # one page, max 2 lines
        t = " ".join(x["t"] for x in best)[:200].strip()
        return smart_title(t) if t.isupper() else t
    return ""


def titleish(term: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z]+", term) if w.lower() not in
             ("of", "and", "the", "for", "to", "in", "on", "a", "an", "or", "with", "by", "joint")]
    return bool(words) and len(words) <= 9 and sum(w[0].isupper() for w in words) >= 0.7 * len(words)


def parse_glossary(lines) -> dict:
    """Turn glossary lines into {'acronyms': [...], 'terms': [...]}.
    Lines at the same height on a page (two-column layout) are merged first."""
    merged = []
    for x in lines:
        if merged and merged[-1]["page"] == x["page"] and abs(merged[-1]["y0"] - x["y0"]) < 2:
            gap = x["x0"] - merged[-1].get("x1", x["x0"])
            sep = " " if -2 < gap < 2.5 * max(x.get("s", 10), 6) and len(merged[-1]["t"]) > 12 else " — "
            merged[-1] = {**merged[-1], "t": merged[-1]["t"] + sep + x["t"], "x1": max(merged[-1].get("x1", 0), x.get("x1", 0))}
        else:
            merged.append(dict(x))
    # page labels standing alone on their line ("Lexicon - 5") must not split an entry
    # (checked after merging, so an acronym like "J-2" next to its expansion is kept)
    merged = [x for x in merged if not (PAGE_LABEL_RE.match(x["t"]) or RUNNING_TO_RE.match(x["t"]))]
    out = {"acronyms": [], "terms": []}
    mode, cur = "auto", None                    # "auto" = no sub-heading seen yet
    per_page = Counter(x["page"] for x in merged)
    # back cover after the lexicon ("AJP-3(D)(1)", "Crown copyright ... Published by ...")
    last_pg = max((x["page"] for x in lines), default=0)
    cover = {x["t"] for x in lines if x["page"] == last_pg}
    skip_last = len(cover) <= 3 and sum(map(len, cover)) < 120

    # NATO lexicon layout: the term is a short line on its own ("actor",
    # "Centre of Gravity") and the definition follows on the next lines. The
    # term line is either bold (definition in normal weight) or starts a new
    # block after a blank gap. Decided once for the whole glossary (more such
    # lines than "Term—definition" lines), so USAF glossaries keep their usual
    # parsing.
    def gap_before(k):
        x = merged[k]
        if k == 0:
            return True
        pv = merged[k - 1]
        if pv["page"] != x["page"]:
            return True                          # first line of a page
        return x["y0"] - pv["y1"] > 0.6 * max(x["y1"] - x["y0"], 1)

    def bold_term_line(k):
        x, nx = merged[k], (merged[k + 1] if k + 1 < len(merged) else None)
        t = x["t"]
        if not (len(t.split()) <= 8 and len(t) < 70 and not t.endswith((".", ":", ",", ";"))
                and not t.startswith(("(", BULLET)) and not TERM_DASH_RE.match(t)
                and not re.match(r"^([a-z]|\d{1,2})[.)]\s", t)
                and nx is not None
                # definition on the next line, or (term at the foot of a page) on the next page
                and ((nx["page"] == x["page"] and not gap_before(k + 1)) or nx["page"] == x["page"] + 1)):
            return False
        if x["b"]:
            return not nx["b"]
        return gap_before(k) and not nx["b"]
    def sub_of(x):
        t = x["t"]
        if len(t) < 70:
            for rx, m in GLOSS_SUB:
                if rx.search(t) and (x["b"] or t.istitle() or t.isupper() or len(t.split()) <= 5
                                     or re.match(r"^(lexicon\b|part\s+([iv]+|\d+)\b)", t, re.I)):
                    return m
        return None

    def dash_entry(t):
        # "Term — definition"; not "(NATOTerm – NATO Agreed)" or a sentence with a dash
        m = TERM_DASH_RE.match(t)
        return m if m and len(m.group(1).split()) <= 6 and not re.search(r"[(.]", m.group(1)) else None
    n_bold = n_dash = 0
    seg = "auto"
    for k, x in enumerate(merged):           # count outside the acronym lists only
        seg = sub_of(x) or seg
        if seg == "acr":
            continue
        n_bold += bold_term_line(k)
        n_dash += bool(dash_entry(x["t"]) or TERM_DOT_RE.match(x["t"]))
    bold_terms = n_bold >= 5 and n_bold > n_dash
    for k, x in enumerate(merged):
        t = x["t"]
        if (per_page[x["page"]] == 1 and len(t) < 40) or (skip_last and x["page"] == last_pg) \
                or PAGE_LABEL_RE.match(t) or RUNNING_TO_RE.match(t):
            continue                            # back cover / page labels ("LEX-2")
        sub = sub_of(x)
        if sub:
            mode, cur = sub, None
            continue
        if GLOSS_START_RE.search(t) or ATTACH_RE.match(t) or GLOSS_HEAD_RE.match(t):
            continue
        if mode == "skip":
            continue
        entry_done = cur is None or cur["definition"].rstrip().endswith((".", ")"))
        if mode == "acr":
            m = ACR_DASH_RE.match(t) or ACR_SPACE_RE.match(t)
            if m and len(m.group(1)) <= 40:
                cur = {"term": m.group(1).strip(), "definition": m.group(2).strip()}
                out["acronyms"].append(cur)
            elif cur:
                cur["definition"] += " " + t
        else:
            if bold_terms and bold_term_line(k) and (x["b"] or entry_done):
                cur = {"term": t, "definition": ""}
                out["terms"].append(cur)
                continue
            # in a bold-term glossary a plain line is the definition, unless the
            # previous entry is finished and this line is a "Term — definition"
            m = TERM_DASH_RE.match(t) if not bold_terms else (dash_entry(t) if entry_done else None)
            if m and m.group(1).count("(") != m.group(1).count(")"):
                # the first dash is inside brackets ("(MOPP–...)", "(JP 1–02)"): split at the first
                # dash that comes after the brackets close, or give up ("Also called CFC. (JP 1–02)")
                m = None
                for d in re.finditer(r"\s*[—–]\s*", t[:120]):
                    head = t[:d.start()]
                    if head.count("(") == head.count(")") and 2 <= len(head) <= 90:
                        m = re.match(r"^(" + re.escape(head) + r")\s*[—–]\s*(.+)$", t)
                        break
            if not m and entry_done and not bold_terms:
                m2 = TERM_DOT_RE.match(t)
                if m2 and titleish(m2.group(1)):
                    m = m2
            # DoD/AFDD style "lowercase term.  Definition", entries separated by a blank line
            if not m and not bold_terms and gap_before(k) and (
                    k == 0 or merged[k - 1]["page"] == x["page"] or entry_done):
                m3 = LOWER_DOT_RE.match(t)
                if m3 and len(m3.group(1).split()) <= 8:
                    m = m3
            if m:
                term = m.group(1).strip()
                cur = {"term": term, "definition": m.group(2).strip()}
                is_acr = mode == "auto" and re.fullmatch(r"[A-Z][A-Z0-9/&\-]{1,11}", term)
                out["acronyms" if is_acr else "terms"].append(cur)
            elif cur:
                c = cur["definition"]
                cur["definition"] = ((c[:-1] + t) if c.endswith("-") and t[:1].islower() else c + " " + t).strip()
    for k in out:
        out[k] = [e for e in out[k] if len(e["definition"]) >= 2 and e["term"] != e["definition"]]
    return out


def to_text(d: dict) -> str:
    out = [f"# {d['pub_id']} — {d['title']}", f"date: {d['date']}   family: {d['family']}"]
    if d.get("parent_pub"):
        out.append(f"changes: {d['parent_pub']}")
    if d["warnings"]:
        out.append("WARNINGS: " + "; ".join(d["warnings"]))
    last_ch = None
    for s in d["sections"]:
        if s["chapter"] != last_ch:
            out.append(f"\n## {s['chapter'] or '(no chapter)'}")
            last_ch = s["chapter"]
        if s["heading"]:
            out.append(f"\n### {s['heading']}")
        for p in s["paras"]:
            out.append(("[TABLE]\n" if p["kind"] == "table" else "") + p["text"])
    g = d["glossary"]
    if g["acronyms"] or g["terms"]:
        out.append("\n## GLOSSARY (parsed)")
        out += [f"ACR  {e['term']} = {e['definition']}" for e in g["acronyms"]]
        out += [f"TERM {e['term']} = {e['definition']}" for e in g["terms"]]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--keep-tier-tags", action="store_true")
    ap.add_argument("--drop-tables", action="store_true")
    args = ap.parse_args()

    CLEAN.mkdir(parents=True, exist_ok=True)
    stats_path = CLEAN / "_stats.csv"
    all_stats = {}
    if stats_path.exists():
        with stats_path.open(newline="", encoding="utf-8") as f:
            all_stats = {r["doc_id"]: r for r in csv.DictReader(f)}

    for r in tqdm(selected_docs(args), desc="clean"):
        doc_id = r["doc_id"]
        if not (RAW_PAGES / f"{doc_id}.jsonl").exists():
            tqdm.write(f"[skip] {doc_id}: not extracted yet")
            continue
        try:
            d = clean_doc(doc_id, r["family"], args.keep_tier_tags, args.drop_tables,
                          r.get("title", "") or parse_name(doc_id).get("known_title", ""),
                          r.get("pub_id", ""))
        except Exception as e:
            tqdm.write(f"[error] {doc_id}: {type(e).__name__}: {e}")
            continue
        (CLEAN / f"{doc_id}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        if "error" not in d:
            (CLEAN / f"{doc_id}.txt").write_text(to_text(d), encoding="utf-8")
        s = d.get("stats", {})
        all_stats[doc_id] = {"doc_id": doc_id, "family": r["family"], "pages": s.get("pages", ""),
                             "raw_chars": s.get("raw_chars", ""), "clean_chars": s.get("clean_chars", ""),
                             "removed_pct": s.get("removed_pct", ""), "front_chars": s.get("front_chars", ""),
                             "sections": s.get("sections", ""),
                             "tables": s.get("tables", ""), "acronyms": s.get("acronyms", ""),
                             "terms": s.get("terms", ""), "warnings": " | ".join(d.get("warnings", []))}
        if d.get("warnings"):
            tqdm.write(f"[warn] {doc_id}: {'; '.join(d['warnings'])}")

    fields = ["doc_id", "family", "pages", "raw_chars", "clean_chars", "removed_pct", "front_chars",
              "sections", "tables", "acronyms", "terms", "warnings"]
    with stats_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_stats.values())
    print(f"Done. Clean docs in {CLEAN}, per-doc stats in {stats_path}")


if __name__ == "__main__":
    main()
