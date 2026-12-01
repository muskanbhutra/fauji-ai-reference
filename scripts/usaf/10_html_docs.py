"""
Turn a document saved as HTML pages (one page per chapter, e.g. the WSII
Handbook) into pretraining chunks in the same format as data/usaf/pretrain.jsonl.

  - pages are read in the order of the number in their file name
    ("Handbook_", "Handbook1_", "Handbook2_", ... "Handbook14_")
  - identical pages are kept once
  - the page title repeated at the top and "Previous/Next Section" links are removed
  - paragraphs, headings and list items are kept as paragraphs; table rows
    become "cell | cell | cell" lines
  - "Chapter N. ..." / "Appendix N ..." lines start a new chapter; a chunk never
    crosses a chapter, and every chunk starts with "<title> (<date>). <chapter>."

Writes data/html/<doc_id>.jsonl and data/html/<doc_id>_val.jsonl (~4% held out).

Run:
    python scripts/usaf/10_html_docs.py data/usaf/raw_pdfs/wsii_html \
        --title "Weapon Systems Intelligence Integration (WSII) Handbook" --date "June 1999"
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "html"

BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "br", "table", "tr", "blockquote", "dd", "dt"}
NAV_RE = re.compile(r"^(previous section|next section|previous|next|table of contents|contents|return to top|"
                    r"back to top|home|top)$", re.I)
CHAPTER_RE = re.compile(r"^(chapter\s+\d+\b|appendix\s+[\dA-Z]+\b|attachment\s+\d+\b)", re.I)


class Blocks(HTMLParser):
    """Collects text blocks (paragraphs, headings, list items, table rows)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.buf, self.row, self.cell = [], [], None, None
        self.skip = 0

    def flush(self):
        t = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if t:
            self.out.append(t)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "title", "head"):
            self.skip += 1
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "tr":
            self.flush()
            self.row = []
        elif tag in BLOCK:
            if self.row is None:
                self.flush()
            elif tag == "br" and self.cell is not None:
                self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "title", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = [c for c in self.row if c]
            if cells:
                self.out.append(" | ".join(cells))
            self.row = None
        elif tag in BLOCK and self.row is None:
            self.flush()

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        else:
            self.buf.append(data)


def page_blocks(path: Path) -> tuple[str, list[str]]:
    raw = path.read_bytes()
    m = re.search(rb'charset=["\']?([\w-]+)', raw[:3000])
    enc = m.group(1).decode() if m else "utf-8"
    try:
        s = raw.decode(enc, errors="replace")
    except LookupError:
        s = raw.decode("cp1252", errors="replace")
    title = re.search(r"<title>(.*?)</title>", s, re.I | re.S)
    title = re.sub(r"\s+", " ", html.unescape(title.group(1))).strip() if title else ""
    p = Blocks()
    p.feed(s)
    p.flush()
    out = []
    for b in p.out:
        b = b.replace(" ", " ").strip()
        if not b or NAV_RE.match(b) or (title and b == title):
            continue
        out.append(b)
    return title, out


def page_number(path: Path) -> int:
    m = re.search(r"(\d+)\D*$", path.stem.split("_")[0])     # "Handbook10_ June 1999" -> 10
    return int(m.group(1)) if m else 0


def count(s: str) -> int:
    return int(len(s.split()) * 1.4) + 1


def split_long(p: str, limit: int) -> list[str]:
    if count(p) <= limit:
        return [p]
    out, cur = [], ""
    for s in re.split(r"(?<=[.;:!?])\s+(?=[A-Z0-9(])", p):
        if cur and count(cur + " " + s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    final = []
    for piece in out:                     # a single run-on sentence: cut by words
        w = piece.split()
        step = max(int(limit / 1.4), 50)
        final += [" ".join(w[i:i + step]) for i in range(0, len(w), step)] if count(piece) > limit else [piece]
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--title", required=True)
    ap.add_argument("--date", default="")
    ap.add_argument("--doc-id", help="default: made from --title")
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.04)
    args = ap.parse_args()

    files = sorted([p for p in Path(args.folder).iterdir() if p.suffix.lower() in (".htm", ".html")],
                   key=lambda p: (page_number(p), p.name))
    if not files:
        raise SystemExit(f"No .htm/.html files in {args.folder}")
    doc_id = args.doc_id or re.sub(r"[^a-z0-9]+", "_", args.title.lower()).strip("_")[:60]
    head_title = args.title + (f" ({args.date})" if args.date else "")

    seen, paras = set(), []               # paras: (chapter, text)
    chapter = ""
    for f in files:
        _, blocks = page_blocks(f)
        h = hashlib.md5("\n".join(blocks).encode()).hexdigest()
        if h in seen:
            print(f"[duplicate] {f.name}")
            continue
        seen.add(h)
        k = 0
        while k < len(blocks):
            b = blocks[k]
            k += 1
            if len(b) <= 2:
                continue                      # stray letters / bullets
            # inside an appendix, "Chapter 1: ..." lines are template examples, not chapters
            if CHAPTER_RE.match(b) and len(b) < 120 and not (chapter.lower().startswith("appendix")
                                                             and b.lower().startswith("chapter")):
                chapter = b.rstrip(".")
                # "Chapter 8." on its own line: the next short line is its title
                if re.fullmatch(r"(chapter|appendix|attachment)\s+[\dA-Z]+\.?", b, re.I) and k < len(blocks) \
                        and len(blocks[k]) < 90 and not blocks[k].endswith("."):
                    chapter += ". " + blocks[k]
                    k += 1
                continue
            paras.append((chapter, b))
        print(f"[ok] {f.name}: {len(blocks)} blocks, chapter '{chapter}'")

    chunks = []
    i = 0
    while i < len(paras):
        ch = paras[i][0]
        head = f"{head_title}. {ch}." if ch else f"{head_title}."
        buf, n = [], count(head)
        while i < len(paras) and paras[i][0] == ch:
            for piece in split_long(paras[i][1], args.max_tokens - count(head)):
                if buf and n + count(piece) > args.max_tokens:
                    chunks.append((ch, head, buf))
                    buf, n = [], count(head)
                buf.append(piece)
                n += count(piece)
            i += 1
        if buf:
            if chunks and chunks[-1][0] == ch and n < args.min_tokens:
                chunks[-1][2].extend(buf)        # tiny tail joins the previous chunk
            else:
                chunks.append((ch, head, buf))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val = [], []
    for ch, head, buf in chunks:
        text = head + "\n\n" + "\n\n".join(buf)
        rec = {"text": text, "source": "html", "doc_id": doc_id, "pub_id": "", "prefix": "html",
               "family": "html", "chapter": ch, "n_tokens": count(text), "tokens_exact": False}
        hsh = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
        (val if (hsh % 10000) < args.val_frac * 10000 else train).append(rec)
    for name, recs in ((f"{doc_id}.jsonl", train), (f"{doc_id}_val.jsonl", val)):
        with (OUT_DIR / name).open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{doc_id}: {len(train)} train + {len(val)} val chunks, "
          f"{sum(len(r['text']) for r in train + val):,} chars -> {OUT_DIR}")


if __name__ == "__main__":
    main()
