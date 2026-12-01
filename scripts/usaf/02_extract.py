"""
STEP 2 - Extract. Pulls text out of each PDF with PyMuPDF and writes one
file per document to data/usaf/raw_pages/<doc_id>.jsonl, one JSON line per
page. Nothing is cleaned here; this is the faithful copy of what is in the PDF.

Each page record keeps, for every text line: the text, font size, whether it
is bold, and its position on the page. Stage 3 (cleaning) needs those to tell
headers/footers (same text, top/bottom of every page) and headings (bigger or
bold font) apart from body text. Tables found on the page are saved too, cell
by cell, plus their position, so cleaning can replace the jumbled table text
with a clean row-by-row version.

Why PyMuPDF instead of pdfplumber: pdfplumber glued words together in your
NATO extraction ("iseffectiveonreceipt"); PyMuPDF keeps word spacing.

Scanned PDFs have no text layer. With --ocr, those (scanned=yes in the
manifest) are first run through `ocrmypdf` (install: apt install ocrmypdf,
or brew install ocrmypdf) and the OCR'd copy is extracted instead.

Run:
    python scripts/usaf/02_extract.py --pilot          # test sample only
    python scripts/usaf/02_extract.py                  # everything
    python scripts/usaf/02_extract.py --ocr            # also OCR scanned PDFs
    python scripts/usaf/02_extract.py --only afi10-401 --force
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess

import pymupdf
from tqdm import tqdm

from common import OCR_DIR, RAW_PAGES, RAW_PDFS, selected_docs

pymupdf.TOOLS.mupdf_display_errors(False)


def run_ocr(src, dst) -> bool:
    if not shutil.which("ocrmypdf"):
        print("  ocrmypdf not installed, skipping OCR (apt/brew install ocrmypdf)")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ocrmypdf", "--skip-text", "--quiet", str(src), str(dst)],
                       capture_output=True, text=True)
    if r.returncode not in (0, 6):          # 6 = already has text, fine
        print(f"  ocrmypdf failed: {r.stderr[-300:]}")
        return False
    return True


def page_record(page, pno: int, want_tables: bool) -> dict:
    d = page.get_text("dict", sort=True)
    lines = []
    for b in d["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in ln["spans"]).strip()
            nchar = sum(len(s["text"]) for s in spans)
            bold_chars = sum(len(s["text"]) for s in spans
                             if (s["flags"] & 16) or "bold" in s["font"].lower())
            x0, y0, x1, y1 = ln["bbox"]
            # font size of the line = the size most of its characters have
            # (a single bigger superscript/space must not change it)
            size_chars = {}
            for s in spans:
                k = round(s["size"], 1)
                size_chars[k] = size_chars.get(k, 0) + len(s["text"].strip())
            lines.append({
                "t": text,
                "s": max(size_chars, key=size_chars.get),
                "b": bold_chars >= 0.8 * nchar,
                "x0": round(x0, 1), "y0": round(y0, 1),
                "x1": round(x1, 1), "y1": round(y1, 1),
            })
    tables = []
    if want_tables:
        try:
            for tb in page.find_tables().tables:
                if tb.row_count < 1 or tb.col_count < 1:
                    continue
                rows = [[(c or "").strip() for c in row] for row in tb.extract()]
                if any(any(c for c in row) for row in rows):
                    tables.append({"bbox": [round(v, 1) for v in tb.bbox], "rows": rows})
        except Exception:
            pass
    # Areas covered by drawings (diagrams, boxes, charts) and images. Stage 3
    # uses them to drop the scattered labels of FIGURES (only areas that have a
    # "Figure ..." caption; tables and text boxes are left alone).
    figs = []
    try:
        page_area = page.rect.get_area()
        rects = list(page.cluster_drawings()) if hasattr(page, "cluster_drawings") else []
        rects += [pymupdf.Rect(im["bbox"]) for im in page.get_image_info()]
        for r in rects:
            if 3000 < r.get_area() < 0.9 * page_area:
                figs.append([round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)])
    except Exception:
        pass
    return {"page": pno, "w": round(page.rect.width, 1), "h": round(page.rect.height, 1),
            "lines": lines, "tables": tables, "figs": figs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only", help="comma-separated doc ids")
    ap.add_argument("--force", action="store_true", help="re-extract even if output exists")
    ap.add_argument("--ocr", action="store_true", help="OCR scanned PDFs first")
    ap.add_argument("--no-tables", action="store_true", help="skip table detection (faster)")
    args = ap.parse_args()

    docs = selected_docs(args)
    RAW_PAGES.mkdir(parents=True, exist_ok=True)
    for r in tqdm(docs, desc="extract"):
        out = RAW_PAGES / f"{r['doc_id']}.jsonl"
        if out.exists() and not args.force:
            continue
        src = RAW_PDFS / r["file"]
        if r["scanned"] == "yes":
            if args.ocr:
                ocr_path = OCR_DIR / f"{r['doc_id']}.pdf"
                if ocr_path.exists() or run_ocr(src, ocr_path):
                    src = ocr_path
            else:
                tqdm.write(f"[scanned] {r['doc_id']}: little/no text layer, rerun with --ocr")
        try:
            doc = pymupdf.open(src)
        except Exception as e:
            tqdm.write(f"[error] {r['doc_id']}: {e}")
            continue
        with out.open("w", encoding="utf-8") as f:
            for i, page in enumerate(doc):
                f.write(json.dumps(page_record(page, i + 1, not args.no_tables),
                                   ensure_ascii=False) + "\n")
        doc.close()
    print(f"Done. Raw pages in {RAW_PAGES}")


if __name__ == "__main__":
    main()
