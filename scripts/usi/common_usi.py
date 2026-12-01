"""Shared paths and helpers for the USI of India pipeline (scripts/usi/)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USI = ROOT / "data" / "usi"
RAW_PDFS = USI / "raw_pdfs"
OCR_DIR = USI / "ocr"
CLEAN = USI / "clean"
SOURCES = USI / "sources.csv"          # one row per downloaded PDF (made by 01_download_usi.py)
FAILED = USI / "failed.csv"            # links that could not be downloaded
SOURCE_FIELDS = ["doc_id", "file", "category", "title", "author", "date", "url", "page_url", "bytes"]

CATEGORY_NAMES = {
    "yearbook": "USI Strategic Year Book",
    "monograph": "USI Monograph",
    "occasional": "USI Occasional Paper",
    "journal": "Journal of the USI",
    "journal_archive": "Journal of the USI",
    "perspective": "USI Strategic Perspective",
    "paper": "USI Paper",
}


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def slug(s: str, n: int = 80) -> str:
    s = re.sub(r"\.pdf$", "", s, flags=re.I)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s[:n] or "doc"


def read_sources() -> list[dict]:
    if not SOURCES.exists():
        raise SystemExit(f"{SOURCES} not found. Run 01_download_usi.py first.")
    with SOURCES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, recs) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
