"""
Extracts text from every PDF in data/raw_pdfs/, cleans common PDF extraction
artifacts, and writes one cleaned .txt file per source into data/clean_text/.
"""
import re
from pathlib import Path
import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_pdfs"
OUT_DIR = ROOT / "data" / "clean_text"

# Lines that are pure boilerplate in NATO doctrine PDFs, drop these entirely.
BOILERPLATE_PATTERNS = [
    r"^NATO\s*(/\s*PfP)?\s*UNCLASSIFIED\s*$",
    r"^INTENTIONALLY BLANK\s*$",
    r"^\s*Page\s*\d+\s*$",
    r"^\s*\d+\s*$",  # bare page numbers
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


def clean_text(raw: str) -> str:
    lines = raw.splitlines()
    kept = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if BOILERPLATE_RE.match(stripped):
            continue
        kept.append(stripped)
    text = " ".join(kept)
    text = re.sub(r"\s+", " ", text)          # collapse whitespace
    text = re.sub(r"·\s*", "", text)          # stray bullet artifacts from OCR
    return text.strip()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {RAW_DIR}. Run download_docs.py first.")
        return

    for pdf_path in pdfs:
        out_path = OUT_DIR / (pdf_path.stem + ".txt")
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[skip] {out_path.name} already extracted")
            continue

        print(f"[extract] {pdf_path.name}")
        pages_text = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text() or ""
                    pages_text.append(t)
        except Exception as e:
            print(f"  failed to open: {e}")
            continue

        full_raw = "\n".join(pages_text)
        cleaned = clean_text(full_raw)
        if len(cleaned) < 500:
            print(f"  warning: only {len(cleaned)} chars extracted, check this PDF manually")
        out_path.write_text(cleaned, encoding="utf-8")
        print(f"  wrote {len(cleaned)} chars to {out_path.name}")


if __name__ == "__main__":
    main()
