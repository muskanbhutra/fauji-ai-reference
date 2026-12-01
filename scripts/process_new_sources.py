"""
Handles a new batch of sources that aren't all plain PDF links, some are blog
pages with the doctrine text written directly on the page, some are blog
pages with a PDF embedded or linked inside them. Writes cleaned text
straight into data/clean_text/, the same folder extract_text.py writes to,
so build_dataset.py picks up everything, old and new, the next time it runs.

Put your new URLs in data/new_doctrine_urls.txt, one per line.

Run with:
    python scripts/process_new_sources.py
"""
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pdfplumber
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
URL_LIST = ROOT / "data" / "new_doctrine_urls.txt"
RAW_PDF_DIR = ROOT / "data" / "raw_pdfs"
OUT_DIR = ROOT / "data" / "clean_text"

HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection)"}

BOILERPLATE_PATTERNS = [
    r"^NATO\s*(/\s*PfP)?\s*UNCLASSIFIED\s*$",
    r"^INTENTIONALLY BLANK\s*$",
    r"^\s*Page\s*\d+\s*$",
    r"^\s*\d+\s*$",
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


def slugify(url: str) -> str:
    parsed = urlparse(url)
    slug = (parsed.netloc + parsed.path).strip("/")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", slug).strip("_")
    return slug[:120] or "source"


def clean_lines(raw: str) -> str:
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    lines = [l for l in lines if not BOILERPLATE_RE.match(l)]
    text = " ".join(lines)
    return re.sub(r"\s+", " ", text).strip()


def extract_pdf_text(pdf_bytes: bytes) -> str:
    tmp_path = RAW_PDF_DIR / "tmp_download.pdf"
    RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path.write_bytes(pdf_bytes)
    pages = []
    with pdfplumber.open(tmp_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    tmp_path.unlink(missing_ok=True)
    return clean_lines("\n".join(pages))


def find_embedded_pdf(html: str, base_url: str):
    """
    Looks for a PDF referenced inside a blog page, via a direct link, an
    <iframe>, or an <embed>/<object> tag, and returns its absolute URL if
    found, or None if this page has no embedded PDF.
    """
    soup = BeautifulSoup(html, "html.parser")
    candidates = []
    for tag, attr in [("a", "href"), ("iframe", "src"), ("embed", "src"), ("object", "data")]:
        for el in soup.find_all(tag):
            val = el.get(attr)
            if val and val.lower().split("?")[0].endswith(".pdf"):
                candidates.append(urljoin(base_url, val))
    return candidates[0] if candidates else None


def extract_blog_text(html: str) -> str:
    """
    Generic article text extraction: prefer an <article> tag if present,
    otherwise the whole body, strip navigation, scripts, and styling, and
    keep only the remaining paragraph and heading text.
    """
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    text = container.get_text(separator="\n")
    return clean_lines(text)


def process_url(url: str):
    slug = slugify(url)
    out_path = OUT_DIR / f"{slug}.txt"
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[skip] already processed {slug}")
        return

    print(f"[fetch] {url}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
    except Exception as e:
        print(f"  failed to fetch: {e}")
        return

    content_type = resp.headers.get("Content-Type", "")
    is_pdf = "pdf" in content_type.lower() or url.lower().split("?")[0].endswith(".pdf")

    if is_pdf:
        print("  direct PDF")
        text = extract_pdf_text(resp.content)
    else:
        html = resp.text
        embedded_pdf_url = find_embedded_pdf(html, url)
        if embedded_pdf_url:
            print(f"  found embedded PDF: {embedded_pdf_url}")
            try:
                pdf_resp = requests.get(embedded_pdf_url, headers=HEADERS, timeout=60)
                pdf_resp.raise_for_status()
                text = extract_pdf_text(pdf_resp.content)
            except Exception as e:
                print(f"  failed to fetch embedded PDF, falling back to page text: {e}")
                text = extract_blog_text(html)
        else:
            print("  blog text page")
            text = extract_blog_text(html)

    if len(text) < 500:
        print(f"  warning: only {len(text)} chars extracted, check this source manually")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"  wrote {len(text)} chars to {out_path.name}")


def main():
    if not URL_LIST.exists():
        print(f"No file at {URL_LIST}. Create it with one URL per line.")
        return

    urls = [
        line.strip() for line in URL_LIST.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    print(f"Processing {len(urls)} new sources")
    for url in urls:
        process_url(url)

    print(
        "\nDone. Run scripts/build_dataset.py next to fold this into "
        "pretrain.jsonl and sft.jsonl alongside your existing NATO sources."
    )


if __name__ == "__main__":
    main()
