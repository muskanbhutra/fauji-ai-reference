"""
Downloads every URL listed in data/nato_urls.txt into data/raw_pdfs/.
Run this on a machine with normal internet access, not in a sandboxed tool.
"""
import os
import requests
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
URL_LIST = ROOT / "data" / "nato_urls.txt"
OUT_DIR = ROOT / "data" / "raw_pdfs"

HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection)"}


def safe_filename(url: str) -> str:
    name = unquote(urlparse(url).path.split("/")[-1])
    name = name.replace(" ", "_")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    urls = [
        line.strip()
        for line in URL_LIST.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    print(f"Found {len(urls)} URLs to download.")
    ok, failed = 0, []

    for url in urls:
        fname = safe_filename(url)
        dest = OUT_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] already have {fname}")
            ok += 1
            continue
        try:
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"[ok]   {fname}  ({len(resp.content)/1024:.0f} KB)")
            ok += 1
        except Exception as e:
            print(f"[fail] {url}  -> {e}")
            failed.append(url)

    print(f"\nDone. {ok} succeeded, {len(failed)} failed.")
    if failed:
        print("Failed URLs, fetch these manually or drop them from the list:")
        for u in failed:
            print("  ", u)


if __name__ == "__main__":
    main()
