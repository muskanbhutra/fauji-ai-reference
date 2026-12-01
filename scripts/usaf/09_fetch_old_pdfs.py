"""
Re-download the PDFs behind the OLD collected sources, so they can go through
the clean pipeline (01 -> 05) instead of using their old, badly extracted text.

The old scripts (process_new_sources.py, collect_web_sources.py) read each PDF
and deleted it, keeping only text in data/clean_text/. This script:
  1. reads the URL lists the old scripts used
       data/new_doctrine_urls.txt, data/web_sources_manifest.txt
  2. matches each KEPT source in data/old/old_sources_report.csv
     (made by 08_old_sources.py) to its URL
  3. downloads it; if it is a PDF, or a web page with an embedded PDF, the
     PDF is saved to data/usaf/raw_pdfs/india/ (identical PDFs saved once)
Writes:
  data/usaf/raw_pdfs/india/pdf_sources.txt   sources now covered by a PDF
                                             (give it to 08_old_sources.py --skip-list)
  data/usaf/raw_pdfs/india/fetch_log.csv     every source: pdf / html / failed / no_url

Run (after 08_old_sources.py --dry-run has made the report):
    python scripts/usaf/09_fetch_old_pdfs.py
"""
from __future__ import annotations

import csv
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
URL_FILES = [ROOT / "data" / "new_doctrine_urls.txt", ROOT / "data" / "web_sources_manifest.txt"]
REPORT = ROOT / "data" / "old" / "old_sources_report.csv"
OUT = ROOT / "data" / "usaf" / "raw_pdfs" / "india"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data collection)"}


def slugs(url: str) -> list[str]:
    """The two slug styles the old scripts used for file names."""
    p = urlparse(url)
    base = (p.netloc + p.path).strip("/")
    s1 = re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_")[:120]
    s2 = re.sub(r"[^a-zA-Z0-9]+", "_", "gov_" + base).strip("_")[:120]
    return [s1, s2]


def embedded_pdf(html: str, base: str):
    for m in re.finditer(r"""(?:href|src|data)\s*=\s*["']([^"']+?\.pdf(?:\?[^"']*)?)["']""", html, re.I):
        return urljoin(base, m.group(1))
    return None


def pdf_name(url: str, taken: set) -> str:
    name = unquote(Path(urlparse(url).path).name) or "document.pdf"
    stem = re.sub(r"[^A-Za-z0-9.\-]+", "_", Path(name).stem).strip("_")[:80] or "document"
    out, k = f"{stem}.pdf", 2
    while out.lower() in taken:
        out, k = f"{stem}_{k}.pdf", k + 1
    taken.add(out.lower())
    return out


def get(url):
    r = requests.get(url, headers=HEADERS, timeout=120)
    r.raise_for_status()
    return r


def main():
    if not REPORT.exists():
        raise SystemExit("Run 08_old_sources.py --dry-run first (it makes old_sources_report.csv).")
    url_of = {}
    for f in URL_FILES:
        if f.exists():
            for u in f.read_text(encoding="utf-8").split():
                for s in slugs(u.strip()):
                    url_of.setdefault(s, u.strip())
    rows = [r for r in csv.DictReader(REPORT.open(encoding="utf-8"))
            if r["decision"] == "keep" and not r["source"].startswith("wiki_")]
    OUT.mkdir(parents=True, exist_ok=True)

    log, covered, seen_hash = [], [], {}
    taken = {p.name.lower() for p in OUT.glob("*.pdf")}
    for r in rows:
        src = r["source"]
        url = url_of.get(src)
        if not url:
            log.append({"source": src, "result": "no_url", "url": "", "pdf_file": "", "note": ""})
            continue
        try:
            resp = get(url)
            pdf_url, data = url, None
            if resp.content[:5] == b"%PDF-" or "pdf" in resp.headers.get("Content-Type", "").lower():
                data = resp.content
            else:
                emb = embedded_pdf(resp.text, url)
                if emb:
                    pdf_url = emb
                    data = get(emb).content
            if not data or data[:5] != b"%PDF-":
                log.append({"source": src, "result": "html", "url": url, "pdf_file": "", "note": "web page - stays in 08"})
                continue
            h = hashlib.md5(data).hexdigest()
            if h in seen_hash:
                fname = seen_hash[h]
                note = "same PDF as another source"
            else:
                fname = pdf_name(pdf_url, taken)
                (OUT / fname).write_bytes(data)
                seen_hash[h] = fname
                note = f"{len(data) // 1024} KB"
            covered.append(src)
            log.append({"source": src, "result": "pdf", "url": pdf_url, "pdf_file": fname, "note": note})
            print(f"[pdf]    {fname:50} <- {src}")
        except Exception as e:
            log.append({"source": src, "result": "failed", "url": url, "pdf_file": "", "note": str(e)[:150]})
            print(f"[failed] {src}: {e}")
        time.sleep(1)

    (OUT / "pdf_sources.txt").write_text("\n".join(covered) + "\n", encoding="utf-8")
    with (OUT / "fetch_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "result", "url", "pdf_file", "note"])
        w.writeheader()
        w.writerows(log)
    counts = {}
    for x in log:
        counts[x["result"]] = counts.get(x["result"], 0) + 1
    print(f"\n{counts}")
    print(f"PDFs in {OUT}: {len(set(seen_hash.values()))}")
    print(f"Sources now covered by a PDF: {len(covered)}  ->  {OUT / 'pdf_sources.txt'}")
    print(f"Details (incl. failed / no_url): {OUT / 'fetch_log.csv'}")


if __name__ == "__main__":
    main()
