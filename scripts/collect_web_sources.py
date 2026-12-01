"""
Two-part data collection, both free, no API key.

Part A: pulls a curated set of Wikipedia articles directly via Wikipedia's
own official API, no search needed, reliable and won't get rate limited.

Part B: uses a free, keyless search library (ddgs) to search specific
government domains, India, US, UK, Australia, for pages about the Indian
Armed Forces, then runs each result through the same PDF/embedded-PDF/
blog-text extraction logic already built for process_new_sources.py.

Honest limitation: ddgs is an unofficial, free wrapper around DuckDuckGo,
not a paid search API. It's rate-limited and less exhaustive than Google or
Bing's paid search APIs would be. Treat this as a strong first pass, and
expect to add more sources by hand afterward for anything it misses.

Run with:
    python scripts/collect_web_sources.py
"""
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from process_new_sources import extract_pdf_text, find_embedded_pdf, extract_blog_text, clean_lines  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "clean_text"
MANIFEST_FILE = ROOT / "data" / "web_sources_manifest.txt"

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research data collection)"}
WIKIPEDIA_HEADERS = {
    "User-Agent": "fauji-ai-research/1.0 (academic project; contact: contact@example.org)"
}

# --- Part A: Wikipedia, curated seed list -----------------------------------

WIKIPEDIA_TITLES = [
    "Indian Armed Forces", "Indian Army", "Indian Air Force", "Indian Navy",
    "Integrated Defence Staff", "Chief of Defence Staff (India)",
    "Ranks and insignia of the Indian Armed Forces",
    "List of equipment of the Indian Army",
    "List of active Indian Navy ships",
    "List of aircraft of the Indian Air Force",
    "Indian Air Force ranks and insignia",
    "Indian Army ranks and insignia",
    "Indian Navy ranks and insignia",
    "Strategic Forces Command (India)",
    "Indian Special Forces",
    "Border Security Force",
    "Indian Coast Guard",
    "Ministry of Defence (India)",
    "Defence Research and Development Organisation",
    "History of the Indian Army",
    "History of the Indian Air Force",
    "Indo-Pakistani War of 1971",
    "Kargil War",
    "Sino-Indian War",
    "Operation Sindoor",
]


def fetch_wikipedia_article(title: str, max_retries: int = 4) -> str:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "titles": title,
        "format": "json",
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, params=params, headers=WIKIPEDIA_HEADERS, timeout=30)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 5 * attempt))
            print(f"    rate limited, waiting {wait}s (attempt {attempt}/{max_retries})")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if extract:
                return clean_lines(extract)
        return ""

    raise RuntimeError(f"still rate limited after {max_retries} retries")


def collect_wikipedia():
    print(f"Fetching {len(WIKIPEDIA_TITLES)} Wikipedia articles")
    manifest_lines = []
    for title in WIKIPEDIA_TITLES:
        slug = "wiki_" + re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()
        out_path = OUT_DIR / f"{slug}.txt"
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"  [skip] {title}")
            continue
        print(f"  [fetch] {title}")
        try:
            text = fetch_wikipedia_article(title)
        except Exception as e:
            print(f"    failed: {e}")
            continue
        if len(text) < 300:
            print(f"    warning: only {len(text)} chars, may be a disambiguation or stub page")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        manifest_lines.append(f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
        time.sleep(2)  # more conservative gap, the previous 0.5s was likely triggering the 429s
    return manifest_lines


# --- Part B: government sources, ddgs site-restricted search -----------------

GOV_DOMAINS = [
    "pib.gov.in", "mod.gov.in", "indiannavy.gov.in", "indianairforce.gov.in",
    "indianarmy.nic.in", "drdo.gov.in", "mea.gov.in",     # India
    "defense.gov", "state.gov",                            # US
    "gov.uk",                                               # UK
    "defence.gov.au", "dfat.gov.au",                        # Australia
]

SEARCH_TOPICS = [
    "Indian Air Force", "Indian Army", "Indian Navy",
    "India defence cooperation", "India military exercise",
    "Indian Armed Forces doctrine",
]

MAX_RESULTS_PER_QUERY = 5


def search_government_sources():
    try:
        from ddgs import DDGS
    except ImportError:
        print("ddgs not installed, run: pip install ddgs")
        return []

    urls = set()
    with DDGS() as ddgs:
        for domain in GOV_DOMAINS:
            for topic in SEARCH_TOPICS:
                query = f"site:{domain} {topic}"
                print(f"  [search] {query}")
                try:
                    results = ddgs.text(query, max_results=MAX_RESULTS_PER_QUERY)
                except Exception as e:
                    print(f"    search failed: {e}")
                    time.sleep(3)
                    continue
                for r in results:
                    href = r.get("href")
                    if href:
                        urls.add(href)
                time.sleep(1.5)  # keep queries spaced out, this is an unofficial free search
    return list(urls)


def slugify(url: str) -> str:
    from urllib.parse import urlparse
    parsed = urlparse(url)
    slug = "gov_" + (parsed.netloc + parsed.path).strip("/")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", slug).strip("_")
    return slug[:120]


def process_government_url(url: str):
    slug = slugify(url)
    out_path = OUT_DIR / f"{slug}.txt"
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"  [skip] already have {slug}")
        return None

    print(f"  [fetch] {url}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"    failed: {e}")
        return None

    content_type = resp.headers.get("Content-Type", "")
    is_pdf = "pdf" in content_type.lower() or url.lower().split("?")[0].endswith(".pdf")

    if is_pdf:
        text = extract_pdf_text(resp.content)
    else:
        html = resp.text
        embedded = find_embedded_pdf(html, url)
        if embedded:
            try:
                pdf_resp = requests.get(embedded, headers=HEADERS, timeout=30)
                pdf_resp.raise_for_status()
                text = extract_pdf_text(pdf_resp.content)
            except Exception:
                text = extract_blog_text(html)
        else:
            text = extract_blog_text(html)

    if len(text) < 300:
        print(f"    warning: only {len(text)} chars extracted")
        return None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"    wrote {len(text)} chars")
    return url


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_sources = []

    print("=== Part A: Wikipedia ===")
    all_sources += collect_wikipedia()

    print("\n=== Part B: government sources via ddgs ===")
    urls = search_government_sources()
    print(f"Found {len(urls)} candidate URLs across all government domains")
    for url in urls:
        result = process_government_url(url)
        if result:
            all_sources.append(result)

    MANIFEST_FILE.write_text("\n".join(all_sources), encoding="utf-8")
    print(f"\nDone. {len(all_sources)} sources written to {OUT_DIR}")
    print(f"Full source list saved to {MANIFEST_FILE}, keep this for your thesis's data provenance section.")
    print("\nRun scripts/build_dataset.py next to fold all of this into training data.")


if __name__ == "__main__":
    main()
