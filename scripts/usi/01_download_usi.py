"""
USI STEP 1 - download the free publications of the USI of India (https://usiofindia.org).

Sections downloaded (Books, Fortnightly First and anything without a free PDF are skipped):
    yearbook         publications.php?category=1   Strategic Year Book (free years only)
    monograph        publications.php?category=2
    occasional       publications.php?category=3   Occasional Papers
    journal          publications.php?category=4   Journal 2001-today: the PER-ARTICLE PDFs of each issue
    journal_archive  publications.php?category=9   Journal 1931-2000 (scanned, one PDF per issue)
    perspective      publications.php?category=5   Strategic Perspectives
    paper            papers.php                    archived papers (scanned)

Polite: one request every --delay seconds (default 5); each URL is tried 3 times before it is given up.
Resumable: section/issue pages are cached in data/usi/page_cache/ and PDFs already in sources.csv are skipped,
so you can stop (Ctrl-C) or lose the connection and simply run the same command again.

    python scripts/usi/01_download_usi.py --list-only         # 1. only find the links -> data/usi/links.csv, check it
    python scripts/usi/01_download_usi.py                     # 2. download everything (a few hours; run in screen)
    python scripts/usi/01_download_usi.py --categories perspective,paper     # only some sections

-> data/usi/raw_pdfs/<doc_id>.pdf
-> data/usi/sources.csv   doc_id, file, category, title, date, url, page_url, bytes   (one row per PDF)
-> data/usi/failed.csv    links that did not give a PDF (broken links etc.)
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from html.parser import HTMLParser
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

import requests

from common_usi import FAILED, RAW_PDFS, SOURCE_FIELDS, SOURCES, USI, md5, slug

BASE = "https://usiofindia.org/"
SECTIONS = [  # order matters: a PDF found twice is kept under the first section
    ("journal", "publications.php?category=4"),
    ("journal_archive", "publications.php?category=9"),
    ("yearbook", "publications.php?category=1"),
    ("monograph", "publications.php?category=2"),
    ("occasional", "publications.php?category=3"),
    ("perspective", "publications.php?category=5"),
    ("paper", "papers.php"),
]
JUNK_TEXT = re.compile(r"^(read more|download|view( as pdf)?|buy now|price\b|rs\.?\s|₹|pages?\b|\d+\s*pages?|"
                       r"click here|more|home|next|previous|pdf)\b", re.I)
DATE_RE = re.compile(r"\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})\b")
ARTICLE_PDF_RE = re.compile(r"-\d+-\d+\.pdf$", re.I)       # per-article journal PDFs end in -<from>-<to>.pdf


class Page(HTMLParser):
    """Flattens a page into text pieces and links, in reading order, remembering for each text whether it is in a
    heading (h1-h6) and which table row it belongs to."""

    def __init__(self):
        super().__init__()
        self.events = []          # ("text", str, in_heading, row_id) or ("link", href, anchor_text, row_id)
        self._href, self._atext, self._skip, self._head, self._row, self._nrow = None, [], 0, 0, None, 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._head += 1
        elif tag == "tr":
            self._nrow += 1
            self._row = self._nrow
        elif tag == "a":
            self._href = dict(attrs).get("href")
            self._atext = []

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6") and self._head:
            self._head -= 1
        elif tag == "tr":
            self._row = None
        elif tag == "a" and self._href is not None:
            self.events.append(("link", self._href, " ".join(self._atext).strip(), self._row))
            self._href = None

    def handle_data(self, data):
        if self._skip:
            return
        t = " ".join(data.split())
        if not t:
            return
        if self._href is not None:
            self._atext.append(t)
            return
        self.events.append(("text", t, self._head > 0, self._row))


def norm_url(page_url: str, href: str) -> str:
    u = urljoin(page_url, href.strip())
    p = urlsplit(u)
    return urlunsplit((p.scheme, p.netloc, quote(unquote(p.path), safe="/"), p.query, ""))


def is_pdf(u: str) -> bool:
    return urlsplit(u).path.lower().endswith(".pdf")


def is_detail(u: str) -> bool:
    return "publication-details.php" in u and "id=" in u


AUTHOR_RE = re.compile(
    r"^(Air (Chief |Vice )?Marshal|Air Cmde|Air Commodore|Vice Admiral|Rear Admiral|Admiral|Lt Gen|Lieutenant General|"
    r"Maj Gen|Major General|Brig\b|Brigadier|Col\b|Colonel|Lt Col|Gen\b|General\b|Cmde|Commodore|Capt\b|Captain|"
    r"Cdr\b|Commander|Wg Cdr|Gp Capt|Sqn Ldr|Dr\b|Prof\b|Shri\b|Smt\b|Mr\b|Ms\b|Mrs\b|Amb\b|Ambassador)"
    r"|\(Retd\.?\)|,\s*(PVSM|AVSM|UYSM|YSM|VSM|SM|VM|IFS|IAS|IPS)\b")


def _useful(t):
    return (len(re.findall(r"[A-Za-z]", t)) >= 4 and not JUNK_TEXT.match(t)
            and not (DATE_RE.search(t) and len(t.split()) <= 4)                  # "Date: 15-06-2026"
            and not re.fullmatch(r"[\d\s.:/-]+", t))


LABEL_RE = re.compile(r"^(authors?|editors?|by)\s*:?\s*$", re.I)
HEADER_CELL = re.compile(r"^(s\.?\s*no\.?|sr\.?\s*no\.?|title|author|paper name|actions|view.*)$", re.I)


def _date(texts):
    for k, t in enumerate(texts):
        m = DATE_RE.search(t)
        if m:
            return m.group(1)
        if re.match(r"^year\s*:?$", t, re.I) and k + 1 < len(texts) and re.fullmatch(r"\d{4}", texts[k + 1]):
            return texts[k + 1]
    return ""


def items(html: str, page_url: str):
    """Every PDF / detail link on a page with its title, author and date, read from the page structure:
      cards (listing pages): title = the card's heading; author = the text after "Author:" / "Editor:"
      table rows (journal issue pages, papers.php): title = first text cell after the serial number,
                                                    author = the next cell (if any)
    A second link of the same card ("Read More" then "Download") gets the same details."""
    pg = Page()
    pg.feed(html)
    seg, out, prev = [], [], None          # seg = texts since the previous PDF/detail link (= this card)
    rows = defaultdict(list)               # table row -> its texts
    for ev in pg.events:
        if ev[0] == "text":
            seg.append((ev[1], ev[2]))
            if ev[3] is not None:
                rows[ev[3]].append(ev[1])
            continue
        _, href, atext, row = ev
        if not href or href.startswith(("mailto:", "javascript:", "#")):
            continue
        u = norm_url(page_url, href)
        if re.match(r"^buy\s*now", atext, re.I) and prev is not None and not seg:
            prev["paid"] = True                               # same card has "Buy Now": a paid publication
            continue
        if "usiofindia.org" not in urlsplit(u).netloc or not (is_pdf(u) or is_detail(u)):
            continue
        texts = [t for t, _ in seg]
        if row is not None:                                   # table row
            cells = [t for t in rows[row] if not HEADER_CELL.match(t)]
            while cells and re.fullmatch(r"[\d.\s]+", cells[0]):
                cells = cells[1:]
            title = cells[0] if cells else ""
            author = cells[1] if len(cells) > 1 else ""
            date = _date(cells)
        elif seg:                                             # card
            heads = [t for t, h in seg if h]
            title = heads[-1] if heads else ""
            author = ""
            for k, t in enumerate(texts):
                if LABEL_RE.match(t) and k + 1 < len(texts):
                    author = texts[k + 1]
                elif re.match(r"^(authors?|editors?)\s*:\s*\S", t, re.I):
                    author = t.split(":", 1)[1].strip()
            if not title:                                     # no heading: last useful non-author text
                cand = [t for t in texts if _useful(t) and not LABEL_RE.match(t) and t != author]
                title = cand[-1] if cand else (atext if _useful(atext) else "")
            date = _date(texts[-12:])
        elif prev is not None:                                # second link of the same card
            title, author, date = prev["title"], prev["author"], prev["date"]
        else:
            title, author, date = (atext if _useful(atext) else ""), "", ""
        prev = {"url": u, "title": title[:200], "author": author[:150], "date": date,
                "kind": "pdf" if is_pdf(u) else "detail"}
        out.append(prev)
        seg = []
    return out


class Client:
    """Polite HTTP client: one request every `delay` seconds, 3 tries per URL, and HTML pages cached on disk
    (data/usi/page_cache/) so a rerun does not fetch pages it already has."""

    def __init__(self, delay, ua, cache_dir=None):
        self.delay, self.last = delay, 0.0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = ua
        self.cache = cache_dir
        self.fetched = 0

    def get(self, url, tries=3):
        """-> requests.Response, or None after 3 failed tries (network error or HTTP 5xx)."""
        for k in range(tries):
            wait = self.delay - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.s.get(url, timeout=120)
                if r.status_code < 500:
                    return r
            except requests.RequestException as e:
                print(f"    retry {k + 1}/{tries} {url} ({type(e).__name__})")
            finally:
                self.last = time.time()
            time.sleep(10 * (k + 1))
        return None

    def page(self, url):
        """HTML text of a listing/issue page (from the cache if already fetched), or None."""
        cp = self.cache / f"{md5(url)}.html" if self.cache else None
        if cp and cp.exists():
            return cp.read_text(encoding="utf-8")
        r = self.get(url)
        if r is None or r.status_code != 200:
            print(f"    could not open {url} ({'no answer' if r is None else 'HTTP %d' % r.status_code})")
            return None
        self.fetched += 1
        if cp:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(r.text, encoding="utf-8")
        return r.text


def find_links(client, cats):
    """Walk the listing pages (and issue/detail pages where needed) -> list of PDFs to download."""
    found, seen = [], set()

    def add(cat, it, page_url):
        if it["url"] in seen:
            return
        seen.add(it["url"])
        found.append({**it, "category": cat, "page_url": page_url})

    for cat, path in SECTIONS:
        if cat not in cats:
            continue
        lurl = BASE + path
        html = client.page(lurl)
        if html is None:
            print(f"[{cat}] listing page could not be opened - rerun later, everything else is kept")
            continue
        its = items(html, lurl)
        details = [i for i in its if i["kind"] == "detail"]
        pdfs = [i for i in its if i["kind"] == "pdf"]
        before = len(found)
        if cat == "journal":
            # each issue page lists its articles; take the per-article PDFs (else the full-issue PDF)
            issues = list(dict((x["url"], x) for x in details).values())
            for k, d in enumerate(issues, 1):
                if k % 10 == 0:
                    print(f"    [{cat}] issue pages {k}/{len(issues)}")
                html_d = client.page(d["url"])
                if html_d is None:
                    continue
                inner = [i for i in items(html_d, d["url"]) if i["kind"] == "pdf"]
                arts = [i for i in inner if ARTICLE_PDF_RE.search(urlsplit(i["url"]).path)]
                for i in (arts or inner):
                    add(cat, {**i, "title": f"{d['title']} - {i['title']}" if d["title"] else i["title"],
                              "date": i["date"] or d["date"]}, d["url"])
            # issues listed with only a full-issue PDF (no issue page)
            detail_titles = {d["title"] for d in details if d["title"]}
            for i in pdfs:
                if not i["title"] or i["title"] not in detail_titles:
                    add(cat, i, lurl)
        else:
            for i in pdfs:
                add(cat, i, lurl)
            # cards with only a "Read More" link: look for the PDF on the detail page
            titled_pdfs = {p["title"] for p in pdfs if p["title"]}
            for d in dict((x["url"], x) for x in details).values():
                if (d["title"] and d["title"] in titled_pdfs) or d.get("paid"):
                    continue                                   # PDF already on the card, or paid (Buy Now)
                html_d = client.page(d["url"])
                if html_d is None:
                    continue
                for i in [i for i in items(html_d, d["url"]) if i["kind"] == "pdf"][:3]:
                    add(cat, {**i, "title": d["title"] or i["title"], "author": d.get("author") or i.get("author", ""),
                              "date": i["date"] or d["date"]}, d["url"])
        print(f"[{cat}] {len(found) - before} PDFs found")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true", help="only find the links -> data/usi/links.csv")
    ap.add_argument("--categories", default=",".join(c for c, _ in SECTIONS))
    ap.add_argument("--delay", type=float, default=5.0, help="seconds between requests (be polite)")
    ap.add_argument("--contact", default="", help="optional contact (e.g. your email) added to the User-Agent")
    args = ap.parse_args()

    cats = set(args.categories.split(","))
    ua = "Mozilla/5.0 (compatible; fauji-llm research corpus builder)" + (f"; contact {args.contact}" if args.contact else "")
    client = Client(args.delay, ua, USI / "page_cache")
    USI.mkdir(parents=True, exist_ok=True)

    print("Finding links (one request every %.0f s)..." % args.delay)
    links = find_links(client, cats)
    with (USI / "links.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "title", "author", "date", "url", "page_url"], extrasaction="ignore")
        w.writeheader()
        w.writerows(links)
    print(f"{len(links)} PDF links -> {USI / 'links.csv'}")
    if args.list_only:
        print("Open links.csv and check the titles look like real publications, then run without --list-only.")
        return

    RAW_PDFS.mkdir(parents=True, exist_ok=True)
    done = {}
    if SOURCES.exists():
        with SOURCES.open(newline="", encoding="utf-8") as f:
            done = {r["url"]: r for r in csv.DictReader(f)}
    used_ids = {r["doc_id"] for r in done.values()}
    new_src = not SOURCES.exists()
    new_fail = not FAILED.exists()
    with SOURCES.open("a", newline="", encoding="utf-8") as fs, FAILED.open("a", newline="", encoding="utf-8") as ff:
        ws = csv.DictWriter(fs, fieldnames=SOURCE_FIELDS)
        wf = csv.DictWriter(ff, fieldnames=["category", "title", "url", "reason"])
        if new_src:
            ws.writeheader()
        if new_fail:
            wf.writeheader()
        todo = [l for l in links if l["url"] not in done]
        print(f"{len(todo)} to download ({len(links) - len(todo)} already done)")
        for n, l in enumerate(todo, 1):
            base = slug(unquote(urlsplit(l["url"]).path.rsplit("/", 1)[-1]), 60)
            doc_id = f"usi_{l['category']}_{base}"
            if doc_id in used_ids:
                doc_id += "_" + md5(l["url"])[:6]
            r = client.get(l["url"])
            ok = r is not None and r.status_code == 200 and r.content[:5] == b"%PDF-"
            reason = "" if ok else ("no answer after 3 tries" if r is None else f"HTTP {r.status_code}, not a PDF")
            if not ok:
                wf.writerow({"category": l["category"], "title": l["title"], "url": l["url"], "reason": reason})
                ff.flush()
                print(f"  [{n}/{len(todo)}] FAILED {l['url']} ({reason})")
                continue
            (RAW_PDFS / f"{doc_id}.pdf").write_bytes(r.content)
            used_ids.add(doc_id)
            ws.writerow({"doc_id": doc_id, "file": f"{doc_id}.pdf", "category": l["category"], "title": l["title"],
                         "author": l.get("author", ""), "date": l["date"], "url": l["url"], "page_url": l["page_url"], "bytes": len(r.content)})
            fs.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  [{n}/{len(todo)}] {doc_id}")
    print(f"Done. PDFs in {RAW_PDFS}, list in {SOURCES}, failures in {FAILED}")


if __name__ == "__main__":
    sys.exit(main())
