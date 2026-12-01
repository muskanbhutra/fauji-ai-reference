"""
STEP 4 - Visual check. Builds data/usaf/report/cleaning_report.html so you can
SEE what the cleaning did, document by document:

  - a summary table: pages, % text removed, sections, tables, glossary
    entries and warnings for every document
  - for each document, up to 4 sample pages (where the body starts, a middle
    page, a page with a table, the glossary), each shown as three columns:
        [ picture of the PDF page | raw lines, colour-coded | cleaned paragraphs ]
    Raw lines that were removed are struck through and coloured by reason:
    header/footer, front matter, TOC, table (replaced by markdown), glossary,
    signature, back matter.
  - the first section headings and glossary pairs that were parsed

Open the HTML file in any browser. Use it after every change to the cleaning
rules until the pilot documents look right.

Run:
    python scripts/usaf/04_report.py --pilot
    python scripts/usaf/04_report.py --only afi10-401,afgm2024-36-01
    python scripts/usaf/04_report.py --worst 15    # the 15 docs with most text removed
"""
from __future__ import annotations

import argparse
import base64
import html
import json

import pymupdf

from common import CLEAN, OCR_DIR, RAW_PDFS, REPORT, TRACE, selected_docs

COLORS = {
    "keep": ("#1a1a1a", ""), "front": ("#0f766e", "front matter (kept)"),
    "header_footer": ("#8a8a8a", "header/footer"),
    "front_matter": ("#c2410c", "cover / admin"), "toc": ("#7c3aed", "TOC"),
    "table": ("#0369a1", "table (replaced by clean rows)"), "glossary": ("#15803d", "glossary"),
    "signature": ("#a16207", "signature"), "footnote": ("#be185d", "footnote"), "figure": ("#0d9488", "figure labels"),
    "boilerplate": ("#8a8a8a", "boilerplate"), "back_matter": ("#a16207", "back matter"),
}

CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1a1a1a;background:#fafafa}
h1{font-size:22px} h2{margin-top:48px;border-top:3px solid #333;padding-top:12px}
table.s{border-collapse:collapse;font-size:13px} table.s td,table.s th{border:1px solid #ccc;padding:4px 8px}
table.s tr.w td{background:#fff4e5}
.page{display:grid;grid-template-columns:320px 1fr 1fr;gap:12px;margin:18px 0;background:#fff;border:1px solid #ddd;padding:10px}
.page img{width:320px;border:1px solid #ccc}
.col{font:12px/1.4 ui-monospace,Menlo,monospace;white-space:pre-wrap;max-height:560px;overflow:auto;border:1px solid #eee;padding:6px}
.clean p{margin:0 0 8px;font:13px/1.45 Georgia,serif;white-space:normal}
.clean .h{font-weight:700;font-family:system-ui}
.clean .ch{background:#1a1a1a;color:#fff;padding:2px 6px;font-family:system-ui}
.clean .sec{color:#0369a1;font-family:system-ui;font-weight:600}
.clean pre{background:#eef6ff;padding:4px;white-space:pre-wrap}
.rm{text-decoration:line-through}
.legend span{margin-right:14px;font-size:12px}
.warn{color:#b45309;font-weight:600}
.g{font-size:12px;columns:2}
"""


def page_img(pdf_path, pno, zoom=0.75):
    try:
        with pymupdf.open(pdf_path) as doc:
            pix = doc[pno - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
            return "data:image/jpeg;base64," + base64.b64encode(pix.tobytes("jpeg", jpg_quality=60)).decode()
    except Exception:
        return ""


def pick_pages(d, trace):
    pages = sorted(int(p) for p in trace["pages"])
    body_pages = [int(p) for p, ls in trace["pages"].items() if any(s in ("keep", "front") for _, s in ls)]
    chosen = []
    if body_pages:
        chosen.append(min(body_pages))
        chosen.append(sorted(body_pages)[len(body_pages) // 2])
    tbl = [p["page"] for s in d["sections"] for p in s["paras"] if p["kind"] == "table"]
    if tbl:
        chosen.append(tbl[0])
    gl = [int(p) for p, ls in trace["pages"].items() if any(s == "glossary" for _, s in ls)]
    if gl:
        chosen.append(min(gl))
    if not chosen and pages:
        chosen = pages[:2]
    out = []
    for p in chosen:
        if p not in out:
            out.append(p)
    return out[:4]


def doc_section(row, d, trace):
    e = html.escape
    pdf = OCR_DIR / f"{row['doc_id']}.pdf"
    if not pdf.exists():
        pdf = RAW_PDFS / row["file"]
    s = d["stats"]
    h = [f"<h2 id='{e(row['doc_id'])}'>{e(d['pub_id'])} — {e(d.get('title', ''))}</h2>",
         f"<div>family <b>{e(d['family'])}</b> · date {e(d.get('date', ''))} · {s['pages']} pages · "
         f"{s['removed_pct']}% removed · {s['sections']} sections · {s['tables']} tables · "
         f"{s['acronyms']} acronyms · {s['terms']} terms · {s.get('dropped_paras', 0)} junk paras dropped"
         + (f" · changes <b>{e(d['parent_pub'])}</b>" if d.get("parent_pub") else "") + "</div>"]
    if d["warnings"]:
        h.append(f"<div class='warn'>⚠ {e('; '.join(d['warnings']))}</div>")
    for pno in pick_pages(d, trace):
        raw = []
        for t, st in trace["pages"].get(str(pno), []):
            color, label = COLORS.get(st, ("#000", st))
            cls = "" if st in ("keep", "front") else " class='rm'"
            tip = f" title='{label}'" if label else ""
            raw.append(f"<span style='color:{color}'{cls}{tip}>{e(t)}</span>")
        clean = []
        last_ch = None
        for sec in d["sections"]:
            if sec["paras"] and sec["paras"][0]["page"] == pno:
                if sec["chapter"] and sec["chapter"] != last_ch:
                    clean.append(f"<p class='ch'>{e(sec['chapter'])}</p>")
                if sec["heading"]:
                    clean.append(f"<p class='sec'>§ {e(sec['heading'])}</p>")
            last_ch = sec["chapter"]
            for p in sec["paras"]:
                if p["page"] == pno:
                    if p["kind"] == "table":
                        clean.append(f"<pre>{e(p['text'])}</pre>")
                    else:
                        cls = " class='h'" if p["kind"] == "heading" else ""
                        clean.append(f"<p{cls}>{e(p['text'])}</p>")
        img = page_img(pdf, pno)
        h.append(f"<div class='page'><div><b>page {pno}</b><br>"
                 + (f"<img src='{img}'>" if img else "(image unavailable)") + "</div>"
                 f"<div class='col'><b>RAW (extracted)</b>\n" + "\n".join(raw) + "</div>"
                 f"<div class='col clean'><b>CLEAN (paragraphs starting on this page)</b>"
                 + ("".join(clean) or "<p><i>nothing kept from this page</i></p>") + "</div></div>")
    heads = [f"{x['chapter']} › {x['heading']}" for x in d["sections"][:25]]
    h.append("<details><summary>First 25 sections detected</summary><ol>"
             + "".join(f"<li>{e(x)}</li>" for x in heads) + "</ol></details>")
    g = d["glossary"]
    items = [f"<li><b>{e(x['term'])}</b> — {e(x['definition'][:160])}</li>" for x in g["acronyms"][:15]]
    items += [f"<li><b>{e(x['term'])}</b> — {e(x['definition'][:200])}</li>" for x in g["terms"][:10]]
    if items:
        h.append("<details><summary>Glossary pairs parsed (sample)</summary><ul class='g'>"
                 + "".join(items) + "</ul></details>")
    if trace.get("dropped_paras"):
        h.append("<details><summary>Paragraphs dropped as junk (sample)</summary><ul>"
                 + "".join(f"<li>{e(x)}</li>" for x in trace["dropped_paras"][:20]) + "</ul></details>")
    return "\n".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--worst", type=int, help="only the N docs with the highest %% removed")
    ap.add_argument("--out", default="cleaning_report.html")
    args = ap.parse_args()

    loaded = []
    for r in selected_docs(args):
        cp, tp = CLEAN / f"{r['doc_id']}.json", TRACE / f"{r['doc_id']}.json"
        if cp.exists() and tp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            if "error" not in d:
                loaded.append((r, d, json.loads(tp.read_text(encoding="utf-8"))))
    if args.worst:
        loaded = sorted(loaded, key=lambda x: -x[1]["stats"]["removed_pct"])[: args.worst]
    if not loaded:
        raise SystemExit("Nothing to report. Run 02_extract.py and 03_clean.py first.")

    e = html.escape
    rows = []
    for r, d, _ in loaded:
        s = d["stats"]
        cls = " class='w'" if d["warnings"] else ""
        rows.append(f"<tr{cls}><td><a href='#{e(r['doc_id'])}'>{e(r['doc_id'])}</a></td><td>{e(d['family'])}</td>"
                    f"<td>{s['pages']}</td><td>{s['raw_chars']:,}</td><td>{s['clean_chars']:,}</td>"
                    f"<td>{s['removed_pct']}%</td><td>{s['sections']}</td><td>{s['tables']}</td>"
                    f"<td>{s['acronyms']}</td><td>{s['terms']}</td><td>{e('; '.join(d['warnings']))}</td></tr>")
    legend = "".join(f"<span style='color:{c}'>■ {l or 'kept'}</span>" for c, l in COLORS.values())
    body = (f"<h1>USAF cleaning report — {len(loaded)} documents</h1>"
            f"<div class='legend'>{legend}</div><br>"
            "<table class='s'><tr><th>doc</th><th>family</th><th>pages</th><th>raw chars</th><th>clean chars</th>"
            "<th>removed</th><th>sections</th><th>tables</th><th>acronyms</th><th>terms</th><th>warnings</th></tr>"
            + "".join(rows) + "</table>"
            + "".join(doc_section(r, d, t) for r, d, t in loaded))
    REPORT.mkdir(parents=True, exist_ok=True)
    out = REPORT / args.out
    out.write_text(f"<!doctype html><meta charset='utf-8'><title>USAF cleaning report</title>"
                   f"<style>{CSS}</style>{body}", encoding="utf-8")
    print(f"Report written: {out}  (open it in a browser)")


if __name__ == "__main__":
    main()
