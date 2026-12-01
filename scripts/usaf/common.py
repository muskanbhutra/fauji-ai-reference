"""
Shared paths, file-name parsing and document-type profiles for the USAF
data pipeline. Every other script in scripts/usaf/ imports from here.

Folder layout (all under data/usaf/):
    raw_pdfs/        the PDFs from Google Drive (sub-folders are fine)
    ocr/             OCR'd copies of scanned PDFs (made by 02_extract.py --ocr)
    manifest.csv     one row per PDF, made by 01_inventory.py
    pilot_list.txt   the test sample, made by 01_inventory.py --pick-pilot
    raw_pages/       stage 1 output, one .jsonl per PDF (one line per page)
    clean/           stage 2 output, <doc>.json (structured) + <doc>.txt (readable)
    trace/           stage 2 output, why each raw line was kept or removed
    report/          HTML report for eyeballing the cleaning
    pretrain*.jsonl  stage 3 output
    sft*.jsonl       stage 4 output
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
USAF = ROOT / "data" / "usaf"
RAW_PDFS = USAF / "raw_pdfs"
OCR_DIR = USAF / "ocr"
MANIFEST = USAF / "manifest.csv"
PILOT_LIST = USAF / "pilot_list.txt"
RAW_PAGES = USAF / "raw_pages"
CLEAN = USAF / "clean"
TRACE = USAF / "trace"
REPORT = USAF / "report"

# ---------------------------------------------------------------------------
# Document families. Each prefix maps to one family; the family decides how
# stage 2 finds the start of the body and splits sections, and which SFT
# task types stage 4 asks for.
#
#   directive : "BY ORDER OF THE SECRETARY..." cover page, numbered paragraphs
#               (1.2.3.), Attachment 1 glossary. AFI, AFMAN, AFH, AFPD, AFMD,
#               MAJCOM instructions/manuals (AFSOCI, AFSPCI...), AFTTP, DAF*.
#   doctrine  : prose, unnumbered headings found by font size, sidebars.
#   memo      : guidance memoranda, letterhead + numbered paragraphs + an
#               attachment listing changes to a parent publication.
#   generic   : anything else; only the shared cleaning is applied.
# ---------------------------------------------------------------------------
FAMILY_BY_PREFIX = {
    # doctrine (incl. LeMay Center doctrine annexes, e.g. 3-14-annex.pdf)
    "annex": "doctrine", "afdd": "doctrine", "afdp": "doctrine", "afdn": "doctrine", "afddp": "doctrine",
    # memos
    "afgm": "memo", "dafgm": "memo",
    # directives / manuals / handbooks / policy
    "afi": "directive", "dafi": "directive",
    "afman": "directive", "dafman": "directive",
    "afh": "directive", "dafh": "directive",
    "afpd": "directive", "dafpd": "directive",
    "afmd": "directive", "dafmd": "directive",
    "afpam": "directive", "dafpam": "directive",
    "afttp": "directive",
    "afsoci": "directive", "afsocman": "directive",
    "afspci": "directive", "afspcman": "directive",
}

# Human-readable publication type, used in pub ids ("AFI 10-401") and prompts.
PUB_TYPE_NAME = {
    "annex": "Air Force Doctrine Annex",
    "afdd": "Air Force Doctrine Document", "afdp": "Air Force Doctrine Publication",
    "afdn": "Air Force Doctrine Note",
    "afgm": "Air Force Guidance Memorandum", "dafgm": "DAF Guidance Memorandum",
    "afi": "Air Force Instruction", "dafi": "DAF Instruction",
    "afman": "Air Force Manual", "dafman": "DAF Manual",
    "afh": "Air Force Handbook", "dafh": "DAF Handbook",
    "afpd": "Air Force Policy Directive", "dafpd": "DAF Policy Directive",
    "afmd": "Air Force Mission Directive", "dafmd": "DAF Mission Directive",
    "afpam": "Air Force Pamphlet", "dafpam": "DAF Pamphlet",
    "afttp": "Air Force Tactics, Techniques and Procedures",
    "afsoci": "AFSOC Instruction", "afsocman": "AFSOC Manual",
    "afspci": "AFSPC Instruction", "afspcman": "AFSPC Manual",
}

# Titles of the LeMay Center doctrine annexes, used when the PDF has no usable
# title on page 1. Any title can also be set by hand in manifest.csv ('title').
ANNEX_TITLES = {
    "1-1": "Leadership", "2-0": "Global Integrated ISR Operations", "3-0": "Operations and Planning",
    "3-01": "Counterair Operations", "3-03": "Counterland Operations", "3-04": "Countersea Operations",
    "3-05": "Special Operations", "3-10": "Force Protection", "3-12": "Cyberspace Operations",
    "3-13": "Information Operations", "3-14": "Space Operations", "3-17": "Air Mobility Operations",
    "3-27": "Homeland Operations", "3-30": "Command and Control", "3-40": "Counter-WMD Operations",
    "3-52": "Airspace Control", "3-59": "Weather Operations", "3-60": "Targeting",
    "3-70": "Strategic Attack", "3-72": "Nuclear Operations", "4-0": "Combat Support",
}
_ANNEX_RE = re.compile(r"^(?:annex[-_ ]?(\d+-\d+)|(\d+-\d+)[-_ ]?annex)", re.I)

_PREFIX_RE = re.compile(r"^([a-z]+(?:-[a-z]+)*?)(?=\d|$|_|-\d)")


def doc_id_from_path(p: Path) -> str:
    """Stable id used for every output file: lower-case stem, spaces -> _."""
    return re.sub(r"\s+", "_", p.stem.strip().lower())


def parse_name(doc_id: str) -> dict:
    """
    'afi10-401'        -> prefix afi,   number 10-401,  pub_id 'AFI 10-401'
    'afgm2024-36-01'   -> prefix afgm,  number 2024-36-01
    'afsgc-smp'        -> prefix afsgc-smp (unknown -> family decided by content)
    'dafi36-2903_afsocsup' -> prefix dafi, number 36-2903, supplement flagged
    """
    a = _ANNEX_RE.match(doc_id)
    if a:
        number = a.group(1) or a.group(2)
        return {"prefix": "annex", "number": number, "pub_id": f"Annex {number}",
                "is_supplement": False, "family_by_name": "doctrine",
                "type_name": PUB_TYPE_NAME["annex"], "known_title": ANNEX_TITLES.get(number, "")}
    m = _PREFIX_RE.match(doc_id)
    prefix = m.group(1) if m else re.match(r"^[a-z\-]*", doc_id).group(0) or "other"
    rest = doc_id[len(prefix):].lstrip("-_")
    number = re.match(r"[\dA-Za-z.\-]*", rest).group(0).rstrip("-.") if rest else ""
    is_sup = bool(re.search(r"sup\b|_sup|supplement", doc_id))
    pub_id = f"{prefix.upper()} {number}".strip() if number else doc_id.upper()
    return {
        "prefix": prefix,
        "number": number,
        "pub_id": pub_id,
        "is_supplement": is_sup,
        "family_by_name": FAMILY_BY_PREFIX.get(prefix, ""),
        "type_name": PUB_TYPE_NAME.get(prefix, "Air Force publication"),
        "known_title": "",
    }


def family_from_text(first_pages_text: str) -> str:
    """Fallback for prefixes we don't know: look at what the first pages say."""
    t = first_pages_text.upper()
    if "MEMORANDUM FOR" in t or "GUIDANCE MEMORANDUM" in t:
        return "memo"
    if "BY ORDER OF THE" in t or "COMPLIANCE WITH THIS PUBLICATION" in t:
        return "directive"
    if "DOCTRINE" in t:
        return "doctrine"
    return "generic"


# ---------------------------------------------------------------------------
# Releasability. Only "approved for public release" material should go in.
# This only FLAGS documents for you to look at; nothing is dropped silently.
# ---------------------------------------------------------------------------
RELEASE_RED_FLAGS = [
    r"CONTROLLED UNCLASSIFIED INFORMATION", r"\bCUI\b",
    r"FOR OFFICIAL USE ONLY", r"\bFOUO\b",
    r"DISTRIBUTION STATEMENT [B-F]\b",
    r"RELEASABILITY:(?![^\n]*\bno (releasability )?restrictions)[^\n]*(restrict|not releasable|limited to)",
    r"\bSECRET\b", r"\bCONFIDENTIAL\b", r"NOFORN",
]
RELEASE_RED_RE = re.compile("|".join(RELEASE_RED_FLAGS), re.IGNORECASE)


def release_flag(first_pages_text: str) -> str:
    m = RELEASE_RED_RE.search(first_pages_text)
    return m.group(0)[:60] if m else ""


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------
def read_manifest() -> list[dict]:
    if not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} not found. Run 01_inventory.py first.")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def selected_docs(args) -> list[dict]:
    """
    Which manifest rows a script should process, based on the common flags:
      --pilot        only docs listed in pilot_list.txt
      --only a,b     only these doc ids
      (default)      every doc that is not a duplicate and not excluded
    """
    rows = read_manifest()
    if getattr(args, "only", None):
        wanted = {x.strip().lower() for x in args.only.split(",")}
        return [r for r in rows if r["doc_id"] in wanted]
    if getattr(args, "pilot", False):
        if not PILOT_LIST.exists():
            raise SystemExit("pilot_list.txt missing. Run 01_inventory.py --pick-pilot first.")
        wanted = [l.strip() for l in PILOT_LIST.read_text().splitlines() if l.strip()]
        by_id = {r["doc_id"]: r for r in rows}
        return [by_id[w] for w in wanted if w in by_id]
    return [r for r in rows if not r["duplicate_of"] and r.get("exclude", "") not in ("1", "yes", "y", "true")]


def write_jsonl(path: Path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def fauji_system_prompt() -> str:
    """Read FAUJI_SYSTEM_PROMPT from the chatbot server so training matches serving."""
    src = ROOT / "server" / "chatbot_server_v2.py"
    try:
        text = src.read_text(encoding="utf-8")
        m = re.search(r"FAUJI_SYSTEM_PROMPT\s*=\s*\((.*?)\)\s*\n", text, re.S)
        if m:
            parts = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
            if parts:
                return "".join(parts)
    except OSError:
        pass
    raise SystemExit(f"Could not read FAUJI_SYSTEM_PROMPT from {src}")
