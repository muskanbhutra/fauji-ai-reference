"""Shared helpers for the exam scripts (paths, calling the vLLM Qwen server, JSON parsing)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
EVAL = ROOT / "data" / "eval"
HOLDOUT = EVAL / "holdout_chunks.txt"
FAKES = EVAL / "fakes.jsonl"
REVIEW = EVAL / "exam_review.csv"
CACHE = EVAL / "cache"
SCORECARD = EVAL / "scorecard.csv"

sys.path.insert(0, str(ROOT / "scripts" / "usaf"))
from common import fauji_system_prompt  # noqa: E402,F401  (same system prompt as the chatbot server)

DEFAULT_URL = "http://localhost:8100/v1"
DEFAULT_MODEL = "Qwen/Qwen3.8-27B-FP8"

# Added to the system prompt by run_exam.py --style-prompt (the "register prompt" baseline).
REGISTER_NOTE = (" Write in the register of Indian Armed Forces and NATO staff doctrine: lead with the main point; "
                 "be formal, precise and concise; use correct service terminology and abbreviations; use British/Indian "
                 "spelling. For staff products use the standard formats (bottom line up front, numbered paragraphs; for "
                 "an appreciation: Aim, Factors, Deductions, Recommendation).")


def exam_dirs(exam_path):
    """Answer folder, marks folder and scorecard for an exam file.
    exam_v1 keeps the original names; any other exam gets its own (e.g. answers_exam_reasoning_v1/)."""
    stem = Path(exam_path).stem
    if stem == "exam_v1":
        return EVAL / "answers", EVAL / "marks", SCORECARD
    return EVAL / f"answers_{stem}", EVAL / f"marks_{stem}", EVAL / f"scorecard_{stem}.csv"


def org_group(org: str) -> str:
    """Organisation -> indian / nato / us / other (used for balancing and per-source scores)."""
    o = (org or "").lower()
    if "nato" in o:
        return "nato"
    if "india" in o or "drdo" in o or "idsa" in o:
        return "indian"
    if o.startswith("us") or "usaf" in o or "united states" in o:
        return "us"
    return "other"


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, recs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def check_server(url):
    import requests
    try:
        requests.get(url.rstrip("/") + "/models", timeout=10).raise_for_status()
    except Exception as e:
        raise SystemExit(f"Cannot reach the vLLM server at {url} ({e}). Start it first (see the steps).")


def call_llm(url, model, system, prompt, max_tokens=1500, temperature=0.3, retries=4, cache=None):
    """One chat request to the vLLM server, thinking off. Cached on disk by prompt."""
    import requests
    cache = Path(cache) if cache else CACHE
    cache.mkdir(parents=True, exist_ok=True)
    key = md5(f"{model}|{temperature}|{system}|{prompt}")
    cp = cache / f"{key}.txt"
    if cp.exists():
        return cp.read_text(encoding="utf-8")
    body = {"model": model, "temperature": temperature, "top_p": 0.8, "top_k": 20, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(url.rstrip("/") + "/chat/completions", json=body, timeout=900)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content") or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            tmp = cp.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, cp)                      # atomic: parallel identical requests never see half a file
            return text
        except Exception as e:
            time.sleep(2 ** attempt * 5)
            last = e
    print(f"  server error: {last}")
    return None


def parse_json(text, want=dict):
    """First JSON object/array in the text, or None."""
    if not text:
        return None
    pat = r"\{.*\}" if want is dict else r"\[.*\]"
    m = re.search(pat, text, re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
        return v if isinstance(v, want) else None
    except json.JSONDecodeError:
        return None


def words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def load_orgs() -> dict:
    """doc_id -> organisation, from data/usaf/orgs.csv (empty dict if missing)."""
    import csv
    p = ROOT / "data" / "usaf" / "orgs.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {r["doc_id"]: r["org"] for r in csv.DictReader(f)}


def hidden_md5s() -> set:
    """md5s of the hidden exam chunks (never used for training)."""
    if not HOLDOUT.exists():
        return set()
    return {l.split("\t")[0] for l in HOLDOUT.read_text(encoding="utf-8").splitlines() if l.strip()}
