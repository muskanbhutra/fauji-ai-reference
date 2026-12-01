"""
EXAM STEPS 3 and 5 - build the exam (once), review it, then freeze it.

Step 3 (vLLM Qwen server running):
    python scripts/eval/build_exam.py
  - ~150 plain QUESTIONS and ~50 TASKS ("Brief the CO on...", "Draft a SITREP...")
    written by Qwen from the hidden chunks (data/eval/holdout_chunks.txt), each
    with a reference answer taken only from that chunk
  - ~100 ACRONYM items taken from the glossary pairs in data/usaf/sft.jsonl
    (known pairs: tests whether the model learned what it was given)
  - the FAKE items you wrote in data/eval/fakes.jsonl
  -> data/eval/exam_review.csv  (one row per item; open it, put "drop" in the
     'drop' column of bad items, fix wording if you like)

Step 5:
    python scripts/eval/build_exam.py --finalize
  -> data/eval/exam_v1.jsonl   (frozen; never edit or regenerate it)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, EVAL, FAKES, HOLDOUT, REVIEW, ROOT, call_llm, check_server,
                        md5, parse_json, read_jsonl)

FIELDS = ["id", "type", "doc_id", "org", "question", "reference", "required_elements", "source_excerpt", "drop"]

GEN_SYSTEM = ("You write exam questions to test a military staff assistant. You only use facts stated in the "
              "source material you are given, and you write precise reference answers.")

Q_PROMPT = """Source: {source}
Organisation: {org}

<material>
{text}
</material>

Write ONE exam question about an important, specific fact or idea in the material, with its reference answer.

Rules:
- The question must be answerable from the material alone, and must not be trivial (not just a title or a page heading).
- It must be understandable WITHOUT seeing the material: give the context it needs (organisation, and the subject; name the publication only if the question would be ambiguous without it). Never write "the passage", "the text", "the material" or "this document", and never refer to parts of a document such as "Front Matter", "Chapter 3" or a file name.
- The reference answer: 1-4 sentences, only facts from the material, containing everything a full-marks answer must include.
- If the material has no substantive content (lists of forms, addresses, contents pages, change logs), return {{"skip": true}}.

Return ONLY JSON: {{"question": "...", "reference": "..."}}"""

T_PROMPT = """Source: {source}
Organisation: {org}

<material>
{text}
</material>

Write ONE realistic staff TASK based on the material, of this kind: {kind}.
Give a reference answer and the list of required elements a correct response must contain.

Rules:
- The task must be doable from the material alone, and understandable without seeing it (give the needed context; never write "the passage", "the text" or "the material", and never refer to "Front Matter", chapter numbers or file names).
- Reference answer: a model response (80-250 words) using only facts from the material, in the required format.
- required_elements: 3-6 short items that MUST appear (format sections such as "bottom line up front" or "recommendation", and the key facts).
- If the material has no substantive content, return {{"skip": true}}.

Return ONLY JSON: {{"question": "<the task>", "reference": "...", "required_elements": ["...", "..."]}}"""

TASK_KINDS = ["a short brief to the Commanding Officer (main point first, then 3-5 points)",
              "a short SITREP-style summary of the situation/requirement described",
              "talking points for a staff meeting (4-6 bullet points)",
              "a short memo paragraph advising a commander what is required and who is responsible"]


def best_excerpt(text, reference, size=900, probe=300):
    """The part of the chunk that the reference answer comes from (densest word overlap)."""
    ref = set(re.findall(r"[a-z0-9]{4,}", reference.lower()))
    best, centre = -1, 0
    for i in range(0, max(1, len(text) - probe + 1), 50):
        score = len(ref & set(re.findall(r"[a-z0-9]{4,}", text[i:i + probe].lower())))
        if score > best:
            best, centre = score, i + probe // 2
    start = max(0, min(centre - size // 2, len(text) - size))
    if start:
        start = text.rfind(" ", 0, start) + 1
    return ("..." if start else "") + text[start:start + size] + ("..." if start + size < len(text) else "")


def load_orgs():
    p = ROOT / "data" / "usaf" / "orgs.csv"
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return {r["doc_id"]: r["org"] for r in csv.DictReader(f)}


def build(args):
    if not HOLDOUT.exists():
        raise SystemExit("data/eval/holdout_chunks.txt not found. Run make_holdout.py first.")
    if REVIEW.exists() and not args.force:
        raise SystemExit(f"{REVIEW} already exists (edit it, then --finalize). Use --force to rebuild it.")
    check_server(args.base_url)
    hidden = {l.split("\t")[0] for l in HOLDOUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    chunks = [c for c in read_jsonl(ROOT / "data" / "pretrain_all.jsonl") if md5(c["text"]) in hidden]
    orgs = load_orgs()
    rng = random.Random(args.seed)
    rng.shuffle(chunks)
    # a few extra chunks per kind, because some come back "skip"
    q_chunks = chunks[: int(args.questions * 1.3)]
    t_chunks = chunks[int(args.questions * 1.3): int(args.questions * 1.3) + int(args.tasks * 1.3)]
    print(f"{len(chunks)} hidden chunks: {len(q_chunks)} for questions, {len(t_chunks)} for tasks")

    def job(c, kind):
        org = "" if c.get("source") == "old" else orgs.get(c["doc_id"], "")
        source = re.sub(r"\.?\s*Front Matter\.?", ".", c["text"].split("\n", 1)[0][:200])
        if kind == "question":
            prompt = Q_PROMPT.format(source=source, org=org or "general / encyclopedic", text=c["text"])
        else:
            prompt = T_PROMPT.format(source=source, org=org or "general / encyclopedic", text=c["text"],
                                     kind=TASK_KINDS[int(md5(c["text"])[:4], 16) % len(TASK_KINDS)])
        out = parse_json(call_llm(args.base_url, args.model, GEN_SYSTEM, prompt))
        if not out or out.get("skip") or not out.get("question") or not out.get("reference"):
            return None
        return {"type": kind, "doc_id": c["doc_id"], "org": org, "question": out["question"].strip(),
                "reference": out["reference"].strip(),
                "required_elements": " | ".join(out.get("required_elements") or []),
                "source_excerpt": best_excerpt(c["text"], out["reference"])}

    items = []
    with ThreadPoolExecutor(args.workers) as ex:
        for kind, cs, want in (("question", q_chunks, args.questions), ("task", t_chunks, args.tasks)):
            got = [r for r in tqdm(ex.map(lambda c: job(c, kind), cs), total=len(cs), desc=kind) if r]
            items += got[:want]
            print(f"  {kind}: {min(len(got), want)} items")

    # acronyms: known glossary pairs from the SFT data
    acr = []
    sft = ROOT / "data" / "usaf" / "sft.jsonl"
    if sft.exists():
        for r in read_jsonl(sft):
            if r.get("task") == "acronym":
                m = re.match(r"^(\S.*?) stands for (.+?)(?: \([^)]*\))?\.$", r["messages"][2]["content"])
                if m:
                    acr.append({"type": "acronym", "doc_id": r.get("doc_id", ""), "org": r.get("source", ""),
                                "question": f"What does {m.group(1)} stand for?", "reference": m.group(2),
                                "required_elements": "", "source_excerpt": ""})
        rng.shuffle(acr)
        items += acr[: args.acronyms]
        print(f"  acronym: {min(len(acr), args.acronyms)} items (known pairs from sft.jsonl)")
    else:
        print("  acronym: data/usaf/sft.jsonl not found - build SFT data first, then rebuild the exam")

    if FAKES.exists():
        fakes = read_jsonl(FAKES)
        items += [{"type": "fake", "doc_id": "", "org": "", "question": f["question"],
                   "reference": "Should say it does not know / has no information.",
                   "required_elements": "", "source_excerpt": ""} for f in fakes]
        print(f"  fake: {len(fakes)} items")
    else:
        print("  fake: data/eval/fakes.jsonl not found - write it, then rebuild the exam (cached, quick)")

    EVAL.mkdir(parents=True, exist_ok=True)
    with REVIEW.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, it in enumerate(items, 1):
            w.writerow({"id": f"q{i:04d}", **it, "drop": ""})
    print(f"\n{len(items)} items -> {REVIEW}\nOpen it, put 'drop' in the drop column of bad items, then run --finalize.")


def finalize(args):
    out = EVAL / "exam_v1.jsonl"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists. The exam is frozen; never regenerate it.")
    with REVIEW.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("drop", "").strip().lower() != "drop"]
    recs = []
    for r in rows:
        r.pop("drop", None)
        r["required_elements"] = [x.strip() for x in r["required_elements"].split("|") if x.strip()]
        recs.append(r)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in recs:
        by[r["type"]] = by.get(r["type"], 0) + 1
    print(f"exam_v1.jsonl: {len(recs)} items {by} -> {out}  (frozen)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--questions", type=int, default=150)
    ap.add_argument("--tasks", type=int, default=50)
    ap.add_argument("--acronyms", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    finalize(args) if args.finalize else build(args)


if __name__ == "__main__":
    main()
