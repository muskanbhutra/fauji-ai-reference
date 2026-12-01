"""
Build the REASONING exam (once): can the model APPLY doctrine to a situation?

Source: only the hidden chunks (data/eval/holdout_chunks.txt), which are never used for training.
Needs the vLLM Qwen server running.

    python scripts/eval/build_reasoning_exam.py            # -> data/eval/exam_reasoning_v1.jsonl (frozen)

Steps (all automatic):
  1. screen   : the judge keeps hidden chunks that contain doctrine that can be APPLIED
                (principles, responsibilities, procedures, planning considerations)
  2. generate : for each, a short fictional scenario + staff task, 3-5 required reasoning points
                (each = a principle from the chunk applied to the scenario) and a reference appreciation
  3. check    : the judge rejects items whose points are not supported by the chunk, are given away
                by the scenario, or are too vague to mark
  4. keep     : up to --n items (default 40), spread over indian / nato / us / other sources
-> data/eval/exam_reasoning_v1.jsonl and data/eval/exam_reasoning_review.md (skim ~10 items)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, EVAL, ROOT, call_llm, check_server, hidden_md5s, load_orgs, md5,
                        org_group, parse_json, read_jsonl)

OUT = EVAL / "exam_reasoning_v1.jsonl"
REVIEW = EVAL / "exam_reasoning_review.md"
SYSTEM = "You are an experienced military staff college instructor writing and checking exam items. Return only JSON."

SCREEN = """<material>
{text}
</material>

Does this material contain military doctrine that an officer could APPLY to a situation - principles, command
responsibilities, procedures, planning considerations or criteria for a decision? (Pure history, organisation charts,
lists of forms, definitions only, or administrative text do not count.)
Return ONLY JSON: {{"applicable": true|false, "topic": "<what doctrine, in a few words>"}}"""

GEN = """Source: {source}

<material>
{text}
</material>

Write ONE reasoning exam item that tests whether an officer can APPLY the doctrine in this material.

1. "scenario": a short, realistic, fictional situation (3-5 sentences, invented names and units) in which this doctrine
   must be applied. Do NOT copy wording from the material and do NOT state the doctrine or the answer in the scenario.
2. "task": one sentence tasking, e.g. "As the SO2 Ops, give your appreciation and recommendation to the commander."
3. "required_points": 3-5 points a correct answer must make. Each point applies ONE specific principle/responsibility/
   procedure from the material to a specific detail of the scenario ("X applies because Y -> therefore Z").
4. "reference": a model answer (150-300 words) organised as Aim, Factors, Deductions, Recommendation, using only
   doctrine from the material.

Return ONLY JSON: {{"scenario": "...", "task": "...", "required_points": ["...", "..."], "reference": "..."}}"""

CHECK = """<material>
{text}
</material>

Exam item:
SCENARIO: {scenario}
TASK: {task}
REQUIRED POINTS:
{points}

Check the item strictly:
(a) every required point is supported by doctrine in the material;
(b) the scenario does not already state the required points (the officer must reason to them);
(c) each point is specific enough that a marker can decide clearly whether an answer made it;
(d) the scenario is realistic and the task is clear.
Return ONLY JSON: {{"ok": true|false, "reason": "..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        raise SystemExit(f"{OUT} already exists. The exam is frozen; never regenerate it once models are tested.")
    check_server(args.base_url)

    hidden = hidden_md5s()
    if not hidden:
        raise SystemExit("data/eval/holdout_chunks.txt not found.")
    orgs = load_orgs()
    chunks = [c for c in read_jsonl(ROOT / "data" / "pretrain_all.jsonl") if md5(c["text"]) in hidden]
    for c in chunks:
        c["org"] = "" if c.get("source") == "old" else orgs.get(c["doc_id"], "")
        c["group"] = org_group(c["org"])
    rng = random.Random(args.seed)
    rng.shuffle(chunks)
    print(f"{len(chunks)} hidden chunks")

    def screen(c):
        j = parse_json(call_llm(args.base_url, args.model, SYSTEM, SCREEN.format(text=c["text"]),
                                max_tokens=100, temperature=0.0)) or {}
        return c if j.get("applicable") else None

    def make(c):
        source = c["text"].split("\n", 1)[0][:200]
        g = parse_json(call_llm(args.base_url, args.model, SYSTEM, GEN.format(source=source, text=c["text"]),
                                max_tokens=1500, temperature=0.4)) or {}
        pts = [p.strip() for p in (g.get("required_points") or []) if str(p).strip()]
        if not (g.get("scenario") and g.get("task") and g.get("reference") and 3 <= len(pts) <= 5):
            return None, "bad generation"
        chk = parse_json(call_llm(args.base_url, args.model, SYSTEM, CHECK.format(
            text=c["text"], scenario=g["scenario"], task=g["task"],
            points="\n".join(f"{i}. {p}" for i, p in enumerate(pts, 1))), max_tokens=300, temperature=0.0)) or {}
        if not chk.get("ok"):
            return None, "check: " + str(chk.get("reason", "no JSON"))[:120]
        return {"type": "reasoning", "doc_id": c["doc_id"], "org": c["org"], "group": c["group"],
                "question": g["scenario"].strip() + "\n\n" + g["task"].strip(),
                "required_points": pts, "reference": g["reference"].strip(), "context": c["text"]}, "ok"

    with ThreadPoolExecutor(args.workers) as ex:
        ok = [c for c in tqdm(ex.map(screen, chunks), total=len(chunks), desc="1 screen") if c]
        print(f"  applicable doctrine: {len(ok)}/{len(chunks)} chunks")
        # round-robin over source groups so the exam is spread across indian / nato / us / other
        by = {}
        for c in ok:
            by.setdefault(c["group"], []).append(c)
        order = []
        while any(by.values()):
            for g in ("indian", "nato", "us", "other"):
                if by.get(g):
                    order.append(by[g].pop())
        cand = order[: int(args.n * 1.8)]
        results = list(tqdm(ex.map(make, cand), total=len(cand), desc="2-3 generate+check"))

    items, why = [], {}
    for r, status in results:
        why[status.split(":")[0]] = why.get(status.split(":")[0], 0) + 1
        if r and len(items) < args.n:
            items.append(r)
    print(f"  generated {len(cand)}: " + ", ".join(f"{k} {v}" for k, v in why.items()))
    for i, it in enumerate(items, 1):
        it["id"] = f"r{i:03d}"
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it.pop("id"), **it}, ensure_ascii=False) + "\n")
    groups = {}
    for it in items:
        groups[it["group"]] = groups.get(it["group"], 0) + 1
    with REVIEW.open("w", encoding="utf-8") as f:
        for it in read_jsonl(OUT)[:10]:
            f.write(f"## {it['id']}  ({it['group']}, {it['doc_id']})\n\n{it['question']}\n\n**Required points:**\n"
                    + "".join(f"- {p}\n" for p in it["required_points"]) + "\n---\n\n")
    print(f"\nexam_reasoning_v1.jsonl: {len(items)} items {groups} -> {OUT} (frozen)\nSkim: {REVIEW}")


if __name__ == "__main__":
    main()
