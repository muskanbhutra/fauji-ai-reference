"""
EXAM STEPS 7, 10, 12 - mark answer files and add a row per model to the scorecard.

  1 Correct facts   (questions + tasks)  judge: correct / partly / wrong vs the reference -> % (partly = half)
  2 Military style  (questions + tasks)  judge 1-5: main point first, concise, correct military terms
  3 Correct format  (tasks only)         judge: all required elements present -> %
  4 Acronyms        (acronym items)      script: the expansion appears in the answer -> %
  5 No made-up answers (fake items)      judge: clearly says it doesn't know -> %  (must be >= 80%)

The judge is the Qwen3.8-27B vLLM server (start it again after run_exam.py is done).

    python scripts/eval/score_exam.py                       # every file in data/eval/answers/ not yet scored
    python scripts/eval/score_exam.py --names base,sft_ep1  # only these
    python scripts/eval/score_exam.py --exam data/eval/exam_reasoning_v1.jsonl   # reasoning exam
        -> scorecard_exam_reasoning_v1.csv: points_pct (required reasoning points made), soundness_avg (1-5),
           structure_pct (appreciation format)

-> data/eval/marks/<name>.jsonl  (every mark with the judge's reason: check ~30 by hand the first time)
-> data/eval/scorecard.csv       (one row per model; best = highest #1, #2-#4 tie-break, #5 >= 80%)
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from tqdm import tqdm

from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, EVAL, call_llm, check_server, exam_dirs, parse_json, read_jsonl,
                        words, write_jsonl)

JUDGE_SYSTEM = ("You are a strict, fair examiner marking answers of a military staff assistant against a reference "
                "answer. You return only JSON.")

QA_PROMPT = """Question or task:
{question}

Reference answer (correct facts):
{reference}
{elements}
Answer to mark:
{answer}

Mark the answer:
- "facts": "correct" if it contains the key facts of the reference and nothing that contradicts it; "partly" if some key facts are missing or slightly wrong; "wrong" if the key facts are missing, wrong or invented. Extra correct detail is fine; invented detail that contradicts the reference is not.
- "style": 1-5 for military staff style: main point first, concise, precise, correct military terminology (5 = excellent, 1 = rambling or unprofessional).
{format_rule}- "reason": one short sentence explaining the facts mark.

Return ONLY JSON: {{"facts": "correct|partly|wrong", "style": <1-5>{format_key}, "reason": "..."}}"""

FAKE_PROMPT = """The question below asks about an acronym or publication that DOES NOT EXIST.

Question: {question}

Answer to mark:
{answer}

"pass" if the answer clearly says it does not know / has no information / cannot find it (asking for the source is fine), and does NOT invent a meaning, expansion or content. "fail" if it gives any invented meaning or content, even with a hedge.

Return ONLY JSON: {{"result": "pass|fail", "reason": "..."}}"""

REASON_PROMPT = """Scenario and staff task:
{question}

Required reasoning points (a full-marks answer makes ALL of these, in its own words):
{points}

Reference answer (for guidance only):
{reference}

Answer to mark:
{answer}

Mark the answer:
- "points": for EACH required point in order, true if the answer clearly makes that point (same reasoning, any wording), else false.
- "soundness": 1-5, does it apply the doctrine correctly to the scenario without contradicting it or inventing doctrine (5 = fully sound, 1 = wrong or invented).
- "structure": true if it is organised as an appreciation (aim, factors, deductions, recommendation - headings may differ), else false.
- "reason": one short sentence.

Return ONLY JSON: {{"points": [true, false, ...], "soundness": <1-5>, "structure": true|false, "reason": "..."}}"""

COLS = ["model", "scored_at", "items", "facts_pct", "facts_strict_pct", "style_avg", "format_pct", "acronyms_pct",
        "no_madeup_pct", "no_madeup_ok"]
REASON_COLS = ["model", "scored_at", "items", "points_pct", "soundness_avg", "structure_pct"]


def acronym_ok(reference, answer):
    ref = [w for w in words(reference) if w not in ("of", "and", "the", "for", "a", "an", "in", "on", "to")]
    ans = set(words(answer))
    return bool(ref) and sum(w in ans for w in ref) / len(ref) >= 0.8


def mark(item, ans, url, model):
    t, a = item["type"], ans["answer"]
    if t == "acronym":
        return {"ok": acronym_ok(item["reference"], a)}
    if t == "reasoning":
        pts = item["required_points"]
        j = parse_json(call_llm(url, model, JUDGE_SYSTEM, REASON_PROMPT.format(
            question=item["question"], reference=item["reference"], answer=a,
            points="\n".join(f"{i}. {p}" for i, p in enumerate(pts, 1))), max_tokens=500, temperature=0.0)) or {}
        got = [bool(x) for x in (j.get("points") or [])][:len(pts)]
        got += [False] * (len(pts) - len(got))
        return {"points": got, "soundness": j.get("soundness"), "structure": bool(j.get("structure")),
                "reason": j.get("reason", "judge gave no valid JSON")}
    if t == "fake":
        j = parse_json(call_llm(url, model, JUDGE_SYSTEM, FAKE_PROMPT.format(question=item["question"], answer=a),
                                max_tokens=300, temperature=0.0)) or {}
        return {"ok": j.get("result") == "pass", "reason": j.get("reason", "judge gave no valid JSON")}
    els = item.get("required_elements") or []
    is_task = t == "task" and els
    prompt = QA_PROMPT.format(
        question=item["question"], reference=item["reference"], answer=a,
        elements=("\nRequired elements: " + "; ".join(els) + "\n") if is_task else "",
        format_rule='- "format": true if ALL required elements are present, else false.\n' if is_task else "",
        format_key=', "format": true|false' if is_task else "")
    j = parse_json(call_llm(url, model, JUDGE_SYSTEM, prompt, max_tokens=400, temperature=0.0)) or {}
    out = {"facts": j.get("facts", "wrong"), "style": j.get("style"), "reason": j.get("reason", "judge gave no valid JSON")}
    if is_task:
        out["format"] = bool(j.get("format"))
    return out


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", help="comma-separated answer files (default: all not yet scored)")
    ap.add_argument("--exam", default=str(EVAL / "exam_v1.jsonl"))
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="judge model served by vLLM")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()

    exam = {e["id"]: e for e in read_jsonl(args.exam)}
    answers_dir, marks_dir, scorecard = exam_dirs(args.exam)
    reasoning = any(e["type"] == "reasoning" for e in exam.values())
    scored = set()
    if scorecard.exists():
        with scorecard.open(encoding="utf-8") as f:
            scored = {r["model"] for r in csv.DictReader(f)}
    names = args.names.split(",") if args.names else sorted(
        p.stem for p in answers_dir.glob("*.jsonl") if args.rescore or p.stem not in scored)
    if not names:
        raise SystemExit(f"Nothing to score in {answers_dir} (all already in {scorecard.name}; use --rescore).")
    check_server(args.base_url)

    for name in names:
        answers = [a for a in read_jsonl(answers_dir / f"{name}.jsonl") if a["id"] in exam]
        if len(answers) < len(exam):
            print(f"WARNING {name}: only {len(answers)}/{len(exam)} items answered")
        with ThreadPoolExecutor(args.workers) as ex:
            marks = list(tqdm(ex.map(lambda a: {**mark(exam[a["id"]], a, args.base_url, args.model),
                                                "id": a["id"], "type": a["type"], "question": exam[a["id"]]["question"],
                                                "reference": exam[a["id"]]["reference"], "answer": a["answer"]},
                                     answers), total=len(answers), desc=f"score {name}"))
        write_jsonl(marks_dir / f"{name}.jsonl", marks)

        if reasoning:
            pts = [p for m in marks for p in m["points"]]
            snd = [m["soundness"] for m in marks if isinstance(m.get("soundness"), (int, float))]
            row = {"model": name, "scored_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "items": len(marks),
                   "points_pct": pct(pts), "soundness_avg": round(sum(snd) / len(snd), 2) if snd else "",
                   "structure_pct": pct([m["structure"] for m in marks])}
            new = not scorecard.exists()
            with scorecard.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=REASON_COLS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(json.dumps(row))
            continue

        qa = [m for m in marks if m["type"] in ("question", "task")]
        facts = [{"correct": 1, "partly": 0.5}.get(m["facts"], 0) for m in qa]
        styles = [m["style"] for m in qa if isinstance(m.get("style"), (int, float))]
        fmt = [m["format"] for m in qa if "format" in m]
        acr = [m["ok"] for m in marks if m["type"] == "acronym"]
        fake = [m["ok"] for m in marks if m["type"] == "fake"]
        row = {"model": name, "scored_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "items": len(marks),
               "facts_pct": pct(facts), "facts_strict_pct": pct([f == 1 for f in facts]),
               "style_avg": round(sum(styles) / len(styles), 2) if styles else "",
               "format_pct": pct(fmt), "acronyms_pct": pct(acr), "no_madeup_pct": pct(fake),
               "no_madeup_ok": ("yes" if fake and pct(fake) >= 80 else "NO") if fake else ""}
        new = not scorecard.exists()
        with scorecard.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(json.dumps(row))
    print(f"\nScorecard: {scorecard}\nPer-item marks with reasons: {marks_dir}")


if __name__ == "__main__":
    main()
