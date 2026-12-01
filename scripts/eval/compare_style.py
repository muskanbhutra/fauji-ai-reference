"""
Head-to-head REGISTER comparison of two models on the same exam (needs the vLLM judge running).

For every question/task (or reasoning) item the judge sees both answers, unlabelled, and picks the one that
reads more like Indian Armed Forces / NATO staff writing. Each pair is judged TWICE with the order swapped;
a model only wins an item if it wins both times (otherwise it is a tie). This removes position bias.

    python scripts/eval/compare_style.py --a sft_v2_pilot --b base_rag_style
    python scripts/eval/compare_style.py --a sft_v2_pilot --b base_rag_style --exam data/eval/exam_reasoning_v1.jsonl

-> prints win/tie/loss overall and per source (indian / nato / us / other)
-> data/eval/compare/<a>_vs_<b>[_<exam>].jsonl   (every verdict with the judge's reason)
-> data/eval/compare/blind_pairs_<a>_vs_<b>.md   (20 random pairs, unlabelled, for YOUR blind check)
   and ..._key.txt (which answer was which - open only after you have rated)
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, EVAL, call_llm, check_server, exam_dirs, load_orgs, org_group,
                        parse_json, read_jsonl, write_jsonl)

SYSTEM = "You are a senior Indian Armed Forces staff officer assessing the writing of staff officers. Return only JSON."
PROMPT = """Question or task:
{question}

Answer 1:
{a1}

Answer 2:
{a2}

Which answer is written more like Indian Armed Forces / NATO staff writing: formal military register, correct service
terminology, main point first, precise and concise, proper staff format where a format is asked for?
Judge the WRITING REGISTER only - not which one is longer, and not which facts are correct.
Return ONLY JSON: {{"winner": "1" | "2" | "tie", "reason": "..."}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="answer file name of model A (e.g. sft_v2_pilot)")
    ap.add_argument("--b", required=True, help="answer file name of model B (e.g. base_rag_style)")
    ap.add_argument("--exam", default=str(EVAL / "exam_v1.jsonl"))
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    exam = {e["id"]: e for e in read_jsonl(args.exam)}
    answers_dir, _, _ = exam_dirs(args.exam)
    A = {r["id"]: r["answer"] for r in read_jsonl(answers_dir / f"{args.a}.jsonl")}
    B = {r["id"]: r["answer"] for r in read_jsonl(answers_dir / f"{args.b}.jsonl")}
    ids = [i for i, e in exam.items() if e["type"] in ("question", "task", "reasoning") and i in A and i in B]
    if not ids:
        raise SystemExit("No items answered by both models.")
    check_server(args.base_url)
    orgs = load_orgs()

    def judge(q, x, y):
        j = parse_json(call_llm(args.base_url, args.model, SYSTEM, PROMPT.format(question=q, a1=x, a2=y),
                                max_tokens=200, temperature=0.0)) or {}
        return str(j.get("winner", "tie")).strip(), j.get("reason", "")

    def one(i):
        q = exam[i]["question"]
        w1, r1 = judge(q, A[i], B[i])          # A shown first
        w2, r2 = judge(q, B[i], A[i])          # B shown first
        if w1 == "1" and w2 == "2":
            res = "A"
        elif w1 == "2" and w2 == "1":
            res = "B"
        else:
            res = "tie"
        e = exam[i]
        grp = e.get("group") or org_group(e.get("org") or orgs.get(e.get("doc_id", ""), ""))
        return {"id": i, "type": e["type"], "group": grp, "result": res, "reason_a_first": r1, "reason_b_first": r2}

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(tqdm(ex.map(one, ids), total=len(ids), desc=f"{args.a} vs {args.b}"))

    stem = Path(args.exam).stem
    out_dir = EVAL / "compare"
    suffix = "" if stem == "exam_v1" else f"_{stem}"
    write_jsonl(out_dir / f"{args.a}_vs_{args.b}{suffix}.jsonl", res)

    def line(rs, label):
        n = len(rs)
        a, b = sum(r["result"] == "A" for r in rs), sum(r["result"] == "B" for r in rs)
        return (f"{label:<10} n={n:<4} {args.a} wins {100*a/n:5.1f}% | {args.b} wins {100*b/n:5.1f}% | "
                f"tie {100*(n-a-b)/n:5.1f}%")

    print("\n" + line(res, "ALL"))
    for g in ("indian", "nato", "us", "other"):
        rs = [r for r in res if r["group"] == g]
        if rs:
            print(line(rs, g))
    a, b = sum(r["result"] == "A" for r in res), sum(r["result"] == "B" for r in res)
    if a + b:
        print(f"\n{args.a} wins {100*a/(a+b):.1f}% of the decided items (target for the fine-tuned model: > 55%)")

    # blind pairs for the human check
    rng = random.Random(5)
    pick = rng.sample(ids, min(20, len(ids)))
    key = []
    with (out_dir / f"blind_pairs_{args.a}_vs_{args.b}{suffix}.md").open("w", encoding="utf-8") as f:
        f.write("For each item write X or Y (the better military staff writing) - then open the _key.txt file.\n\n")
        for n, i in enumerate(pick, 1):
            flip = rng.random() < 0.5
            x, y = (B[i], A[i]) if flip else (A[i], B[i])
            key.append(f"{n}: X={'B' if flip else 'A'} Y={'A' if flip else 'B'}  (A={args.a}, B={args.b})")
            f.write(f"## {n}. {exam[i]['question'][:400]}\n\n**X:**\n{x}\n\n**Y:**\n{y}\n\nYour pick: ___\n\n---\n\n")
    (out_dir / f"blind_pairs_{args.a}_vs_{args.b}{suffix}_key.txt").write_text("\n".join(key) + "\n", encoding="utf-8")
    print(f"Verdicts: {out_dir}\nBlind pairs for you: {out_dir / f'blind_pairs_{args.a}_vs_{args.b}{suffix}.md'}")


if __name__ == "__main__":
    main()
