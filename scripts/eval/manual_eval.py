"""
Manual evaluation: your own questions (set B) and planning tasks (set C), rated by you in Excel.

Files (all in data/eval/manual/):
  questions.csv            the question bank you write (template provided)
  passages_to_read.md      random HOLD-OUT passages to write set-B questions from   (pick)
  rate_<model>.csv         one sheet per model for you to fill in                     (sheet)

Steps:
  python scripts/eval/manual_eval.py pick --n 8              # 8 hold-out passages per source to read
  python scripts/eval/manual_eval.py pick --n 20 --source usi   # only USI hold-out passages
  python scripts/eval/manual_eval.py exam                    # questions.csv -> data/eval/manual_v1.jsonl
  python scripts/eval/run_exam.py --name base_rag --rag --exam data/eval/manual_v1.jsonl --max-new-tokens 1200
  python scripts/eval/manual_eval.py sheet --name base_rag   # -> data/eval/manual/rate_base_rag.csv, rate it in Excel
  python scripts/eval/manual_eval.py summary --name base_rag # -> manual_score, planning_score for experiments.csv

Rows whose id starts with EXAMPLE are ignored.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict

from evalcommon import EVAL, ROOT, hidden_md5s, load_orgs, md5, org_group, read_jsonl, write_jsonl

MANUAL = EVAL / "manual"
QUESTIONS = MANUAL / "questions.csv"
EXAM = EVAL / "manual_v1.jsonl"
ANSWERS = EVAL / "answers_manual_v1"
RATE_COLS = ["correct_0to2", "style_0to2", "useful_0to2"]


def load_questions():
    with QUESTIONS.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("id", "").strip() and not r["id"].startswith("EXAMPLE")]
    ids = [r["id"] for r in rows]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate ids in questions.csv: {sorted(dup)}")
    return rows


def cmd_pick(args):
    hidden = hidden_md5s()
    if not hidden:
        raise SystemExit("no hold-out list found (data/eval/holdout_chunks.txt)")
    orgs = load_orgs()
    groups = defaultdict(list)
    for name in ("pretrain_all.jsonl", "pretrain_all_val.jsonl"):
        p = ROOT / "data" / name
        if p.exists():
            for c in read_jsonl(p):
                h = md5(c["text"])
                if h in hidden and (not args.source or c.get("source") == args.source):
                    g = args.source or org_group(orgs.get(c.get("doc_id", ""), ""))
                    groups[g].append((c.get("doc_id", ""), h, c["text"]))
    random.seed(args.seed)
    MANUAL.mkdir(parents=True, exist_ok=True)
    out = MANUAL / (f"passages_to_read_{args.source}.md" if args.source else "passages_to_read.md")
    with out.open("w", encoding="utf-8") as f:
        f.write("# Hold-out passages for writing set-B questions\n"
                "Copy doc_id and md5 into questions.csv for every question you write from a passage.\n\n")
        for g in ((args.source,) if args.source else ("indian", "nato", "us", "other")):
            picks = random.sample(groups[g], min(args.n, len(groups[g])))
            f.write(f"\n## {g} ({len(groups[g])} hold-out chunks, showing {len(picks)})\n")
            for doc_id, h, text in picks:
                f.write(f"\n### doc_id: {doc_id} | md5: {h}\n\n{text}\n")
    print(f"-> {out}")


def cmd_exam(args):
    rows = load_questions()
    write_jsonl(EXAM, [{"id": r["id"], "type": "task" if r["set"].strip().upper() == "C" else "question",
                        "set": r["set"].strip().upper(), "category": r["category"], "question": r["question"]}
                       for r in rows])
    print(f"{len(rows)} questions -> {EXAM}")


def cmd_sheet(args):
    qs = {r["id"]: r for r in load_questions()}
    ans_file = ANSWERS / f"{args.name}.jsonl"
    if not ans_file.exists():
        raise SystemExit(f"no answers at {ans_file}: run run_exam.py --exam {EXAM} --name {args.name} first")
    answers = {r["id"]: r["answer"] for r in read_jsonl(ans_file)}
    out = MANUAL / f"rate_{args.name}.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (it may hold your ratings). Use --force to overwrite.")
    cols = ["id", "set", "category", "question", "reference_or_checklist", "answer",
            *RATE_COLS, "checklist_hits", "checklist_total", "comment"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, q in qs.items():
            ref = q["reference_or_checklist"]
            is_c = q["set"].strip().upper() == "C"
            w.writerow({"id": i, "set": q["set"], "category": q["category"], "question": q["question"],
                        "reference_or_checklist": ref, "answer": answers.get(i, "(no answer)"),
                        "checklist_total": len([x for x in ref.split(";") if x.strip()]) if is_c else ""})
    print(f"{len(qs)} rows -> {out}  (fill the 0-2 columns; set C also checklist_hits)")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cmd_summary(args):
    path = MANUAL / f"rate_{args.name}.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for s in ("B", "C"):
        part = [r for r in rows if r["set"].strip().upper() == s]
        rated = [r for r in part if all(num(r[c]) is not None for c in RATE_COLS)]
        if not part:
            continue
        print(f"\nSet {s}: {len(rated)}/{len(part)} rated")
        if not rated:
            continue
        for c in RATE_COLS:
            print(f"  {c:14s} {sum(num(r[c]) for r in rated) / len(rated):.2f} / 2")
        total = sum(sum(num(r[c]) for c in RATE_COLS) for r in rated) / len(rated)
        print(f"  TOTAL          {total:.2f} / 6")
        nil = [r for r in rated if r["category"].strip().lower() == "notinlib"]
        if nil:
            print(f"  not-in-library answered correctly ('I don't know'): "
                  f"{100 * sum(num(r['correct_0to2']) == 2 for r in nil) / len(nil):.0f}%")
        if s == "B":
            print(f"  -> experiments.csv manual_score = {total:.2f}")
        else:
            pct = [num(r["checklist_hits"]) / num(r["checklist_total"]) for r in rated
                   if num(r["checklist_hits"]) is not None and num(r["checklist_total"])]
            if pct:
                print(f"  checklist covered: {100 * sum(pct) / len(pct):.0f}%")
                print(f"  -> experiments.csv planning_score = {100 * sum(pct) / len(pct):.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick"); p.add_argument("--n", type=int, default=8); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--source", help="only passages from this source, e.g. usi -> passages_to_read_usi.md")
    sub.add_parser("exam")
    p = sub.add_parser("sheet"); p.add_argument("--name", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("summary"); p.add_argument("--name", required=True)
    args = ap.parse_args()
    {"pick": cmd_pick, "exam": cmd_exam, "sheet": cmd_sheet, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
