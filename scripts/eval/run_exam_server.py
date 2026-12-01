"""
Let a model that is served by vLLM (OpenAI-style API) answer a whole exam, with the same search and prompts as
run_exam.py --rag: system prompt = fauji_system_prompt(), user message = rag_prompt(question, top-k hits),
greedy decoding. Use it for Mistral Small 3.2 (vLLM on port 8101) or any other served model.

    python scripts/eval/run_exam_server.py --name mistral_rag --exam data/eval/manual_v1.jsonl
    python scripts/eval/manual_eval.py sheet --name mistral_rag

-> data/eval/answers_<exam>/<name>.jsonl (same format as run_exam.py; resumes if interrupted).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from evalcommon import EVAL, exam_dirs, fauji_system_prompt, read_jsonl


def ask(url, model, messages, max_new):
    r = requests.post(url, json={"model": model, "messages": messages, "max_tokens": max_new, "temperature": 0},
                      timeout=900)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this model, e.g. mistral_rag")
    ap.add_argument("--url", default="http://127.0.0.1:8101/v1/chat/completions")
    ap.add_argument("--model", default="mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    ap.add_argument("--exam", default=str(EVAL / "exam_v1.jsonl"))
    ap.add_argument("--max-new-tokens", type=int, default=700)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-rag", action="store_true", help="no search: the question alone")
    args = ap.parse_args()

    exam = read_jsonl(args.exam)
    answers_dir, _, _ = exam_dirs(args.exam)
    out = answers_dir / f"{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [e for e in exam if e["id"] not in done]
    print(f"{len(exam)} exam items, {len(done)} already answered, {len(todo)} to go -> {out}")
    if not todo:
        return

    hits = {}
    if not args.no_rag:
        from rag import Retriever, rag_prompt
        retriever = Retriever()
        hits = {e["id"]: retriever.search(e["question"], args.k) for e in todo}
    system = fauji_system_prompt()

    def one(e):
        user = rag_prompt(e["question"], hits[e["id"]]) if hits else e["question"]
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return e, ask(args.url, args.model, msgs, args.max_new_tokens)

    n = 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for e, ans in pool.map(one, todo):
            f.write(json.dumps({"id": e["id"], "type": e["type"], "model": args.name, "adapter": "",
                                "answer": ans, "retrieved": [h["doc_id"] for h in hits.get(e["id"], [])]},
                               ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
