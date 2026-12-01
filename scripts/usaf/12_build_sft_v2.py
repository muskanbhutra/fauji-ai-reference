"""
STYLE DATA STEP 2 - build the open-book SFT data (v2) from the passages of 11_select_passages.py.

Every example looks exactly like a question to the deployed system: system prompt + 4 search excerpts +
question (same rag_prompt as run_exam.py --rag), and an answer in the register of the documents.

Items per passage (USAF is the largest source, so Indian and NATO passages get MORE items instead of
USAF getting fewer - all passages are used):
   indian, nato : qa + product + reasoning
   us, other    : qa  (+ product for every 4th passage, + reasoning for every 6th)
  qa        : Qwen writes the question the passage answers; THE ANSWER IS THE PASSAGE ITSELF (real doctrine text).
              Judge check: the passage must directly and fully answer the question.
  product   : brief to the CO / SITREP / talking points / service-paper paragraph written FROM the passage,
              reusing its wording. Judge check: no added facts, staff register.
  reasoning : fictional scenario + tasking, answered as an appreciation (Aim, Factors, Deductions,
              Recommendation) applying the passage's doctrine. Judge check: sound, no invented doctrine.
  abstain   : every 12th qa item - its source chunk is removed from the excerpts; if the judge confirms the
              remaining excerpts do not answer it, the answer says the documents do not cover it.
Plus, from the old data/usaf/sft.jsonl: glossary pairs (kept if the expansion is in the excerpts), identity
and "don't know" pairs - all put into the same excerpt format.

    python scripts/usaf/12_build_sft_v2.py --pilot 900       # ~2,000 examples from 900 random passages
    python scripts/usaf/12_build_sft_v2.py                   # all passages (resumable: every call is cached)

-> data/sft_v2/sft_v2[_pilot].jsonl, sft_v2[_pilot]_val.jsonl (2%)
-> data/sft_v2/report[_pilot].txt   counts per type and source group, judge pass rates
-> data/sft_v2/review[_pilot].md    5 random examples per type - skim before training
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
from evalcommon import (DEFAULT_MODEL, DEFAULT_URL, call_llm, check_server, fauji_system_prompt,  # noqa: E402
                        hidden_md5s, md5, parse_json, read_jsonl)
from rag import Retriever, rag_prompt  # noqa: E402

PASSAGES = ROOT / "data" / "style" / "passages.jsonl"
OUT_DIR = ROOT / "data" / "sft_v2"
CACHE = OUT_DIR / "cache"
K = 4
GEN_SYSTEM = ("You are a senior staff officer of the Indian Armed Forces who writes training material for staff "
              "officers. You use only the source material you are given. Return only JSON.")

QA_GEN = """Source: {source}

<passage>
{passage}
</passage>

Write the ONE question a staff officer would ask, to which this passage is the complete and direct answer.
- The passage as a whole must answer it (not just one sentence of it).
- Make the question self-contained: name the organisation/subject it is about; never write "the passage",
  "the text", "this document", or refer to chapters, paragraphs or page numbers.
- Use a natural form (What is..., Explain..., What are the responsibilities of..., How does..., Describe...).
Return ONLY JSON: {{"question": "..."}}"""

QA_CHECK = """Question: {question}

<passage>
{passage}
</passage>

Would an officer asking this question be fully and directly answered by this passage as it stands?
Return ONLY JSON: {{"ok": true|false}}"""

PRODUCTS = ["a brief to the Commanding Officer (bottom line up front, then 3-5 numbered points)",
            "a SITREP-style summary of the situation or requirement described",
            "talking points for a staff meeting (4-6 bullet points)",
            "a short service-paper paragraph advising the commander what is required and who is responsible"]

PRODUCT_GEN = """Source: {source}

<passage>
{passage}
</passage>

Write a staff tasking and the response to it. The response is {kind}, based ONLY on this passage.
- "question": the tasking as a commander or senior officer would give it (self-contained; never mention "the passage").
- "answer": the response. Reuse the passage's own terminology and phrasing wherever possible; formal, precise military
  staff register; same spelling conventions as the passage; no facts that are not in the passage.
Return ONLY JSON: {{"question": "...", "answer": "..."}}"""

REASON_GEN = """Source: {source}

<passage>
{passage}
</passage>

Write a short doctrinal reasoning exercise based ONLY on the doctrine in this passage.
- "question": a realistic fictional situation (3-5 sentences, invented units and names) in which this doctrine applies,
  followed by a tasking such as "As the SO2 Ops, give your appreciation and recommendation." Do not state the answer.
- "answer": an appreciation with the headings Aim, Factors, Deductions, Recommendation. Every deduction applies a
  principle, responsibility or procedure from the passage to the situation. Formal military staff register; reuse the
  passage's terminology; invent no doctrine.
Return ONLY JSON: {{"question": "...", "answer": "..."}}"""

GEN_CHECK = """<passage>
{passage}
</passage>

Tasking: {question}

Response:
{answer}

Check the response strictly: (1) it adds no facts or doctrine that are not in the passage (applying the passage to the
situation's own invented details is allowed); (2) it is written in formal military staff register; (3) it does what
the tasking asks. Return ONLY JSON: {{"ok": true|false}}"""

ANSWERS_CHECK = """Question: {question}

{excerpts}

Do these excerpts contain the information needed to answer the question? Return ONLY JSON: {{"answerable": true|false}}"""

ABSTAIN = ["The documents available to me do not cover this, so I cannot give an authoritative answer. Recommend "
           "referring to the relevant publication or the appropriate staff branch.",
           "I have no information on this in the documents available to me, and I will not speculate. Recommend "
           "checking the governing publication.",
           "This is not covered by the excerpts available to me. I do not have information on it."]


def h(s):
    return int(md5(s)[:8], 16)


def plan(p):
    """Item types for one passage."""
    x = h(p["text"])
    if p["group"] in ("indian", "nato"):
        types = ["qa", "product", "reasoning"]
    else:
        types = ["qa"] + (["product"] if x % 4 == 0 else []) + (["reasoning"] if x % 6 == 0 else [])
    return [("abstain" if t == "qa" and x % 12 == 0 else t) for t in types]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, help="use only this many random passages (pilot run)")
    ap.add_argument("--kinds", default="doctrine,staff", help="passage kinds to use (from 11_select_passages)")
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    if not PASSAGES.exists():
        raise SystemExit("data/style/passages.jsonl not found - run 11_select_passages.py first.")
    check_server(args.base_url)

    kinds = set(args.kinds.split(","))
    passages = [p for p in read_jsonl(PASSAGES) if p.get("kind", "doctrine") in kinds]
    rng = random.Random(args.seed)
    if args.pilot:
        passages = rng.sample(passages, min(args.pilot, len(passages)))
    print(f"{len(passages)} passages ({', '.join(f'{k} {v}' for k, v in Counter(p['group'] for p in passages).items())})")

    retriever = Retriever(exclude=hidden_md5s())         # hidden exam chunks never appear in training
    by_md5 = {c["md5"]: c for c in retriever.chunks}
    system = fauji_system_prompt()

    def llm(prompt, max_tokens, temperature):
        return parse_json(call_llm(args.base_url, args.model, GEN_SYSTEM, prompt, max_tokens=max_tokens,
                                   temperature=temperature, cache=CACHE)) or {}

    def excerpts(question, src_md5, include_src=True):
        hits = retriever.search(question, K, skip={src_md5})
        if include_src and src_md5 in by_md5:
            hits = hits[:K - 1] + [by_md5[src_md5]]
        random.Random(h(question)).shuffle(hits)
        return hits

    def record(question, hits, answer, typ, p):
        return {"messages": [{"role": "system", "content": system},
                             {"role": "user", "content": rag_prompt(question, hits)},
                             {"role": "assistant", "content": answer.strip()}],
                "type": typ, "group": p.get("group", ""), "doc_id": p.get("doc_id", "")}

    def make(job):
        p, typ = job
        src = p["header"]
        try:
            if typ in ("qa", "abstain"):
                q = llm(QA_GEN.format(source=src, passage=p["text"]), 200, 0.4).get("question", "").strip()
                if not q:
                    return None, typ, "no question"
                if not llm(QA_CHECK.format(question=q, passage=p["text"]), 30, 0.0).get("ok"):
                    return None, typ, "check failed"
                if typ == "qa":
                    return record(q, excerpts(q, p["chunk_md5"]), p["text"], "qa", p), typ, "ok"
                hits = excerpts(q, p["chunk_md5"], include_src=False)
                ex = "\n\n".join(f"[Excerpt {n}]\n{x['text'][:3500]}" for n, x in enumerate(hits, 1))
                if llm(ANSWERS_CHECK.format(question=q, excerpts=ex), 30, 0.0).get("answerable", True):
                    return record(q, excerpts(q, p["chunk_md5"]), p["text"], "qa", p), "qa", "ok"
                return record(q, hits, ABSTAIN[h(q) % len(ABSTAIN)], "abstain", p), typ, "ok"
            prompt = (PRODUCT_GEN.format(source=src, passage=p["text"], kind=PRODUCTS[h(p["text"]) % len(PRODUCTS)])
                      if typ == "product" else REASON_GEN.format(source=src, passage=p["text"]))
            g = llm(prompt, 1200, 0.5)
            if not (g.get("question") and g.get("answer")):
                return None, typ, "no output"
            if not llm(GEN_CHECK.format(passage=p["text"], question=g["question"], answer=g["answer"]), 30,
                       0.0).get("ok"):
                return None, typ, "check failed"
            return record(g["question"], excerpts(g["question"], p["chunk_md5"]), g["answer"], typ, p), typ, "ok"
        except Exception as e:                                   # one bad item never stops the run
            return None, typ, f"error {type(e).__name__}"

    jobs = [(p, t) for p in passages for t in plan(p)]
    print(f"{len(jobs)} items to build: {dict(Counter(t for _, t in jobs))}")
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(tqdm(ex.map(make, jobs), total=len(jobs), desc="build"))
    recs = [r for r, _, _ in results if r]
    n_main = len(recs)
    stats = Counter((t, s) for _, t, s in results)

    # old data in the same open-book format: glossary (if the expansion is in the excerpts), identity, don't-know
    old = ROOT / "data" / "usaf" / "sft.jsonl"
    n_gloss = 0
    if old.exists():
        for r in read_jsonl(old):
            t, q, a = r.get("task"), r["messages"][1]["content"], r["messages"][2]["content"]
            p = {"group": "", "doc_id": r.get("doc_id", "")}
            if t in ("acronym", "definition"):
                core = a.split(" stands for ")[-1].split(" (")[0].lower().strip(" .")
                hits = retriever.search(q, K)
                if core and any(core[:60] in x["text"].lower() for x in hits):
                    recs.append(record(q, hits, a, "glossary", p))
                    n_gloss += 1
            elif t in ("identity", "unknown"):
                recs.append(record(q, retriever.search(q, K), a, t, p))
        if args.pilot:                                             # keep the pilot's mix like the full run's
            extra = [r for r in recs if r["type"] in ("glossary", "identity", "unknown")]
            keep = set(map(id, rng.sample(extra, min(len(extra), max(40, n_main // 6)))))
            recs = [r for r in recs if r["type"] not in ("glossary", "identity", "unknown") or id(r) in keep]

    rng.shuffle(recs)
    tag = "_pilot" if args.pilot else ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = [r for r in recs if h(r["messages"][1]["content"]) % 50 != 0]
    val = [r for r in recs if h(r["messages"][1]["content"]) % 50 == 0]
    for name, rs in ((f"sft_v2{tag}.jsonl", train), (f"sft_v2{tag}_val.jsonl", val)):
        with (OUT_DIR / name).open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep = [f"examples: {len(train)} train + {len(val)} val",
           "by type: " + ", ".join(f"{k} {v}" for k, v in Counter(r["type"] for r in recs).most_common()),
           "by source group: " + ", ".join(f"{k or 'none'} {v}" for k, v in Counter(r["group"] for r in recs).most_common()),
           "", "build results (type, outcome, count):"]
    rep += [f"  {t:<10} {s:<14} {n}" for (t, s), n in sorted(stats.items())]
    rep.append(f"  glossary pairs kept (expansion found in excerpts): {n_gloss}")
    (OUT_DIR / f"report{tag}.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    with (OUT_DIR / f"review{tag}.md").open("w", encoding="utf-8") as f:
        for t in ("qa", "product", "reasoning", "abstain", "glossary"):
            for r in [r for r in recs if r["type"] == t][:5]:
                q = r["messages"][1]["content"].split("Question: ", 1)[-1].split("\n\nAnswer the question")[0]
                f.write(f"## {t} ({r['group']}, {r['doc_id']})\n\n**Q:** {q}\n\n**A:** {r['messages'][2]['content']}\n\n---\n\n")
    print("\n".join(rep))
    print(f"\n-> {OUT_DIR / f'sft_v2{tag}.jsonl'}\nSkim: {OUT_DIR / f'review{tag}.md'}")


if __name__ == "__main__":
    main()
