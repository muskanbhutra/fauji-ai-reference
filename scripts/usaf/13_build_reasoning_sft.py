"""
REASONING FINE-TUNE DATA - training examples that teach the model to UNDERSTAND and REASON over search excerpts.

Each training example looks exactly like what the chatbot sees when it is used:
    system    = the fauji.ai system prompt (same as the server)
    user      = 4 real search excerpts + the question         (rag_prompt, same as the server)
    assistant = a good answer: direct answer first, then WHY, using only facts that are in the excerpts

How the examples are made:
  write  (Qwen 27B judge server, port 8100)
     1. cut library chunks into passages (same rules as 11_select_passages.py); hidden exam chunks are left out
     2. pick passages: USI at most 40% of them, Journal archive at most 20% of the USI part;
        Indian and NATO passages get 2 questions, the rest 1
     3. Qwen writes one question per passage, of a given kind:
          direct 25%       a fact question ("What are the roles of ...?")
          understanding 40% "why / how / what is the difference / what follows from ..."
          application 25%  a 2-3 line situation + "what does this imply / what should be done, and why?"
          notcovered 10%   a normal question paired with the excerpts of an UNRELATED search (another passage),
                           so the right answer is "the documents I have do not cover this"
        Qwen may answer SKIP when a passage has nothing to ask about (lists, admin text).
     4. search the library with the question (top 4); the source passage's chunk is put in if search missed it
     5. Qwen (thinking on) writes the answer from those 4 excerpts
     -> data/reasoning_sft/written.jsonl, data/eval/gate_v1.jsonl (150 of the questions, for the gate)
  check  (Mistral Small 3.2 server, port 8101)
     6. Mistral checks every answer: correct, answers the question, explains why, specific facts are in the
        excerpts. Failed answers are dropped.
     7. examples whose question is too close to an exam_v1 / manual-set question are dropped (no leaks)
     -> data/reasoning_sft/train.jsonl, val.jsonl (98% / 2%), report.txt, review.md (examples for you to read)
  gate   (Mistral)  the training answers vs base_rag_usi's own answers on the 150 gate questions.
                    Needs >= 65% of decided pairs, otherwise the data is not better than what we already have.
  compare (Mistral) later: fine-tuned model vs base_rag_usi on exam_v1, reasoning quality (target > 55%).

    python scripts/usaf/13_build_reasoning_sft.py write   [--passages 2500]
    python scripts/usaf/13_build_reasoning_sft.py refresh [--rewrite]   # examples written with the old prompts
    python scripts/usaf/13_build_reasoning_sft.py check
    python scripts/usaf/13_build_reasoning_sft.py reformat [--sample 50]   # layout only: points, sub-headings
    python scripts/usaf/13_build_reasoning_sft.py gate    --base base_rag_usi
    python scripts/usaf/13_build_reasoning_sft.py compare --a reasoning_ep2 --b base_rag_usi
Every LLM call is cached (data/reasoning_sft/cache): an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
from evalcommon import (EVAL, fauji_system_prompt, hidden_md5s, load_orgs, md5, org_group,  # noqa: E402
                        parse_json, read_jsonl, words, write_jsonl)
from rag import Retriever, rag_prompt  # noqa: E402

_spec = importlib.util.spec_from_file_location("select11", ROOT / "scripts" / "usaf" / "11_select_passages.py")
s11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s11)               # reuse its passage cutting and junk rules (nothing is run)

OUT = ROOT / "data" / "reasoning_sft"
CACHE = OUT / "cache"
WRITTEN = OUT / "written.jsonl"
GATE_EXAM = EVAL / "gate_v1.jsonl"
QWEN_URL, QWEN = "http://localhost:8100/v1", "Qwen/Qwen3.8-27B-FP8"
MISTRAL_URL, MISTRAL = "http://localhost:8101/v1", "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
KINDS = {"direct": 25, "understanding": 40, "application": 25, "notcovered": 10}
K = 4


# ------------------------------------------------------------------ LLM call (cached, resumable)

def chat(url, model, system, prompt, max_tokens, temperature, thinking=False):
    key = hashlib.md5(f"{model}|{temperature}|{thinking}|{system}|{prompt}".encode()).hexdigest()
    cp = CACHE / f"{key}.txt"
    if cp.exists():
        return cp.read_text(encoding="utf-8")
    import requests
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if "qwen" in model.lower():               # Qwen: thinking switch; Mistral has none
        body.update(top_p=0.8 if not thinking else 0.95, top_k=20,
                    chat_template_kwargs={"enable_thinking": thinking})
    last = None
    for attempt in range(4):
        try:
            r = requests.post(url.rstrip("/") + "/chat/completions", json=body, timeout=1800)
            r.raise_for_status()
            ch = r.json()["choices"][0]
            text = ch["message"].get("content") or ""
            if "<think>" in text and "</think>" not in text:       # ran out of tokens while thinking
                text = ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            if ch.get("finish_reason") == "length":
                text = ""                                          # cut-off answer: never use it
            tmp = cp.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, cp)
            return text
        except Exception as e:
            last = e
            time.sleep(5 * 2 ** attempt)
    print(f"  server error: {last}")
    return None


def need_server(url):
    import requests
    try:
        requests.get(url.rstrip("/") + "/models", timeout=10).raise_for_status()
    except Exception as e:
        raise SystemExit(f"Cannot reach the LLM server at {url} ({e}). Start it first (see the steps).")


def run_parallel(fn, items, workers, desc):
    with ThreadPoolExecutor(workers) as ex:
        return list(tqdm(ex.map(fn, items), total=len(items), desc=desc))


# ------------------------------------------------------------------ step 1-2: passages

def load_passages(seed):
    """One random clean passage per library chunk (hidden exam chunks left out)."""
    hidden = hidden_md5s()
    orgs = load_orgs()
    rng = random.Random(seed)
    out = []
    for name in ("pretrain_all.jsonl", "pretrain_all_val.jsonl"):
        f = ROOT / "data" / name
        if not f.exists():
            continue
        for c in read_jsonl(f):
            h = md5(c["text"])
            if h in hidden:
                continue
            clean = [p for p in s11.paragraphs_of(c["text"]) if not s11.junk_reason(p)]
            ps = [p for p in s11.merge(clean) if not s11.passage_reason(p)]
            if not ps:
                continue
            org = "" if c.get("source") == "old" else orgs.get(c.get("doc_id", ""), "")
            out.append({"text": rng.choice(ps), "header": c["text"].split("\n", 1)[0], "doc_id": c.get("doc_id", ""),
                        "chunk_md5": h, "source": c.get("source", ""), "category": c.get("category", ""),
                        "group": org_group(org) if org else "other"})
    return out


def pick_passages(pool, n, seed):
    """USI <= 40% of the passages, Journal archive <= 20% of the USI part, the rest from the other documents."""
    rng = random.Random(seed)
    arch = [p for p in pool if p["source"] == "usi" and p["category"] == "journal_archive"]
    usi = [p for p in pool if p["source"] == "usi" and p["category"] != "journal_archive"]
    other = [p for p in pool if p["source"] != "usi"]
    for x in (arch, usi, other):
        rng.shuffle(x)
    usi_cap = int(0.4 * n)
    n_arch = min(len(arch), int(0.2 * usi_cap))
    n_usi = min(len(usi), usi_cap - n_arch)
    n_other = min(len(other), n - n_usi - n_arch)
    picked = other[:n_other] + usi[:n_usi] + arch[:n_arch]
    rng.shuffle(picked)
    return picked


# ------------------------------------------------------------------ step 3: questions

Q_SYSTEM = ("You write questions that an Indian Armed Forces officer would ask a military research assistant. "
            "Return only JSON.")
Q_KIND = {
    "direct": "a direct factual question (what / which / who / what are the roles or principles of ...)",
    "understanding": "a question that needs understanding, not just look-up: why something is so, how something "
                     "works, what the difference between two things is, or what follows from it",
    "application": "a practical question: describe a short realistic situation (2-3 lines, fictional names allowed) "
                   "and ask what the ideas in the passage imply for it, or what should be done, and why",
}
Q_PROMPT = """Source of the passage: {header}

<passage>
{text}
</passage>

Write {kind}. The answer must be found in, or reasoned from, this passage.
Rules:
- The officer has NOT seen the passage: never write "the passage", "the text", "the author", "this article".
  Name the subject itself (the organisation, doctrine, country, operation or concept).
- One question only, in plain English, at most 60 words (application: at most 90 words).
- If the passage has nothing worth asking about (a list of names, admin text, a fragment), return {{"skip": true}}.
Return ONLY JSON: {{"question": "..."}} or {{"skip": true}}"""


# ------------------------------------------------------------------ step 5: answers

A_SYSTEM = (fauji_system_prompt() + " You are writing model answers that will teach a smaller model how to answer "
            "officers of the Indian Armed Forces from the fauji.ai library.")
A_GUIDE = """

How to write this model answer (it must follow the instruction above exactly):
- Write as an experienced Indian Armed Forces staff officer: correct service terminology and abbreviations (spell an
  abbreviation out the first time), British/Indian spelling, formal and precise.
- Start with the direct answer in the first one or two sentences. Then explain why / how: the reasoning, the principle
  behind it, what it means in practice. Use the reasoning in the library material, not only its facts, and connect
  the points instead of listing them.
- Every specific fact (names, numbers, dates, designations, quotations) must come from the library material above.
  General military knowledge may be used to explain and give context, never to add specific facts.
- Never mention "the excerpts", "the material", "the documents provided" or "the search results", and do not describe
  what the material does or does not contain. Name a source only when attributing a particular figure, quotation or
  viewpoint ("the USI Strategic Year Book 2024 assesses ...", "AJP-3.3 states ...").
- If a note says a publication is not in the library: one sentence saying you have no information on it, nothing more.
- If the library material does not contain what the question needs: say plainly that you do not have that information
  (e.g. "I have no information on the exact strength of ..."), adding only general context you are certain of.
- Answer every part of the question. Plain prose in short paragraphs; numbered points only where the question asks for
  several items or a staff format. No headings such as "Reasoning:" or "Answer:". Usually 120-300 words."""


def build_one(job, retriever):
    p, kind, n = job["p"], job["kind"], job["n"]
    qkind = "direct" if kind == "notcovered" else kind
    raw = chat(QWEN_URL, QWEN, Q_SYSTEM, Q_PROMPT.format(header=p["header"], text=p["text"], kind=Q_KIND[qkind])
               + ("" if n == 0 else f"\n(Variant {n + 1}: ask about a different point of the passage.)"),
               max_tokens=300, temperature=0.7)
    j = parse_json(raw) or {}
    q = (j.get("question") or "").strip()
    if j.get("skip") or len(q.split()) < 4:
        return {"status": "skip" if j.get("skip") else "no_question"}
    if kind == "notcovered":                   # excerpts of an unrelated search (another passage, another document)
        hits = [h for h in retriever.search(" ".join(job["other"]["text"].split()[:40]), K + 4)
                if h["doc_id"] != p["doc_id"]][:K]
    else:
        hits = retriever.search(q, K)
        if p["chunk_md5"] not in {h["md5"] for h in hits}:
            src = retriever.by_md5.get(p["chunk_md5"])
            if src:
                hits = hits[:K - 1] + [src]
    user = rag_prompt(q, hits)
    ans = chat(QWEN_URL, QWEN, A_SYSTEM, user + A_GUIDE, max_tokens=8000, temperature=0.6, thinking=True)
    if not ans:
        return {"status": "no_answer"}
    return {"status": "ok", "id": md5(f"{p['chunk_md5']}|{kind}|{n}")[:12], "kind": kind, "group": p["group"],
            "source": p["source"], "doc_id": p["doc_id"], "chunk_md5": p["chunk_md5"], "question": q,
            "user": user, "answer": ans, "retrieved": [h["doc_id"] for h in hits]}


def cmd_write(args):
    need_server(QWEN_URL)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    pool = load_passages(args.seed)
    picked = pick_passages(pool, args.passages, args.seed)
    print(f"{len(pool)} clean passages in the library (hidden exam chunks left out); {len(picked)} picked: "
          + ", ".join(f"{k} {v}" for k, v in Counter(
              "usi_archive" if p["category"] == "journal_archive" and p["source"] == "usi" else
              ("usi" if p["source"] == "usi" else p["group"]) for p in picked).most_common()))

    retriever = Retriever(exclude=hidden_md5s())           # hidden exam chunks never appear in training excerpts
    retriever.by_md5 = {c["md5"]: c for c in retriever.chunks}

    rng = random.Random(args.seed)
    jobs = []
    for p in picked:
        n_q = 2 if p["group"] in ("indian", "nato") else 1
        kinds = rng.choices(list(KINDS), weights=list(KINDS.values()), k=n_q)
        if n_q == 2 and kinds[0] == kinds[1]:
            kinds[1] = rng.choice([k for k in KINDS if k != kinds[0]])
        jobs += [{"p": p, "kind": k, "n": i, "other": rng.choice(picked)} for i, k in enumerate(kinds)]
    res = run_parallel(lambda j: build_one(j, retriever), jobs, args.workers, "questions + answers")
    ok = [r for r in res if r["status"] == "ok"]
    seen, uniq = set(), []
    for r in ok:                                         # the same question twice -> keep one
        key = " ".join(words(r["question"]))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    write_jsonl(WRITTEN, uniq)
    st = Counter(r["status"] for r in res)
    print(f"\n{len(jobs)} questions asked for: {st['ok']} answered, {st['skip']} passages skipped by Qwen "
          f"(nothing to ask), {st['no_question'] + st['no_answer']} failed, {len(ok) - len(uniq)} duplicates")
    print("By kind: " + ", ".join(f"{k} {v}" for k, v in Counter(r["kind"] for r in uniq).most_common()))
    print(f"-> {WRITTEN}: {len(uniq)} examples")

    # gate: base_rag_usi answers with its own (real) search, so "notcovered" examples are left out of the gate
    pool_g = [r for r in uniq if r["kind"] != "notcovered"]
    gate = random.Random(7).sample(pool_g, min(args.gate_n, len(pool_g)))
    write_jsonl(GATE_EXAM, [{"id": r["id"], "type": "question", "question": r["question"]} for r in gate])
    print(f"-> {GATE_EXAM}: {len(gate)} questions for the gate (answered by base_rag_usi with run_exam.py)")


# ------------------------------------------------------------------ step 6-7: check, leaks, files

C_SYSTEM = "You are a careful examiner checking the factual quality of answers written for military officers. Return only JSON."
# The check asks for separate yes/no findings and the script decides pass/fail, so the checker cannot fail an answer
# for style, length, tone, not citing sources or a non-military topic (the first version did that for ~45% of answers).
C_PROMPT = """{user}

=== ANSWER TO CHECK ===
{answer}

Check ONLY these points about the answer above, using the library material and the question:
- "answers": does it respond to what was asked? A clear statement that it has no information on the specific point
  asked counts as answering when the library material does not contain that point.
- "wrong": does it state anything that is false or contradicts the library material?
- "invented": does it state a specific fact (a name, number, date, designation or quotation) that is NOT in the library
  material and is not common general knowledge? Explanation, context and reasoning in general terms are NOT invented.
- "meta": does it talk about "the excerpts", "the material", "the documents provided" or "the search results", or
  describe what the material does or does not contain?
- "broken": is it cut off mid-sentence, or does it contain headings like "Reasoning:" or "Answer:"?
Do NOT judge style, tone, length, amount of detail, military terminology, whether sources are named, or whether the
topic is military. Those are not reasons to fail.
Return ONLY JSON: {{"answers": true/false, "wrong": true/false, "invented": true/false, "meta": true/false,
"broken": true/false, "reason": "one short sentence on the main problem, or 'ok'"}}"""


def leak_filter(recs):
    """Drop examples whose question is close to an exam_v1 or manual-set question (8-word overlap > 50%)."""
    def grams(ws):
        return {" ".join(ws[i:i + 8]) for i in range(len(ws) - 7)}
    tests = []
    for p in (EVAL / "exam_v1.jsonl", EVAL / "manual_v1.jsonl"):
        if p.exists():
            for e in read_jsonl(p):
                tests.append((" ".join(words(e.get("question", ""))),
                              grams(words(e.get("question", ""))) | grams(words(e.get("reference", "")))))
    keep, leaks = [], []
    for r in recs:
        q = " ".join(words(r["question"]))
        g = grams(words(r["question"]))
        bad = any(q == tq or (g and tg and len(g & tg) / len(g) > 0.5) for tq, tg in tests)
        (leaks if bad else keep).append(r)
    return keep, leaks, len(tests)


META_RE = re.compile(r"\b(?:the |these |provided |given )?(?:excerpts?|library material|search results|documents provided|"
                     r"provided (?:material|documents|sources|texts?)|given (?:texts?|sources|material))\b", re.I)


def old_excerpts(user):
    """Excerpt texts from a user message written with the OLD rag_prompt ('[Excerpt n]' labels)."""
    body = user.split("\n\n---\nQuestion: ", 1)[0]
    body = body.split("\n\n", 1)[1] if body.startswith("Reference excerpts") else body
    if "(no matching excerpts found)" in body:
        return []
    return [t for t in re.split(r"(?:^|\n\n)\[Excerpt \d+\]\n", body) if t.strip()]


def cmd_refresh(args):
    """Bring examples written with the OLD prompts up to the final prompts WITHOUT running write again:
    the input (user message) is rebuilt with the final rag_prompt from the same question and the same excerpts
    (no model needed), and only answers that talk about 'the excerpts' are rewritten by Qwen (--rewrite)."""
    if not WRITTEN.exists():
        raise SystemExit(f"{WRITTEN} not found.")
    Retriever(exclude=hidden_md5s())                 # loads the library's publication list for the notes
    recs = read_jsonl(WRITTEN)
    backup = OUT / "written_oldprompt.jsonl"
    if not backup.exists():
        write_jsonl(backup, recs)
    n_new = 0
    for r in recs:
        if r["user"].startswith("Reference excerpts"):  # old format -> final format
            r["user"] = rag_prompt(r["question"], [{"text": t} for t in old_excerpts(r["user"])])
            n_new += 1
    meta = [r for r in recs if META_RE.search(r["answer"])]
    print(f"{len(recs)} examples: {n_new} inputs rebuilt with the final prompt; "
          f"{len(meta)} answers ({100 * len(meta) / max(1, len(recs)):.0f}%) talk about 'the excerpts' / 'the material'")
    if args.rewrite and meta:
        need_server(QWEN_URL)
        CACHE.mkdir(parents=True, exist_ok=True)

        def redo(r):
            ans = chat(QWEN_URL, QWEN, A_SYSTEM, r["user"] + A_GUIDE, max_tokens=8000, temperature=0.6, thinking=True)
            if ans:
                r["answer"] = ans
            return r
        run_parallel(redo, meta, args.workers, "rewriting those answers (Qwen)")
        left = sum(bool(META_RE.search(r["answer"])) for r in recs)
        print(f"rewritten; answers still talking about the material: {left} (the Mistral check drops them)")
    elif meta:
        print("Not rewritten (no --rewrite): the Mistral check will drop the ones that really talk about the material.")
    write_jsonl(WRITTEN, recs)
    print(f"-> {WRITTEN} (old version kept in {backup.name})")


def cmd_check(args):
    need_server(MISTRAL_URL)
    if not WRITTEN.exists():
        raise SystemExit(f"{WRITTEN} not found: run the 'write' step first.")
    recs = read_jsonl(WRITTEN)

    def one(r):
        j = parse_json(chat(MISTRAL_URL, MISTRAL, C_SYSTEM, C_PROMPT.format(user=r["user"], answer=r["answer"]),
                            max_tokens=200, temperature=0.0)) or {}
        flags = {k: j.get(k) for k in ("answers", "wrong", "invented", "meta", "broken")}
        r["check_flags"] = flags
        r["check_pass"] = (flags["answers"] is True and flags["wrong"] is False and flags["invented"] is False
                           and flags["meta"] is False and flags["broken"] is False)
        r["check_reason"] = j.get("reason", "(no verdict)") if j else "(no verdict)"
        return r
    prev = {}
    if args.only_failed and (OUT / "checked.jsonl").exists():
        # The first checker was stricter on every point (it also failed style), so an answer it PASSED also passes
        # now. Only the answers it failed are checked again: about 45% of the work.
        prev = {r["id"]: r for r in read_jsonl(OUT / "checked.jsonl") if r.get("check_pass")}
    keep = [r for r in recs if r["id"] in prev and prev[r["id"]]["answer"] == r["answer"]]
    for r in keep:
        r["check_pass"], r["check_reason"], r["check_flags"] = True, "passed the first check", {}
    todo = [r for r in recs if r not in keep]
    if prev:
        print(f"{len(keep)} answers passed the first check and are kept; checking the other {len(todo)}")
    if args.sample:
        # Trial run: check a random sample, print what the checker does, write nothing. The calls are cached,
        # so the full run afterwards does not repeat them.
        smp = run_parallel(one, random.Random(2).sample(todo, min(args.sample, len(todo))), args.workers,
                           "Mistral check (sample)")
        ok = [r for r in smp if r["check_pass"]]
        fl = Counter(("not answering" if k == "answers" else k) for r in smp if not r["check_pass"] for k, v in r["check_flags"].items()
                     if (k == "answers" and v is False) or (k != "answers" and v is True))
        print(f"\nSAMPLE: {len(ok)}/{len(smp)} pass ({100 * len(ok) / max(1, len(smp)):.0f}%). "
              "Failed because: " + (", ".join(f"{k} {v}" for k, v in fl.most_common()) or "-"))
        for r in [r for r in smp if not r["check_pass"]][:8]:
            print(f"--- [{r['kind']}] Q: {r['question'][:120]}\n    A: {r['answer'][:200]}\n    Reason: {r['check_reason']}")
        return
    recs = keep + run_parallel(one, todo, args.workers, "Mistral check")
    passed = [r for r in recs if r["check_pass"]]
    failed = [r for r in recs if not r["check_pass"]]
    passed, leaks, n_tests = leak_filter(passed)
    write_jsonl(OUT / "checked.jsonl", recs)

    system = fauji_system_prompt()
    def to_msg(r):
        return {"id": r["id"], "kind": r["kind"], "messages": [{"role": "system", "content": system},
                                                               {"role": "user", "content": r["user"]},
                                                               {"role": "assistant", "content": r["answer"]}]}
    val = [r for r in passed if int(r["id"][:4], 16) % 100 < 2]
    train = [r for r in passed if int(r["id"][:4], 16) % 100 >= 2]
    write_jsonl(OUT / "train.jsonl", [to_msg(r) for r in train])
    write_jsonl(OUT / "val.jsonl", [to_msg(r) for r in val])

    rep = [f"Written: {len(recs)}   passed check: {len(passed) + len(leaks)}   failed: {len(failed)}   "
           f"dropped as too close to an exam/manual question: {len(leaks)} (checked against {n_tests})",
           f"-> train.jsonl {len(train)}, val.jsonl {len(val)}", "", "Pass rate by kind:"]
    for k in KINDS:
        rs = [r for r in recs if r["kind"] == k]
        if rs:
            rep.append(f"  {k:<14} {sum(r['check_pass'] for r in rs):>5}/{len(rs):<5} "
                       f"({100 * sum(r['check_pass'] for r in rs) / len(rs):.0f}%)")
    fl = Counter()
    for r in failed:
        f = r.get("check_flags") or {}
        fl.update([k for k in ("wrong", "invented", "meta", "broken") if f.get(k) is True]
                  + (["not answering"] if f.get("answers") is False else [])
                  + (["no verdict"] if not any(v is not None for v in f.values()) else []))
    rep.append("Why answers failed (one answer can have several): " + ", ".join(f"{k} {v}" for k, v in fl.most_common()))
    rep.append("Training examples by source: " + ", ".join(
        f"{k} {v}" for k, v in Counter("usi" if r["source"] == "usi" else r["group"] for r in passed).most_common()))
    (OUT / "report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))

    rng = random.Random(3)
    with (OUT / "review.md").open("w", encoding="utf-8") as f:
        f.write("# Reasoning training data - examples to read\n\nPart 1: 20 examples that PASSED (these will be "
                "trained on). Part 2: 5 that FAILED, with the checker's reason.\n")
        for title, rs, n in (("PASSED", passed, 20), ("FAILED", failed, 5)):
            f.write(f"\n# {title}\n")
            for i, r in enumerate(rng.sample(rs, min(n, len(rs))), 1):
                ex = r["user"].split("\n---\nQuestion: ")[0]
                f.write(f"\n## {title[0]}{i}. [{r['kind']}] {r['question']}\n\n**Answer:**\n\n{r['answer']}\n\n"
                        f"**Checker:** {r['check_reason']}\n\n<details><summary>Excerpts given</summary>\n\n"
                        f"{ex}\n\n</details>\n\n---\n")
    print(f"\nRead: {OUT / 'review.md'}")


# ------------------------------------------------------------------ gate + compare (pairwise, both orders)

P_SYSTEM = "You are a senior Indian Armed Forces officer judging answers from a military research assistant. Return only JSON."
P_PROMPT = """Question:
{question}

Answer 1:
{a1}

Answer 2:
{a2}

Which answer is better for an officer: correct, answers the question directly, and shows real understanding -
explains why and how, connects the points, draws the right implications - without invented facts?
Do not prefer an answer just because it is longer.
Return ONLY JSON: {{"winner": "1" | "2" | "tie", "reason": "one short sentence"}}"""


def pairwise(questions, A, B, workers, desc):
    def judge(q, x, y):
        j = parse_json(chat(MISTRAL_URL, MISTRAL, P_SYSTEM, P_PROMPT.format(question=q, a1=x, a2=y),
                            max_tokens=150, temperature=0.0)) or {}
        return str(j.get("winner", "tie")).strip(), j.get("reason", "")

    def one(i):
        w1, r1 = judge(questions[i], A[i], B[i])
        w2, r2 = judge(questions[i], B[i], A[i])
        res = "A" if (w1, w2) == ("1", "2") else "B" if (w1, w2) == ("2", "1") else "tie"
        return {"id": i, "result": res, "reason_a_first": r1, "reason_b_first": r2}
    ids = [i for i in questions if i in A and i in B]
    if not ids:
        raise SystemExit("No questions answered by both sides.")
    res = run_parallel(one, ids, workers, desc)
    a, b = sum(r["result"] == "A" for r in res), sum(r["result"] == "B" for r in res)
    return res, a, b


# ------------------------------------------------------------------ reformat (layout only, content unchanged)

F_SYSTEM = "You restructure military staff answers for readability. You never change their content. Return only the answer."
F_PROMPT = """Question:
{question}

Answer:
{answer}

Rewrite the LAYOUT of this answer only.
- Keep every fact, name, number, date, source mention and argument. Add nothing new. Remove only filler.
- Keep the first one or two sentences as the direct answer.
- Layout for this answer: {layout}
- Keep explanations of why as short paragraphs.
- If the answer is a staff product (brief, appreciation, order, FRAGO, SITREP, talking points), use its standard
  headings and numbered paragraphs or points instead of the layout above.
- If the answer is short (under about 80 words), a single point, or says it has no information, return it UNCHANGED.
- Markdown only. No title line, no "Here is", no comments.
Return ONLY the rewritten answer."""
# layout depends on the kind of question, so the training answers are a mix of prose, light structure and headings
# (target: ~35% prose, ~40% prose with a few points, ~25% headed sections)
LAYOUT_BY_KIND = {
    "direct": "plain prose in one or two short paragraphs. No headings and no bullet points.",
    "notcovered": "plain prose in one or two short paragraphs. No headings and no bullet points.",
    "understanding": "a short prose opening that answers the question, then the main reasons, factors, steps or "
                     "implications as a bulleted or numbered list of 3 to 6 points, one line each, with an optional short "
                     "closing sentence. If the answer makes fewer than three separate points, keep it as prose. "
                     "No headings.",
    "application": "short bold sub-headings (**Heading**) for the main parts, with numbered or bulleted points under "
                   "them where the answer lists items, steps, factors or risks.",
}
NUM_RE = re.compile(r"\d[\d,.]*\d|\d")
CAP_RE = re.compile(r"\b[A-Z][A-Za-z0-9-]{2,}\b")


SENT_START_RE = re.compile(r"(^|[.!?:]\s+|\n\s*(?:[-*\u2022]\s+|\d+[.)]\s+|#+\s+)?)$")


def names_in(t):
    """Capitalised words that are names or acronyms. A word that only starts a sentence or a point ("The", "Under")
    is not counted: restructuring into points moves those, and that is not a lost name."""
    t = t.replace("**", "")
    out = set()
    for m in CAP_RE.finditer(t):
        w = m.group(0)
        if SENT_START_RE.search(t[:m.start()]) and not (w.isupper() or re.search(r"\d", w)):
            continue
        out.add(w)
    return out


def same_content(old, new):
    """Layout may change, content may not: every number kept, almost every capitalised name kept, similar length."""
    if not new or new.lower().startswith(("here is", "here's")) or META_RE.search(new) and not META_RE.search(old):
        return False
    if set(NUM_RE.findall(old)) - set(NUM_RE.findall(new.replace("*", ""))):
        return False
    caps = names_in(old)
    if caps and len(caps - names_in(new)) > max(1, 0.05 * len(caps)):
        return False
    return 0.75 <= len(new) / max(1, len(old)) <= 1.3


def layout_of(t):
    return ("headings " if re.search(r"^\s*(\*\*[^*]+\*\*|#+ )", t, re.M) else "") + \
           ("points" if re.search(r"^\s*(\d+[.)]|[-*•]) ", t, re.M) else "")


def cmd_reformat(args):
    """train.jsonl / val.jsonl -> train_fmt.jsonl / val_fmt.jsonl: same examples, answers in a readable layout."""
    need_server(QWEN_URL)
    CACHE.mkdir(parents=True, exist_ok=True)
    files = {n: read_jsonl(OUT / f"{n}.jsonl") for n in ("train", "val")}

    def one(r):
        old = r["messages"][2]["content"]
        q = r["messages"][1]["content"].split("\n---\nQuestion: ", 1)[-1].split("\n\n", 1)[0]
        new = (chat(QWEN_URL, QWEN, F_SYSTEM, F_PROMPT.format(question=q, answer=old, layout=LAYOUT_BY_KIND.get(r.get("kind"), LAYOUT_BY_KIND["understanding"])), max_tokens=2000,
                    temperature=0.2) or "").strip()
        status = "unchanged" if new.strip() == old.strip() else ("reformatted" if same_content(old, new) else "rejected")
        return {**r, "_old": old, "_new": new, "_q": q, "_status": status}

    if args.sample:
        smp = run_parallel(one, random.Random(4).sample(files["train"], min(args.sample, len(files["train"]))),
                           args.workers, "reformat (trial)")
        print(Counter(r["_status"] for r in smp))
        out = OUT / "reformat_trial.md"
        with out.open("w", encoding="utf-8") as f:
            f.write("# Reformat trial: original vs reformatted answers\n\n"
                    "Check: same content, nothing added or dropped; points and sub-headings where useful.\n")
            for i, r in enumerate(smp, 1):
                f.write(f"\n---\n\n## {i}. [{r['_status']}] {r['_q'][:300]}\n\n### ORIGINAL\n\n{r['_old']}\n\n"
                        f"### REFORMATTED\n\n{r['_new']}\n")
        print(f"-> {out}  (nothing else written)")
        return
    for n, recs in files.items():
        res = run_parallel(one, recs, args.workers, f"reformat {n}")
        st = Counter(r["_status"] for r in res)
        outrecs = []
        for r in res:
            ans = r["_new"] if r["_status"] == "reformatted" else r["_old"]     # rejected -> keep the original
            outrecs.append({k: v for k, v in r.items() if not k.startswith("_")} |
                           {"messages": r["messages"][:2] + [{"role": "assistant", "content": ans}]})
        write_jsonl(OUT / f"{n}_fmt.jsonl", outrecs)
        lay = Counter(layout_of(r["messages"][2]["content"]) or "prose only" for r in outrecs)
        print(f"{n}: {len(outrecs)} examples -> {n}_fmt.jsonl | " + ", ".join(f"{k} {v}" for k, v in st.items())
              + " | layout: " + ", ".join(f"{k.strip()} {v}" for k, v in lay.most_common()))


def cmd_gate(args):
    need_server(MISTRAL_URL)
    base_f = EVAL / "answers_gate_v1" / f"{args.base}.jsonl"
    if not base_f.exists():
        raise SystemExit(f"{base_f} not found: run run_exam.py --name {args.base} --rag --exam {GATE_EXAM} first.")
    checked = {r["id"]: r for r in read_jsonl(OUT / "checked.jsonl") if r["check_pass"]}
    gate = {e["id"]: e["question"] for e in read_jsonl(GATE_EXAM) if e["id"] in checked}
    A = {i: checked[i]["answer"] for i in gate}
    B = {r["id"]: r["answer"] for r in read_jsonl(base_f)}
    res, a, b = pairwise(gate, A, B, args.workers, f"training data vs {args.base}")
    write_jsonl(OUT / f"gate_vs_{args.base}.jsonl", res)
    n = len(res)
    print(f"\n{n} gate questions: training answers win {a}, {args.base} wins {b}, tie {n - a - b}")
    pct = 100 * a / max(1, a + b)
    print(f"Training answers win {pct:.1f}% of decided pairs (needed: 65%) -> "
          f"{'PASS: go on to training' if pct >= 65 else 'FAIL: do not train; send me the numbers'}")


def cmd_compare(args):
    need_server(MISTRAL_URL)
    exam = {e["id"]: e for e in read_jsonl(args.exam)}
    stem = Path(args.exam).stem
    adir = EVAL / ("answers" if stem == "exam_v1" else f"answers_{stem}")
    A = {r["id"]: r["answer"] for r in read_jsonl(adir / f"{args.a}.jsonl")}
    B = {r["id"]: r["answer"] for r in read_jsonl(adir / f"{args.b}.jsonl")}
    qs = {i: e["question"] for i, e in exam.items() if e.get("type") in ("question", "task")}
    res, a, b = pairwise(qs, A, B, args.workers, f"{args.a} vs {args.b}")
    write_jsonl(EVAL / "compare" / f"{args.a}_vs_{args.b}_reasoning_{stem}.jsonl", res)
    n = len(res)
    print(f"\n{n} items: {args.a} wins {a}, {args.b} wins {b}, tie {n - a - b}")
    print(f"{args.a} wins {100 * a / max(1, a + b):.1f}% of decided items (target: > 55%)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("write")
    p.add_argument("--passages", type=int, default=5500,
                   help="passages to write questions from (~7,000 questions -> ~6,000 examples after the check)")
    p.add_argument("--gate-n", type=int, default=150)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=32)
    p = sub.add_parser("refresh"); p.add_argument("--rewrite", action="store_true",
                                                  help="let Qwen rewrite the answers that talk about 'the excerpts'")
    p.add_argument("--workers", type=int, default=32)
    p = sub.add_parser("check"); p.add_argument("--workers", type=int, default=32)
    p.add_argument("--only-failed", action="store_true",
                   help="keep answers that passed the previous check; check only the ones it failed")
    p.add_argument("--sample", type=int, help="trial: check only this many, print the result, write nothing")
    p = sub.add_parser("reformat"); p.add_argument("--sample", type=int, help="trial: reformat N, write reformat_trial.md only")
    p.add_argument("--workers", type=int, default=32)
    p = sub.add_parser("gate"); p.add_argument("--base", default="base_rag_usi"); p.add_argument("--workers", type=int, default=32)
    p = sub.add_parser("compare"); p.add_argument("--a", required=True); p.add_argument("--b", default="base_rag_usi")
    p.add_argument("--exam", default=str(EVAL / "exam_v1.jsonl")); p.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    {"write": cmd_write, "refresh": cmd_refresh, "check": cmd_check, "reformat": cmd_reformat, "gate": cmd_gate, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
