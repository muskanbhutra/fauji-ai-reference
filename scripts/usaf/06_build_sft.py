"""
STEP 6 - SFT (instruction) data. Writes
    data/usaf/sft.jsonl          training pairs
    data/usaf/sft_val.jsonl      held-out pairs (~5%)
    data/usaf/sft_review.md      a random sample to READ before training
    data/usaf/orgs.csv           which organisation each document belongs to (edit if needed)

Every line uses the chat format your server uses, with the same system prompt
(read from server/chatbot_server_v2.py), so training matches serving:
    {"messages": [{"role": "system", "content": "<FAUJI_SYSTEM_PROMPT>"},
                  {"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}],
     "source": "USAF", "doc_id": "afi10-401", "task": "responsibility", "origin": "llm"}

Three kinds of pairs:
  A. GLOSSARY pairs from the acronyms/terms parsed in step 3 (all of them, no cap;
     the same acronym+expansion from several documents is kept once).
  B. GENERATED pairs: every chunk of data/pretrain_all.jsonl is sent to a Qwen
     model served by vLLM on your own GPU, which writes questions and answers
     using ONLY that chunk (3 per chunk; 2 for old web/Wikipedia chunks).
  C. IDENTITY pairs: "Who are you?" -> "I am Fauji.ai ..." (fixed list below).

Attribution (the "middle option"): answers name the ORGANISATION ("In USAF
doctrine, ...", "NATO doctrine holds ...", "Under Indian Army rules, ...") but
not publication numbers, unless the question itself names the publication.
Web/Wikipedia chunks: no attribution. The organisation of each document comes
from data/usaf/orgs.csv, filled in automatically on the first run (USAF folders
-> USAF, nato/ -> NATO, india/ -> from the download URL). Check it once.

Results are cached in data/usaf/sft_cache/, so an interrupted run resumes
without regenerating chunks already done.

Run (model server must be running, see the steps):
    python scripts/usaf/06_build_sft.py --dry-run                     # write orgs.csv, print 3 prompts
    python scripts/usaf/06_build_sft.py --model Qwen/Qwen3.8-27B-FP8 --limit 20     # pilot
    python scripts/usaf/06_build_sft.py --model Qwen/Qwen3.8-27B-FP8                # everything
    python scripts/usaf/06_build_sft.py --no-llm                      # glossary + identity only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from tqdm import tqdm

from common import CLEAN, ROOT, USAF, fauji_system_prompt, read_jsonl, selected_docs, write_jsonl

PROMPT_VERSION = "v2"
CACHE = USAF / "sft_cache"
ORGS = USAF / "orgs.csv"
FETCH_LOG = USAF / "raw_pdfs" / "india" / "fetch_log.csv"

TASKS = {
    "directive": [
        "responsibility: who is responsible for something, or what a named role/office must do",
        "requirement: what is required, permitted or prohibited, and under what conditions",
        "procedure: the steps or process to follow, as a numbered list",
        "scenario: a short realistic situation a unit or officer faces; answer what the rules require them to do",
        "summary: brief a commander on this material in 3-5 crisp points",
    ],
    "doctrine": [
        "explain: explain a doctrinal concept in plain staff-officer language",
        "rationale: why the concept or principle matters to military operations",
        "compare: contrast two concepts, roles or approaches described in the material",
        "scenario: apply the doctrine to a short realistic operational situation",
        "summary: summarise the key doctrinal points for a staff briefing",
    ],
    "memo": [
        "change: what this guidance memorandum changes in the parent publication",
        "requirement: the new or revised requirement and who it applies to",
        "summary: summarise the memorandum for a commander",
    ],
    "generic": [
        "explain: explain the main idea or organisation described",
        "factual: a specific factual question (who, what, when, how many) answered from the material",
        "requirement: what a rule, act or procedure in the material requires, if it contains any",
        "summary: summarise the material in 3-5 points",
    ],
    "web": [
        "factual: a specific factual question (who, what, when, how many) answered from the material",
        "explain: explain an organisation, event, system or concept described",
        "summary: summarise the material in 3-5 points",
    ],
}
STAFF_TASK = ("staff_product: draft a short staff product grounded in the material "
              "(talking points, a brief, or a short memo paragraph)")

GEN_SYSTEM = ("You write high-quality supervised fine-tuning data for a military staff assistant. "
              "You are careful never to add facts that are not in the source material.")

PROMPT = """Source: {source}
Organisation the material belongs to: {org_label}

<material>
{text}
</material>

Write {n} question-answer pairs using ONLY facts stated in the material above.

Task types to use (choose the ones the material supports, and vary them):
{tasks}

Rules:
- The question must read like a real request from an officer who has NOT seen the material. Never write "the passage", "the text", "the material", "this section", "the excerpt" or "the document". {question_pub}
- Every answer must be fully supported by the material. Do not add facts, numbers, dates, names or examples that are not in it.
- {attribution}
- Formal, precise register. Answers 40-220 words. Use numbered points for procedures and lists.
- If the material has no substantive content (lists of forms, addresses, distribution lists, change logs, tables of contents), return [].

Return ONLY a JSON array, no other text:
[{{"task": "<task type>", "instruction": "<question>", "response": "<answer>"}}]"""

ATTR_ORG = ("Answers attribute the content to its organisation in natural wording, e.g. \"In {org} doctrine, ...\", "
            "\"Under {org} regulations, ...\" or \"{org} practice is to ...\". Do NOT cite publication numbers or "
            "titles unless the question itself names the publication. Never present {org} rules or doctrine as "
            "universal or as another nation's practice.")
ATTR_NONE = "State the facts plainly. Do not mention any source, website or document."

BANNED = re.compile(r"\b(the|this|above|provided|given) (passage|text|material|excerpt|section|document above|content)\b"
                    r"|\bas mentioned above\b|\baccording to the (passage|text|material)\b", re.I)

ACR_Q = ["What does {t} stand for{u}?", "Expand the acronym {t}{u}.", "What is {t}{u}?", "What is the full form of {t}{u}?"]
TERM_Q = ["Define '{t}'{u}.", "What is meant by {t}{u}?", "Give the definition of {t}{u}."]

IDENTITY_Q = [
    "Who are you?", "What is your name?", "Introduce yourself.", "What are you?", "Which assistant am I talking to?",
    "What can you help me with?", "What do you do?", "Are you ChatGPT?", "Are you Qwen?", "Tell me about yourself.",
    "What is Fauji.ai?", "Hi, who am I speaking with?", "What kind of questions can I ask you?",
    "What is your purpose?", "Who should I ask about military doctrine?", "Are you a human?",
    "What are you trained on?", "Can you help with staff work?", "Hello!", "What should I call you?",
]
IDENTITY_A = [   # kept consistent with FAUJI_SYSTEM_PROMPT in server/chatbot_server_v2.py
    "I am fauji.ai, built on Qwen: a fine-tuned version of Qwen2.5-7B adapted for the Indian Armed Forces. I am "
    "trained on Indian, NATO and US defence doctrine and publications, and I can explain doctrine, regulations, "
    "organisations, terminology and procedures, or help with staff work such as briefs, summaries and talking points.",
    "I'm fauji.ai, an assistant built on Qwen (a fine-tuned Qwen2.5-7B) for the Indian Armed Forces. Ask me about "
    "military doctrine, rules and regulations, terms and acronyms, or for help drafting briefs and summaries in "
    "staff officer register.",
]


def msg(system, user, assistant):
    return [{"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}]


# ---------------------------------------------------------------- organisations
DOMAIN_ORG = [("indiannavy", "Indian Navy"), ("mod.gov.in", "Indian Ministry of Defence"),
              ("mea.gov.in", "Indian Ministry of External Affairs"), ("drdo", "DRDO"),
              ("pib.gov.in", "Government of India"), ("idsa", "MP-IDSA"), ("usiofindia", "USI of India"),
              ("bharatshakti", "Indian Armed Forces"), ("spacesecurityportal", "Indian Air Force"),
              ("defense.gov", "US Department of Defense"), ("state.gov", "US Department of State"),
              ("gov.uk", "UK Government"), ("dfat.gov.au", "Australian Government"), ("defence.gov.au", "Australian Defence"),
              ("ethz.ch", "")]


def load_orgs(docs_rows, chunk_doc_ids):
    """doc_id -> organisation; creates/extends data/usaf/orgs.csv with defaults."""
    orgs = {}
    if ORGS.exists():
        with ORGS.open(encoding="utf-8") as f:
            orgs = {r["doc_id"]: r["org"] for r in csv.DictReader(f)}
    url_org = {}
    if FETCH_LOG.exists():
        with FETCH_LOG.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("pdf_file"):
                    dom = urlparse(r["url"]).netloc.lower()
                    org = next((o for k, o in DOMAIN_ORG if k in dom), "")
                    url_org[r["pdf_file"].rsplit(".", 1)[0].lower()] = org
    added = 0
    for r in docs_rows:
        if r["doc_id"] in orgs:
            continue
        f = r["file"].replace("\\", "/").lower()
        if f.startswith("nato/"):
            org = "NATO"
        elif f.startswith("india/"):
            org = url_org.get(r["doc_id"], "Indian Armed Forces" if "navy" not in r["doc_id"] else "Indian Navy")
        elif "spacepower" in r["doc_id"]:
            org = "US Space Force"
        else:
            org = "USAF"
        orgs[r["doc_id"]] = org
        added += 1
    for d in chunk_doc_ids:                       # html documents (not in the manifest)
        if d not in orgs:
            orgs[d] = "USAF" if d.startswith("wsii") else ""
            added += 1
    if added:
        with ORGS.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["doc_id", "org"])
            w.writerows(sorted(orgs.items()))
        print(f"orgs.csv: {added} documents added with default organisations -> check {ORGS}")
    return orgs


# ---------------------------------------------------------------- A. glossary
def glossary_pairs(docs, orgs, system, rng):
    acr, terms = {}, {}
    for d in docs:
        org = orgs.get(d["doc_id"], "")
        for e in d["glossary"]["acronyms"]:
            key = (e["term"].strip().upper(), e["definition"].strip().lower().rstrip("."))
            acr.setdefault(key, [e["term"].strip(), e["definition"].strip().rstrip("."), set(), d["doc_id"]])[2].add(org)
        for e in d["glossary"]["terms"]:
            key = (e["term"].strip().lower(), e["definition"].strip().lower()[:120])
            terms.setdefault(key, [e["term"].strip(), e["definition"].strip(), set(), d["doc_id"]])[2].add(org)
    out = []
    for t, dfn, os_, doc in acr.values():
        if not (1 < len(t) <= 20 and len(dfn) >= 3):
            continue
        o = sorted(x for x in os_ if x)
        u = f" in {o[0]} usage" if len(o) == 1 else ""
        a = f"{t} stands for {dfn}" + (f" ({', '.join(o)})." if o else ".")
        out.append({"messages": msg(system, rng.choice(ACR_Q).format(t=t, u=u), a), "source": ", ".join(o),
                    "doc_id": doc, "task": "acronym", "origin": "glossary"})
    for t, dfn, os_, doc in terms.values():
        if len(dfn) < 20:
            continue
        o = sorted(x for x in os_ if x)
        u = f" in {o[0]} usage" if len(o) == 1 else ""
        body = dfn if dfn.endswith((".", ")")) else dfn + "."
        a = (f"In {o[0]} usage, {t} is defined as: {body}" if len(o) == 1 else f"{t[:1].upper() + t[1:]}: {body}")
        out.append({"messages": msg(system, rng.choice(TERM_Q).format(t=t, u=u), a), "source": ", ".join(o),
                    "doc_id": doc, "task": "definition", "origin": "glossary"})
    return out


UNKNOWN_Q_ACR = ["What does {x} stand for?", "Expand the acronym {x}.", "What is {x} in military usage?",
                 "What is the full form of {x}?", "Explain what {x} means."]
UNKNOWN_Q_PUB = ["Summarise {p}.", "What does {p} cover?", "What are the key provisions of {p}?",
                 "Who is responsible for implementing {p}?", "Brief me on {p}."]
UNKNOWN_A = [
    "I don't have information about {x} in the material I was trained on, so I can't say what it means. It may be a "
    "term, acronym or publication I haven't seen, or it may be misspelt. Please check the source document, or share "
    "the relevant text and I can help with it.",
    "I'm not aware of {x}. It doesn't appear in the doctrine, regulations and glossaries I was trained on, and I don't "
    "want to guess. If you can share the document or some context, I can work through it with you.",
]


def unknown_pairs(system, known_acr, known_pubs, n, rng):
    """'Not in my knowledge' pairs about invented acronyms and publications, so the model
    learns to say it doesn't know instead of making something up."""
    rare = "QXZJVWK"
    out, seen = [], set()
    while len(out) < n:
        if rng.random() < 0.65:                         # invented acronym with 2 rare letters
            k = rng.randint(4, 5)
            letters = [rng.choice("ABCDEFGHILMNOPRSTU") for _ in range(k - 2)] + [rng.choice(rare) for _ in range(2)]
            x = "".join(rng.sample(letters, k))
            if x in known_acr or x in seen:
                continue
            q = rng.choice(UNKNOWN_Q_ACR).format(x=x)
        else:                                           # publication numbers in series that do not exist
            x = rng.choice([f"AFI {rng.randint(92, 98)}-{rng.randint(101, 999)}",       # AF series 92-98 are unused
                            f"AFMAN {rng.randint(92, 98)}-{rng.randint(101, 999)}",
                            f"AJP-{rng.choice([7, 8])}.{rng.randint(1, 29)}"])           # no AJP-7 / AJP-8 series
            if x.upper() in known_pubs or x in seen:
                continue
            q = rng.choice(UNKNOWN_Q_PUB).format(p=x)
        seen.add(x)
        out.append({"messages": msg(system, q, rng.choice(UNKNOWN_A).format(x=x)), "source": "", "doc_id": "",
                    "task": "unknown", "origin": "unknown"})
    return out


def identity_pairs(system):
    return [{"messages": msg(system, q, IDENTITY_A[i % len(IDENTITY_A)]), "source": "", "doc_id": "",
             "task": "identity", "origin": "identity"} for i, q in enumerate(IDENTITY_Q * 2)]


# ---------------------------------------------------------------- B. generated
def build_prompt(chunk, meta, org, n, rng):
    if meta:
        fam = meta["family"] if meta["family"] in TASKS else "generic"
        source = f'{meta["pub_id"]} ({meta["type_name"]})' + (f', "{meta["title"]}"' if meta.get("title") else "")
        question_pub = (f'Occasionally (not always) a question may name the publication, e.g. "Under {meta["pub_id"]}, '
                        f'...?"; only then may the answer refer to it.') if meta.get("pub_id") else ""
    else:
        fam = "web" if chunk.get("source") == "old" else "generic"
        source = chunk["text"].split("\n", 1)[0][:200]
        question_pub = ""
    tasks = list(TASKS[fam])
    if fam not in ("memo", "web") and rng.random() < 0.25:
        tasks.append(STAFF_TASK)
    return PROMPT.format(source=source, org_label=org or "(general / encyclopedic source)", text=chunk["text"], n=n,
                         tasks="\n".join(f"- {t}" for t in tasks), question_pub=question_pub,
                         attribution=ATTR_ORG.format(org=org) if org else ATTR_NONE)


def call_llm(cfg, model, prompt, retries=4):
    import requests
    body = {"model": model, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 2500,
            "messages": [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(retries):
        try:
            r = requests.post(cfg["url"].rstrip("/") + "/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {cfg['key']}"}, timeout=900)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content") or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S)       # drop any reasoning that slipped in
        except Exception as e:
            wait = 2 ** attempt * 5
            tqdm.write(f"  server error ({type(e).__name__}: {str(e)[:120]}), retry in {wait}s")
            time.sleep(wait)
    return None


def parse_pairs(text):
    if not text:
        return []
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [x for x in arr if isinstance(x, dict) and x.get("instruction") and x.get("response")]


def good(p):
    ins, res = str(p["instruction"]).strip(), str(p["response"]).strip()
    if BANNED.search(ins) or BANNED.search(res):
        return False
    return 15 <= len(ins) <= 600 and 80 <= len(res) <= 2500


def pick_pilot(chunks, orgs, n, seed):
    """n chunks spread over the different organisations/sources."""
    groups = {}
    for c in chunks:
        groups.setdefault(orgs.get(c["doc_id"]) or c.get("source", "?"), []).append(c)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    out, keys = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="limit glossary/LLM to these doc ids")
    ap.add_argument("--chunks", default=str(ROOT / "data" / "pretrain_all.jsonl"),
                    help="pretraining chunks to generate from (training split only)")
    ap.add_argument("--base-url", default=os.environ.get("SFT_GEN_URL", "http://localhost:8100/v1"))
    ap.add_argument("--api-key", default=os.environ.get("SFT_GEN_KEY", "EMPTY"))
    ap.add_argument("--model", default=os.environ.get("SFT_GEN_MODEL", ""))
    ap.add_argument("--pairs-per-chunk", type=int, default=3)
    ap.add_argument("--pairs-web", type=int, default=2, help="pairs per old web/Wikipedia chunk")
    ap.add_argument("--limit", type=int, help="pilot: only N chunks, spread over sources")
    ap.add_argument("--workers", type=int, default=32, help="parallel requests to the server")
    ap.add_argument("--no-llm", action="store_true", help="glossary + identity pairs only")
    ap.add_argument("--dry-run", action="store_true", help="write orgs.csv, print 3 prompts, exit")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--exclude-chunks", default=str(ROOT / "data" / "eval" / "holdout_chunks.txt"),
                    help="chunks held out for the exam (from make_holdout.py); used automatically if the file exists")
    ap.add_argument("--unknown-pairs", type=int, default=300, help="'not in my knowledge' pairs")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    system = fauji_system_prompt()

    rows = selected_docs(args)
    docs, metas = [], {}
    for r in rows:
        p = CLEAN / f"{r['doc_id']}.json"
        if r["release_flag"] and r.get("exclude", "").lower() != "no":
            continue
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if "error" not in d:
                docs.append(d)
                metas[d["doc_id"]] = d
    chunks = [] if args.no_llm else list(read_jsonl(Path(args.chunks)))
    hold = Path(args.exclude_chunks)
    if chunks and hold.exists():
        hidden = {l.split("\t")[0].strip() for l in hold.read_text(encoding="utf-8").splitlines() if l.strip()}
        before = len(chunks)
        chunks = [c for c in chunks if hashlib.md5(c["text"].encode()).hexdigest() not in hidden]
        print(f"exam hold-out: {before - len(chunks)} chunks skipped ({hold})")
    elif chunks:
        print(f"WARNING: no hold-out file at {hold} - run make_holdout.py first if you want an exam")
    if args.only:
        chunks = [c for c in chunks if c["doc_id"] in metas]
    orgs = load_orgs([r for r in rows if r["doc_id"] in metas],
                     {c["doc_id"] for c in chunks if c["doc_id"] not in metas and c.get("source") != "old"})

    records = glossary_pairs(docs, orgs, system, rng)
    print(f"A. glossary pairs: {len(records)}")
    if not args.only:
        records += identity_pairs(system)
        known_acr = {e["term"].strip().upper() for d in docs for e in d["glossary"]["acronyms"]}
        known_pubs = {str(d.get("pub_id", "")).upper() for d in docs}
        records += unknown_pairs(system, known_acr, known_pubs, args.unknown_pairs, random.Random(args.seed + 1))

    if not args.no_llm:
        if args.limit:
            chunks = pick_pilot(chunks, orgs, args.limit, args.seed)
        jobs = []
        for c in chunks:
            meta = metas.get(c["doc_id"])
            org = "" if c.get("source") == "old" else orgs.get(c["doc_id"], "")
            n = args.pairs_web if c.get("source") == "old" else args.pairs_per_chunk
            prng = random.Random(hashlib.md5(c["text"].encode()).hexdigest())
            prompt = build_prompt(c, meta, org, n, prng)
            key = hashlib.sha1(f"{PROMPT_VERSION}|{args.model}|{prompt}".encode()).hexdigest()
            jobs.append((c, org, prompt, key))
        if args.dry_run:
            shown = set()
            for c, org, prompt, _ in jobs:
                kind = "doc" if c["doc_id"] in metas else c.get("source")
                if kind not in shown:
                    shown.add(kind)
                    print(f"\n===== PROMPT ({kind}, org='{org}') =====\n{prompt[:2500]}")
            print(f"\n{len(jobs)} chunks would be sent to the model.")
            return
        if not args.model:
            raise SystemExit("Give --model (the name vLLM serves, e.g. Qwen/Qwen3.8-27B-FP8).")
        cfg = {"url": args.base_url, "key": args.api_key}
        try:
            import requests
            requests.get(args.base_url.rstrip("/") + "/models", timeout=10,
                         headers={"Authorization": f"Bearer {args.api_key}"}).raise_for_status()
        except Exception as e:
            raise SystemExit(f"Cannot reach the model server at {args.base_url} ({e}). Start it first.")
        CACHE.mkdir(parents=True, exist_ok=True)

        def work(job):
            c, org, prompt, key = job
            cp = CACHE / f"{key}.json"
            if cp.exists():
                return c, org, json.loads(cp.read_text(encoding="utf-8"))
            text = call_llm(cfg, args.model, prompt)
            pairs = parse_pairs(text)
            if text is not None:                       # never cache a failed call
                tmp = cp.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}")
                tmp.write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, cp)                    # atomic write
            return c, org, pairs

        raw_n, kept_n, empty = 0, 0, 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(work, j) for j in jobs]
            for f in tqdm(as_completed(futs), total=len(futs), desc="generate"):
                c, org, pairs = f.result()
                empty += not pairs
                for p in pairs:
                    raw_n += 1
                    if not good(p):
                        continue
                    kept_n += 1
                    records.append({"messages": msg(system, str(p["instruction"]).strip(), str(p["response"]).strip()),
                                    "source": org or c.get("source", ""), "doc_id": c["doc_id"],
                                    "task": str(p.get("task", "")).split(":")[0][:30], "origin": "llm"})
        print(f"B. generated pairs: {raw_n} written by the model, {kept_n} passed filters "
              f"({empty} chunks gave none)")

    seen, uniq = set(), []                      # de-duplicate on the question
    for r in records:
        k = re.sub(r"\W+", " ", r["messages"][1]["content"].lower()).strip()
        if r["origin"] in ("identity",) or k not in seen:
            seen.add(k)
            uniq.append(r)
    rng.shuffle(uniq)

    def in_val(r):
        if r["origin"] == "identity":
            return False
        h = int(hashlib.md5(r["messages"][1]["content"].encode()).hexdigest()[:8], 16)
        return h % 1000 < args.val_frac * 1000
    val = [r for r in uniq if in_val(r)]
    train = [r for r in uniq if not in_val(r)]
    write_jsonl(USAF / "sft.jsonl", train)
    write_jsonl(USAF / "sft_val.jsonl", val)

    llm = [r for r in uniq if r["origin"] == "llm"]
    other = [r for r in uniq if r["origin"] != "llm"]
    sample = rng.sample(llm, min(30, len(llm))) + rng.sample(other, min(10, len(other)))
    md = ["# SFT review sample\n", "Read every pair. Is the question natural? Is the answer correct, supported by the "
          "source, and attributed to the right organisation (no publication numbers unless the question names one)?\n"]
    for i, r in enumerate(sample, 1):
        md.append(f"## {i}. [{r['origin']}/{r['task']}] {r['doc_id']} ({r['source']})\n\n"
                  f"**Q:** {r['messages'][1]['content']}\n\n**A:** {r['messages'][2]['content']}\n")
    (USAF / "sft_review.md").write_text("\n".join(md), encoding="utf-8")

    by = {}
    for r in uniq:
        k = f"{r['origin']}/{r['task']}"
        by[k] = by.get(k, 0) + 1
    print(f"\nsft.jsonl: {len(train)}   sft_val.jsonl: {len(val)}   review sample: {USAF / 'sft_review.md'}")
    for k, v in sorted(by.items(), key=lambda x: -x[1])[:20]:
        print(f"  {k:<30}{v:>7}")


if __name__ == "__main__":
    main()
