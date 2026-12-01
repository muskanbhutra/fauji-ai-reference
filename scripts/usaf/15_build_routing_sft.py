"""
ROUTING TRAINING EXAMPLES (step 2c of the improvement plan).

Why: the chatbot asks the model one question ("which tool does this message need?") and uses its one-word answer
(server/skills_api.py, build_route_prompt, called with no system prompt). The fine-tuned model was trained only on
long doctrine answers, so it may answer that question with a paragraph, and it has never been taught to read a list
of tools. These examples teach both: the prompt is EXACTLY the production prompt, the answer is one word.

How the examples are made:
  1. The real skills come straight from server/skills_api.py (so a new skill added there is picked up here).
     Two example future skills are defined below so the model learns to READ the list and not to remember
     "patrol = skill": aircraft_compare and air_strategy_draft.
  2. Qwen 27B (port 8100) writes many differently worded user messages for each skill, and "hard normal" messages
     that look similar (they mention patrols, aircraft, schedules) but ask for knowledge or writing only.
     Ordinary questions are taken from the existing training questions.
  3. Each message gets a tool list: 55% the production list as it is today, 35% production + 1-2 example skills,
     10% a list without the real skill(s). The answer is the skill name if that skill is in the list, else "none".
  4. A separate TEST set (about 40 messages, production prompt) is written with different batches, and any training
     message too close to a test message is removed. The test set is never trained on.

    python scripts/usaf/15_build_routing_sft.py --sample      # trial: a few messages and prompts, nothing written
    python scripts/usaf/15_build_routing_sft.py               # -> data/routing_sft/routing_train.jsonl
                                                              #    data/eval/routing_test_v1.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "routing_sft"
TEST_FILE = ROOT / "data" / "eval" / "routing_test_v1.jsonl"

FAKE_SKILLS = [
    {"name": "aircraft_compare",
     "description": "the user wants the specifications of several aircraft (from uploaded documents or named types) "
                    "put side by side in a comparison table.",
     "examples": ["Compare the endurance and range of these two aircraft",
                  "Make a table of the specifications in the attached data sheets",
                  "Which of these three aircraft has the best payload?"]},
    {"name": "air_strategy_draft",
     "description": "the user wants a draft offensive air campaign plan or air strategy written from a described "
                    "situation (mission, area, enemy air defences, own assets).",
     "examples": ["Draft an air campaign outline to suppress enemy air defences in the western sector",
                  "Prepare an offensive air strategy for the following situation",
                  "Write a first draft of an air tasking plan for this scenario"]},
]
COUNTS = {"real_train": 150, "real_test": 14, "fake_train": 40, "fake_test": 2,
          "neg_train": 90, "neg_test": 12, "norm_train": 90, "norm_test": 10}
STYLES = ["short and plain", "long, with specific numbers and details from a made-up scenario",
          "formal staff wording", "casual wording, as typed quickly", "a polite request that starts with a role or greeting",
          "phrased as a question rather than an order", "very short, under eight words",
          "wording an officer who is not a specialist would use"]
THEMES = ["doctrine and definitions of air patrols and combat air patrol", "history of air operations and patrolling",
          "the roles of different aircraft types (AWACS, tankers, fighters) explained in words",
          "airfield defence and security concepts", "command and control of air operations",
          "short writing tasks about a patrol (a note, a SITREP, briefing points)",
          "maintenance and logistics of aircraft fleets explained conceptually",
          "naval and army patrolling doctrine", "how planning staffs organise their work (concepts, not a schedule)"]

SKILL_PROMPT = """Write {k} different messages that a user might type to a military chat assistant when they want this tool:

Tool: {name} - {desc}
Example requests: {examples}

Style for this batch: {style}
Rules: every message must clearly need this tool; vary the wording, length and details a lot; do not copy the example requests; no numbering inside the messages. (Batch {batch})
Return ONLY a JSON list of {k} strings."""

NEG_PROMPT = """Write {k} different messages that a user might type to a military chat assistant that must NOT be handled by any special tool.

They should look similar on the surface (they mention patrols, aircraft, fleets, airfields, timetables, schedules or plans) but they ask for knowledge, explanation, history, definitions, doctrine, a short piece of writing (a note, a SITREP, briefing points) or an opinion. They must NOT ask for a patrol timetable to be produced, for aircraft specifications to be compared, or for an air campaign plan to be drafted.

Theme for this batch: {theme}
Style for this batch: {style}   (Batch {batch})
Return ONLY a JSON list of {k} strings."""


# ------------------------------------------------------------------ pure helpers

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def jaccard(a, b):
    A, B = set(norm(a).split()), set(norm(b).split())
    return len(A & B) / max(1, len(A | B))


def parse_list(raw):
    if not raw:
        return []
    m = re.search(r"\[.*\]", raw, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except Exception:
        return []
    return [x.strip() for x in items if isinstance(x, str) and 8 <= len(x.strip()) <= 600]


def dedupe(msgs, against=(), thr=0.75, thr_against=0.6):
    """Drop a message that is almost a copy of one already kept (thr) or of one in `against` (thr_against)."""
    out = []
    for m in msgs:
        if any(jaccard(m, o) >= thr for o in out) or any(jaccard(m, o) >= thr_against for o in against):
            continue
        out.append(m)
    return out


def block(name, desc, examples):
    return "%s - %s\n  Examples: %s" % (name, desc, ", ".join('"%s"' % e for e in examples))


def route_prompt(skills, message, none_desc, none_examples, max_chars=1500):
    """Same text as server/skills_api.py build_route_prompt, for any list of skills."""
    tools = "\n".join([block(k["name"], k["description"], k["examples"]) for k in skills]
                      + [block("none", none_desc, none_examples)])
    names = " or ".join([k["name"] for k in skills] + ["none"])
    return ("You decide which tool a user message needs.\n\n"
            "Tools:\n%s\n\n"
            "Message: %s\n\n"
            "Answer with exactly one word: %s." % (tools, message[:max_chars], names))


def pick_list(rng, real, true_skill):
    """Returns (skills_in_prompt, kind_of_list). true_skill is a skill dict or None (ordinary message)."""
    r = rng.random()
    fakes = list(FAKE_SKILLS)
    if r < 0.55:
        return list(real), "production"
    if r < 0.90:
        extra = rng.sample(fakes, rng.choice([1, 2]))
        if true_skill is not None and true_skill in fakes and true_skill not in extra and rng.random() < 0.75:
            extra[0] = true_skill
        lst = list(real) + extra
        rng.shuffle(lst)
        return lst, "production_plus_examples"
    lst = rng.sample(fakes, rng.choice([1, 2]))
    if true_skill is not None and true_skill in fakes and true_skill not in lst and rng.random() < 0.75:
        lst[0] = true_skill
    return lst, "without_real_skill"


def assemble(rng, real, msgs_by_skill, normal_msgs, none_desc, none_examples, md5):
    """msgs_by_skill: {skill name: [messages]}; normal_msgs: messages for no tool. -> list of training records."""
    allskills = {k["name"]: k for k in list(real) + FAKE_SKILLS}
    items = [(allskills[n], m) for n, ms in msgs_by_skill.items() for m in ms] + [(None, m) for m in normal_msgs]
    rng.shuffle(items)
    recs = []
    for skill, msg in items:
        lst, kind = pick_list(rng, real, skill)
        label = skill["name"] if skill is not None and skill["name"] in [k["name"] for k in lst] else "none"
        prompt = route_prompt(lst, msg, none_desc, none_examples)
        recs.append({"id": md5(prompt)[:12], "kind": "routing", "skill": skill["name"] if skill else "none",
                     "label": label, "list": kind,
                     "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": label}]})
    return recs


# ------------------------------------------------------------------ the LLM part

def load_b13():
    spec = importlib.util.spec_from_file_location("b13", ROOT / "scripts" / "usaf" / "13_build_reasoning_sft.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen_skill(b13, skill, n_calls, k, batch0):
    out = []
    for i in range(n_calls):
        b = batch0 + i
        raw = b13.chat(b13.QWEN_URL, b13.QWEN, "You write realistic user messages. Return only JSON.",
                       SKILL_PROMPT.format(k=k, name=skill["name"], desc=skill["description"],
                                           examples="; ".join(skill["examples"]), style=STYLES[b % len(STYLES)],
                                           batch=b), max_tokens=2500, temperature=0.9)
        out += parse_list(raw)
    return out


def gen_neg(b13, n_calls, k, batch0):
    out = []
    for i in range(n_calls):
        b = batch0 + i
        raw = b13.chat(b13.QWEN_URL, b13.QWEN, "You write realistic user messages. Return only JSON.",
                       NEG_PROMPT.format(k=k, theme=THEMES[b % len(THEMES)], style=STYLES[(b * 3) % len(STYLES)],
                                         batch=b), max_tokens=2500, temperature=0.9)
        out += parse_list(raw)
    return out


def questions_from(path, b13):
    qs = []
    for r in b13.read_jsonl(path):
        q = r["messages"][1]["content"].split("\n---\nQuestion: ", 1)[-1].split("\n\n", 1)[0].strip()
        if 15 <= len(q) <= 400:
            qs.append(q)
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="trial: a few messages and prompts, nothing written")
    ap.add_argument("--test-only", action="store_true",
                    help="write only the routing TEST set (data/eval/routing_test_v1.jsonl); no training examples")
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
    sys.path.insert(0, str(ROOT / "server"))
    import skills_api                                          # the real skill list and prompt
    real = skills_api.SKILLS
    nd, ne = skills_api.NONE_DESCRIPTION, skills_api.NONE_EXAMPLES
    assert route_prompt(real, "test message", nd, ne) == skills_api.build_route_prompt("test message"), \
        "my prompt builder no longer matches server/skills_api.py build_route_prompt"

    b13 = load_b13()
    b13.need_server(b13.QWEN_URL)
    b13.CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    k = 6 if args.sample else 20
    calls = (lambda n: 1) if args.sample else (lambda n: max(1, -(-n * 13 // 10 // k)))   # ~30% extra for duplicates

    # --- messages (train pool: batches 0..; test pool: batches 100..)
    pools = {}
    for sk in list(real) + FAKE_SKILLS:
        is_real = sk in list(real)
        tr = [] if args.test_only else gen_skill(b13, sk, calls(COUNTS["real_train" if is_real else "fake_train"]), k, 0)
        te = gen_skill(b13, sk, calls(COUNTS["real_test" if is_real else "fake_test"]) + (1 if not args.sample else 0), k, 100)
        pools[sk["name"]] = (tr, te)
    neg_tr = [] if args.test_only else gen_neg(b13, calls(COUNTS["neg_train"]), k, 0)
    neg_te = gen_neg(b13, calls(COUNTS["neg_test"]) + (1 if not args.sample else 0), k, 100)
    train_q = questions_from(ROOT / "data" / "reasoning_sft" / "train.jsonl", b13)
    val_q = questions_from(ROOT / "data" / "reasoning_sft" / "val.jsonl", b13)
    rng.shuffle(train_q)
    rng.shuffle(val_q)

    # --- test set first, then train messages with anything too close to a test message removed
    test_by, test_none, test_all = {}, [], []
    for name, (tr, te) in pools.items():
        is_real = name in [s["name"] for s in real]
        want = COUNTS["real_test" if is_real else "fake_test"]
        test_by[name] = dedupe(te)[:want]
        test_all += test_by[name]
    test_neg = dedupe(neg_te)[:COUNTS["neg_test"]]
    test_norm = dedupe(val_q)[:COUNTS["norm_test"]]
    test_all += test_neg + test_norm

    train_by = {}
    for name, (tr, te) in pools.items():
        is_real = name in [s["name"] for s in real]
        want = COUNTS["real_train" if is_real else "fake_train"]
        train_by[name] = dedupe(tr, against=test_all)[:want]
    train_neg = dedupe(neg_tr, against=test_all)[:COUNTS["neg_train"]]
    train_norm = dedupe(train_q, against=test_all)[:COUNTS["norm_train"]]

    recs = assemble(rng, real, train_by, train_neg + train_norm, nd, ne, b13.md5)

    real_names = [s["name"] for s in real]
    test_recs = []
    for name, ms in test_by.items():
        for m in ms:
            test_recs.append({"message": m, "skill": name, "label": name if name in real_names else "none",
                              "type": "skill request" if name in real_names else "other skill (not in the list)"})
    for m in test_neg:
        test_recs.append({"message": m, "skill": "none", "label": "none", "type": "hard normal"})
    for m in test_norm:
        test_recs.append({"message": m, "skill": "none", "label": "none", "type": "normal question"})
    for i, r in enumerate(test_recs):
        r["id"] = f"rt{i:03d}"
        r["prompt"] = skills_api.build_route_prompt(r["message"])

    if args.test_only:
        b13.write_jsonl(TEST_FILE, test_recs)
        print(f"Test messages: {len(test_recs)} (" + ", ".join(f"{k_} {v}" for k_, v in Counter(r['type'] for r in test_recs).items())
              + f")\n-> {TEST_FILE}  (test set only; no training examples were made)")
        return
    print(f"\nTrain messages: " + ", ".join(f"{n} {len(v)}" for n, v in train_by.items())
          + f", hard normal {len(train_neg)}, ordinary questions {len(train_norm)}")
    print(f"Test messages:  {len(test_recs)} (" + ", ".join(f"{k_} {v}" for k_, v in Counter(r['type'] for r in test_recs).items()) + ")")
    print("Training examples: " + str(len(recs)) + " | answer: " + ", ".join(f"{k_} {v}" for k_, v in Counter(r["label"] for r in recs).most_common())
          + " | list: " + ", ".join(f"{k_} {v}" for k_, v in Counter(r["list"] for r in recs).most_common()))

    short = [f"{n}: {len(v)} of {COUNTS['real_train' if n in real_names else 'fake_train']}" for n, v in train_by.items()
             if len(v) < COUNTS["real_train" if n in real_names else "fake_train"]]
    short += [f"hard normal: {len(train_neg)} of {COUNTS['neg_train']}"] if len(train_neg) < COUNTS["neg_train"] else []
    short += [f"ordinary questions: {len(train_norm)} of {COUNTS['norm_train']}"] if len(train_norm) < COUNTS["norm_train"] else []
    if short and not args.sample:
        print("WARNING, fewer messages than planned (usually because many were near-duplicates): " + "; ".join(short))
    if args.sample:
        if not recs:
            print("(no training examples in the trial: too few messages after removing near-duplicates)")
            return
        for name, v in train_by.items():
            print(f"\n[{name}]\n  " + "\n  ".join(v[:4]))
        print("\n[hard normal]\n  " + "\n  ".join(train_neg[:4]))
        print("\n--- one full training prompt ---\n" + recs[0]["messages"][0]["content"] + "\nANSWER: " + recs[0]["messages"][1]["content"])
        print("\n(trial: nothing written)")
        return
    b13.write_jsonl(OUT / "routing_train.jsonl", recs)
    b13.write_jsonl(TEST_FILE, test_recs)
    with (OUT / "review.md").open("w", encoding="utf-8") as f:
        f.write("# Routing messages - read a sample\n")
        for name, v in train_by.items():
            f.write(f"\n## {name} (first 12 of {len(v)})\n" + "\n".join(f"- {m}" for m in v[:12]) + "\n")
        f.write(f"\n## hard normal (first 15 of {len(train_neg)})\n" + "\n".join(f"- {m}" for m in train_neg[:15]) + "\n")
    print(f"-> {OUT / 'routing_train.jsonl'} ({len(recs)})\n-> {TEST_FILE} ({len(test_recs)}; never merged into training)\n-> {OUT / 'review.md'}")


if __name__ == "__main__":
    main()
