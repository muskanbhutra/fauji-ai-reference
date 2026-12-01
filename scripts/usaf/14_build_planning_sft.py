"""
PLANNING AND ARITHMETIC TRAINING EXAMPLES (step 2b of the improvement plan).

Why: the fine-tuned model is weak on staff calculations and planning tasks, and the training data had none.

How the examples are made (nothing here depends on the model getting a number right):
  1. Python invents a calculation problem from one of 8 staff templates (road move, column length, supply lift, fuel,
     force ratio, one-third/two-thirds time rule, CAP aircraft requirement, ammunition lift) and works out the
     correct steps and final results itself.
  2. Qwen 27B (port 8100) turns the givens into a realistic staff task (no results in it).
  3. The chatbot's own search is run on the task, so the example has the same shape as a real chat: 4 library
     excerpts (usually not relevant to a calculation) + the task. The model learns to answer the task anyway.
  4. Qwen 27B writes the answer from the computed steps, in one of 3 layouts (prose / numbered points / headings).
  5. Code checks the answer: every final result is in it, and no number appears that is not in the givens or the
     computed steps. Failed answers are retried (4 attempts, each told what was wrong with the last) and then skipped.

    python scripts/usaf/14_build_planning_sft.py --sample 16     # trial: 16 examples, review file only
    python scripts/usaf/14_build_planning_sft.py                 # all (default 500) -> data/planning_sft/planning.jsonl
Every LLM call is cached: an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "planning_sft"


# ------------------------------------------------------------------ small helpers

def g(x):
    """Number without trailing zeros: 2.0 -> '2', 2.5 -> '2.5'."""
    return f"{round(x, 4):g}"


def hhmm(m):
    m %= 1440
    return f"{m // 60:02d}{m % 60:02d}"


def hm(m):
    return f"{m // 60} h {m % 60} min"


def ceil_(x):
    return math.ceil(round(x, 6))


def rup(x):
    """'8.32, rounded up to 9' (or just '5' when it divides exactly)."""
    c = ceil_(x)
    return g(round(x, 3)) if abs(x - c) < 1e-9 else f"{g(round(x, 2))}, rounded up to {c}"


def round_half_up(x):
    return int(math.floor(x + 0.5))


NUM_RE = re.compile(r"\d+(?:\.\d+)?")
CONSTANTS = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "24", "60", "100", "1000"}   # list numbers, unit conversions


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.replace("*", ""))
    return set(NUM_RE.findall(text))


def with_time_parts(nums):
    """A 4-digit time such as 0615 also allows 06 and 15 (and the plain numbers 6 and 15)."""
    out = set(nums)
    for n in nums:
        if len(n) == 4 and n.isdigit():
            out |= {n[:2], n[2:], str(int(n[:2])), str(int(n[2:]))}
    return out


# ------------------------------------------------------------------ the 8 templates
# Each returns {name, domain, givens[], asks, steps[], results[], assumptions[]}. All arithmetic is done here.

def t_road(rng):
    D = rng.randrange(60, 421, 10)
    v = rng.choice([15, 20, 25, 30, 35, 40, 45])
    iv = rng.choice([2, 3])
    halt = rng.choice([15, 20, 30])
    start = rng.randrange(240, 721, 30)
    drive = round_half_up(D * 60 / v)
    halts = max(0, math.ceil(drive / (iv * 60)) - 1)
    total = drive + halts * halt
    arr = start + total
    nd = " (next day)" if arr >= 1440 else ""
    return {
        "name": "road_move", "domain": "land", "assumptions": [],
        "givens": [f"road distance {D} km", f"average speed {v} km/h",
                   f"a halt of {halt} minutes after every {iv} hours of driving (no halt on arrival)",
                   f"start time {hhmm(start)} hrs"],
        "asks": "the number of halts, the total time on the road and the time of arrival",
        "steps": [f"Driving time = {D} km ÷ {v} km/h = {drive} minutes ({hm(drive)})",
                  f"Number of halts = {halts} (one after each full {iv} hours of driving)",
                  f"Halt time = {halts} × {halt} min = {halts * halt} minutes",
                  f"Total time on the road = {drive} + {halts * halt} = {total} minutes ({hm(total)})",
                  f"Arrival = {hhmm(start)} hrs + {hm(total)} = {hhmm(arr)} hrs{nd}"],
        "results": [f"{halts} halts", f"{hm(total)}", f"{hhmm(arr)} hrs"],
    }


def t_column(rng):
    n = rng.randrange(20, 121, 5)
    sp = rng.choice([30, 40, 50, 60, 75, 100])
    v = rng.choice([15, 20, 25, 30, 40])
    length = n * sp
    km = length / 1000
    t_min = round(km / v * 60, 1)
    return {
        "name": "column_length", "domain": "land", "assumptions": [],
        "givens": [f"{n} vehicles in the column", f"each vehicle takes up {sp} metres of road including the gap",
                   f"column speed {v} km/h"],
        "asks": "the length of the column and the time the whole column takes to pass a given point",
        "steps": [f"Column length = {n} × {sp} m = {length} m ({g(km)} km)",
                  f"Time to pass a point = {g(km)} km ÷ {v} km/h × 60 = {g(t_min)} minutes"],
        "results": [f"{length} m", f"{g(t_min)} minutes"],
    }


def t_lift(rng):
    P = rng.randrange(200, 1501, 50)
    days = rng.choice([3, 5, 7, 10, 14])
    r = rng.choice([0.6, 0.8, 1.0, 1.2])
    w = rng.choice([5, 8, 10, 15])
    cap = rng.choice([3000, 4000, 5000, 7000, 10000])
    per = round(r + w, 1)
    total = round(P * days * per, 1)
    ratio = total / cap
    trucks = ceil_(ratio)
    return {
        "name": "supply_lift", "domain": "log", "assumptions": ["1 litre of water weighs 1 kg"],
        "givens": [f"{P} personnel", f"{days} days of supply to be carried",
                   f"ration {g(r)} kg per person per day", f"water {w} litres per person per day",
                   f"each truck carries {cap} kg"],
        "asks": "the total weight of rations and water, and the number of trucks needed",
        "steps": [f"Weight per person per day = {g(r)} + {w} = {g(per)} kg",
                  f"Total weight = {P} × {days} × {g(per)} = {g(total)} kg ({g(total / 1000)} tonnes)",
                  f"Trucks = {g(total)} ÷ {cap} = {rup(ratio)}"],
        "results": [f"{g(total)} kg", f"{trucks} trucks"],
    }


def t_fuel(rng):
    n = rng.randrange(10, 81, 5)
    d = rng.choice([80, 100, 120, 150, 200])
    c = rng.choice([25, 30, 35, 40, 45])
    days = rng.choice([2, 3, 4, 5])
    per_veh = d * c / 100
    fleet_day = n * per_veh
    total = fleet_day * days
    cans = ceil_(total / 20)
    return {
        "name": "fuel", "domain": "log", "assumptions": [],
        "givens": [f"{n} vehicles", f"{d} km per vehicle per day", f"fuel consumption {c} litres per 100 km",
                   f"{days} days", "fuel is carried in 20-litre cans"],
        "asks": "the fuel needed per day for the fleet, the fuel for the whole period and the number of cans",
        "steps": [f"Fuel per vehicle per day = {d} × {c} ÷ 100 = {g(per_veh)} litres",
                  f"Fleet per day = {n} × {g(per_veh)} = {g(fleet_day)} litres",
                  f"Whole period = {g(fleet_day)} × {days} = {g(total)} litres",
                  f"Cans = {g(total)} ÷ 20 = {rup(total / 20)}"],
        "results": [f"{g(fleet_day)} litres", f"{g(total)} litres", f"{cans} cans"],
    }


def co(n):
    return "company" if n == 1 else "companies"


def t_ratio(rng):
    D = rng.randrange(3, 13)
    rho = rng.choice([2, 3, 4])
    A = rng.randrange(max(4, rho * D - 6), rho * D + 9)
    R = rng.randrange(0, 4)
    committed = A - R
    req = rho * D
    short = max(0, req - committed)
    achieved = committed / D
    ok = short == 0
    return {
        "name": "force_ratio", "domain": "land", "assumptions": [],
        "givens": [f"the enemy is defending with {D} companies", f"{A} companies are available to the attacking force",
                   (f"a reserve of {R} {co(R)} is kept back" if R else "no reserve is kept back"),
                   f"the planning ratio is {rho}:1 attackers to defenders"],
        "asks": "the number of companies committed, the number required, any shortfall and the ratio achieved",
        "steps": [f"Companies committed = {A} - {R} = {committed}",
                  f"Companies required = {rho} × {D} = {req}",
                  (f"Shortfall = {req} - {committed} = {short} {co(short)}" if not ok
                   else f"No shortfall: {committed} committed against {req} required"),
                  f"Ratio achieved = {committed} ÷ {D} = {achieved:.2f}:1"],
        "results": [f"{committed} {co(committed)} committed", f"{req} {co(req)} required",
                    (f"shortfall of {short} {co(short)}" if not ok else "no shortfall"), f"{achieved:.2f}:1"],
    }


def t_timeline(rng):
    T = rng.choice([9, 18, 27, 36, 45, 54, 63, 72, 81, 90])
    levels = rng.choice([2, 3])
    a, b = T // 3, 2 * T // 3
    if levels == 2:
        return {
            "name": "one_third_rule", "domain": "land", "assumptions": [],
            "givens": [f"{T} hours between receipt of the order and H-hour",
                       "each headquarters keeps one-third of the time for its own planning and leaves two-thirds "
                       "for the level below", "two levels: brigade and battalion"],
            "asks": "the time the brigade and the battalions each have for planning",
            "steps": [f"Brigade planning = {T} ÷ 3 = {a} hours; left for battalions = {T} - {a} = {b} hours"],
            "results": [f"{a} hours for the brigade", f"{b} hours for the battalions"],
        }
    c, d = 2 * T // 9, 4 * T // 9
    return {
        "name": "one_third_rule", "domain": "land", "assumptions": [],
        "givens": [f"{T} hours between receipt of the order and H-hour",
                   "each headquarters keeps one-third of the time for its own planning and leaves two-thirds "
                   "for the level below", "three levels: brigade, battalion, company"],
        "asks": "the time each level has for planning and the time left for the companies",
        "steps": [f"Brigade planning = {T} ÷ 3 = {a} hours; left for battalions = {T} - {a} = {b} hours",
                  f"Battalion planning = {b} ÷ 3 = {c} hours; left for companies = {b} - {c} = {d} hours"],
        "results": [f"{a} hours for the brigade", f"{c} hours for the battalion", f"{d} hours for the companies"],
    }


def t_cap(rng):
    e = rng.choice([1, 1.5, 2, 2.5, 3, 4])
    r = rng.choice([2, 3, 4, 5, 6])
    k = rng.choice([1, 2, 3])
    s = rng.choice([60, 70, 75, 80, 85])
    per = ceil_((e + r) / e)
    need = k * per
    fleet = ceil_(need * 100 / s)
    return {
        "name": "cap_aircraft", "domain": "air", "assumptions": ["transit time and spare aircraft are ignored"],
        "givens": [f"each aircraft stays on station {g(e)} hours per sortie",
                   f"each aircraft needs {r} hours on the ground before it can fly again",
                   f"{k} aircraft must be on station at all times", f"serviceability {s} per cent"],
        "asks": "the number of aircraft needed to keep one aircraft on station, the number needed for the whole "
                "requirement, and the fleet size allowing for serviceability",
        "steps": [f"One aircraft cycle = {g(e)} + {r} = {g(e + r)} hours",
                  f"Aircraft needed to keep one on station = {g(e + r)} ÷ {g(e)} = {rup((e + r) / e)}",
                  f"Aircraft for {k} on station = {k} × {per} = {need}",
                  f"Fleet allowing for serviceability = {need} ÷ {g(s / 100)} = {rup(need * 100 / s)}"],
        "results": [f"{per} aircraft to keep one on station", f"{need} serviceable aircraft",
                    f"{fleet} aircraft in the fleet"],
    }


def t_ammo(rng):
    n = rng.choice([4, 6, 8, 12, 18])
    rate = rng.choice([2, 4, 6, 8, 10])
    dur = rng.choice([5, 10, 15, 20, 30])
    wt = rng.choice([10, 15, 25, 43])
    cap = rng.choice([4, 5, 6, 8])
    rounds = n * rate * dur
    kg = rounds * wt
    tonnes = kg / 1000
    trucks = ceil_(tonnes / cap)
    return {
        "name": "ammunition", "domain": "log", "assumptions": [],
        "givens": [f"{n} guns", f"rate of fire {rate} rounds per gun per minute", f"fire plan lasts {dur} minutes",
                   f"each round weighs {wt} kg including packing", f"each truck carries {cap} tonnes"],
        "asks": "the total rounds, their weight and the number of trucks to lift them",
        "steps": [f"Rounds = {n} × {rate} × {dur} = {rounds}",
                  f"Weight = {rounds} × {wt} = {kg} kg ({g(tonnes)} tonnes)",
                  f"Trucks = {g(tonnes)} ÷ {cap} = {rup(tonnes / cap)}"],
        "results": [f"{rounds} rounds", f"{kg} kg", f"{trucks} trucks"],
    }


TEMPLATES = [t_road, t_column, t_lift, t_fuel, t_ratio, t_timeline, t_cap, t_ammo]
SETTINGS = {
    "land": ["a brigade staff officer", "a battalion commander's staff officer", "a division operations staff officer",
             "a company commander asking his battalion headquarters"],
    "log": ["a logistics staff officer at a division headquarters", "an administrative officer of a brigade",
            "a battalion quartermaster asking the brigade staff"],
    "air": ["an air force squadron operations officer", "an air defence cell staff officer",
            "a wing operations officer"],
}
LAYOUTS = {
    "prose": "short paragraphs. State the answer first, then give the working in sentences. No headings and no "
             "bullet points.",
    "points": "one sentence stating the answer, then the working as a numbered list, one step per line, then one "
              "closing line if useful. No headings.",
    "headings": "short bold sub-headings (**Answer** and **Working**, plus **Assumptions** only when an assumption "
                "has to be stated), with the working as numbered points under **Working**.",
}
LAYOUT_ORDER = ["prose", "points", "headings"]


def make_specs(n, seed):
    rng = random.Random(seed)
    specs, seen, i = [], set(), 0
    while len(specs) < n and i < n * 20:
        spec = TEMPLATES[i % len(TEMPLATES)](rng)
        i += 1
        key = (spec["name"], tuple(spec["givens"]))
        if key in seen:
            continue
        seen.add(key)
        spec["setting"] = rng.choice(SETTINGS[spec["domain"]])
        spec["layout"] = LAYOUT_ORDER[len(specs) % 3]
        specs.append(spec)
    return specs


# ------------------------------------------------------------------ the checks (pure code)

def question_ok(q, spec):
    if not q or len(q) < 60:
        return "question too short"
    qn = numbers(q)
    need = with_time_parts(numbers(" ".join(spec["givens"])))
    allowed = need | with_time_parts(numbers(" ".join(spec["assumptions"])))
    given_core = numbers(" ".join(spec["givens"]))
    if given_core - qn:
        return f"given number missing from the question: {sorted(given_core - qn)}"
    if qn - allowed:
        return f"question has numbers that are not givens: {sorted(qn - allowed)}"
    return None


def answer_ok(a, spec):
    if not a or len(a.split()) < 35:
        return "answer too short"
    if re.search(r"verified calculation|excerpts?|the material|here is|here's", a, re.I):
        return "answer talks about the process"
    an = numbers(a)
    allowed = with_time_parts(numbers(" ".join(spec["givens"] + spec["steps"] + spec["results"]
                                              + spec["assumptions"]))) | CONSTANTS
    extra = an - allowed
    if extra:
        return f"number not in the calculation: {sorted(extra)}"
    for res in spec["results"]:
        miss = numbers(res) - an
        if miss:
            return f"result missing from the answer: {res}"
    return None


# ------------------------------------------------------------------ the LLM part

Q_SYSTEM = "You write realistic staff tasks for Indian Armed Forces officers. Return only the task text."
Q_PROMPT = """Write one staff task, as {setting} would put it, built on this calculation problem.

Facts to use (every number must appear exactly as given; write times as four digits followed by 'hrs', for example 0630 hrs):
{givens}

What has to be worked out: {asks}

Rules:
- 2 to 5 sentences with a short military context (formation, task, terrain) in your own words.
- Add NO other numbers: no unit numbers, no dates, no figures that are not in the facts above.
- Do not give any result or hint of the answer. Do not tell the reader to calculate step by step.
{retry}Return ONLY the task text."""

A_SYSTEM = ("You are an experienced Indian Armed Forces staff officer. You write precise, correct answers in "
            "military English with Indian/British spelling.")
A_PROMPT = """Task:
{question}

CALCULATION (computed by code; every number here is correct):
{steps}
Final results: {results}
Assumptions to state in one short line: {assumptions}

Write the answer to the task.
- Start with the answer: give the final figures in the first one or two sentences.
- Then show the working using the steps above, with the same numbers and the same rounding.
- The ONLY numbers you may write are these: {allowed}. Do not convert units (for example tonnes to kg, or hours to minutes) unless the calculation above does it, and do not add any other figure. Never round differently. Write times as four digits followed by 'hrs'.
- Do not refer to 'the calculation' or to any material; write as if you worked it out yourself.
- Layout: {layout}
{retry}Return ONLY the answer."""


def load_b13():
    spec = importlib.util.spec_from_file_location("b13", ROOT / "scripts" / "usaf" / "13_build_reasoning_sft.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def allowed_list(spec):
    nums = numbers(" ".join(spec["givens"] + spec["steps"] + spec["results"] + spec["assumptions"]))
    return ", ".join(sorted(nums, key=lambda x: (len(x), x)))


def build_one(spec, b13, retriever, system, rag_prompt):
    q, why_q = None, "no attempt"
    for temp in (0.7, 0.8, 0.9, 1.0):
        retry = f"A previous attempt was rejected: {why_q}. Fix exactly this.\n" if why_q != "no attempt" else ""
        raw = b13.chat(b13.QWEN_URL, b13.QWEN, Q_SYSTEM,
                       Q_PROMPT.format(setting=spec["setting"], givens="\n".join("- " + x for x in spec["givens"]),
                                       asks=spec["asks"], retry=retry), max_tokens=500, temperature=temp)
        cand = re.sub(r"^\s*(task|question)\s*:\s*", "", (raw or "").strip().strip('"'), flags=re.I)
        why_q = question_ok(cand, spec)
        if not why_q:
            q = cand
            break
    if not q:
        return {"ok": False, "why": "question: " + str(why_q), "spec": spec}
    a, why_a = None, "no attempt"
    for temp in (0.3, 0.5, 0.7, 0.8):
        retry = f"A previous attempt was rejected: {why_a}. Fix exactly this.\n" if why_a != "no attempt" else ""
        raw = b13.chat(b13.QWEN_URL, b13.QWEN, A_SYSTEM,
                       A_PROMPT.format(question=q, steps="\n".join("- " + s for s in spec["steps"]),
                                       results="; ".join(spec["results"]),
                                       assumptions="; ".join(spec["assumptions"]) or "none",
                                       layout=LAYOUTS[spec["layout"]], allowed=allowed_list(spec), retry=retry),
                       max_tokens=900, temperature=temp)
        why_a = answer_ok((raw or "").strip(), spec)
        if not why_a:
            a = raw.strip()
            break
    if not a:
        return {"ok": False, "why": "answer: " + str(why_a), "spec": spec, "question": q}
    user = rag_prompt(q, retriever.search(q, k=4))
    return {"ok": True, "spec": spec, "question": q, "answer": a,
            "record": {"id": b13.md5(q)[:12], "kind": "planning", "template": spec["name"], "layout": spec["layout"],
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": a}]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="examples to make")
    ap.add_argument("--sample", type=int, help="trial: make this many, write only the review file")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    b13 = load_b13()
    b13.need_server(b13.QWEN_URL)
    b13.CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    from evalcommon import fauji_system_prompt, hidden_md5s
    from rag import Retriever, rag_prompt
    print("Loading the search index ...")
    retriever = Retriever(exclude=hidden_md5s())
    system = fauji_system_prompt()

    n = args.sample or args.n
    specs = make_specs(n, args.seed)
    res = b13.run_parallel(lambda s: build_one(s, b13, retriever, system, rag_prompt), specs, args.workers,
                           "planning examples")
    ok = [r for r in res if r["ok"]]
    bad = [r for r in res if not r["ok"]]
    print(f"\n{len(ok)}/{len(res)} examples made; skipped {len(bad)}")
    print("Why skipped: " + (", ".join(f"{k} {v}" for k, v in Counter(r["why"][:45] for r in bad).most_common(6)) or "-"))
    print("By template: " + ", ".join(f"{k} {v}" for k, v in Counter(r["spec"]["name"] for r in ok).most_common()))
    print("By layout:   " + ", ".join(f"{k} {v}" for k, v in Counter(r["spec"]["layout"] for r in ok).most_common()))

    path = OUT / ("review_trial.md" if args.sample else "review.md")
    with path.open("w", encoding="utf-8") as f:
        f.write("# Planning examples - read these\n\nCheck: the task is realistic, the answer matches the computed "
                "steps, the layout is as named.\n")
        for i, r in enumerate(ok if args.sample else random.Random(5).sample(ok, min(15, len(ok))), 1):
            s = r["spec"]
            f.write(f"\n---\n\n## {i}. [{s['name']} / {s['layout']}]\n\n**Task:** {r['question']}\n\n"
                    f"**Computed steps:**\n" + "\n".join(f"- {x}" for x in s["steps"]) +
                    f"\n\n**Answer:**\n\n{r['answer']}\n")
        if bad:
            f.write("\n---\n\n# Skipped examples (why)\n" + "\n".join(f"- {r['spec']['name']}: {r['why']}" for r in bad[:15]))
    print(f"-> {path}")
    if args.sample:
        print("(trial: nothing else written)")
        return
    b13.write_jsonl(OUT / "planning.jsonl", [r["record"] for r in ok])
    print(f"-> {OUT / 'planning.jsonl'}  ({len(ok)} examples)")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))
    main()
