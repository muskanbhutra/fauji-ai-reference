"""
MERGE THE TRAINING DATA (step 2e of the improvement plan).

Puts the three parts together so one training run learns from all of them:
    data/reasoning_sft/train_fmt.jsonl + val_fmt.jsonl     the reformatted reasoning answers   (step 2a)
    data/planning_sft/planning.jsonl                       planning and arithmetic examples    (step 2b)
    data/routing_sft/routing_train.jsonl                   one-word routing examples           (step 2c)
  ->  data/reasoning_sft/train_all.jsonl, val_all.jsonl    (the stage reasoning_fmt trains on these)

The new examples are split 98% train / 2% validation by their id, the same rule as the reasoning data.
Nothing is dropped. The report shows each part's share and the layout mix, with a warning if a share is outside
the planned range. The routing TEST set (data/eval/routing_test_v1.jsonl) is never read here.

    python scripts/usaf/16_merge_sft.py                 # reasoning + planning + routing
    python scripts/usaf/16_merge_sft.py --no-routing    # reasoning + planning only (routing is added in a later round)
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RS, PL, RT = ROOT / "data" / "reasoning_sft", ROOT / "data" / "planning_sft", ROOT / "data" / "routing_sft"


def read(path):
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the earlier step that makes it first.")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def layout(t):
    h = re.search(r"^\s*(\*\*[^*]+\*\*|#+ )", t, re.M)
    p = re.search(r"^\s*(\d+[.)]|[-*•]) ", t, re.M)
    return "headings" if h else ("points only" if p else "prose only")


def is_val(rec):
    return int(rec["id"][:4], 16) % 100 < 2


def main():
    train_old, val_old = read(RS / "train_fmt.jsonl"), read(RS / "val_fmt.jsonl")
    no_routing = "--no-routing" in sys.argv          # routing is trained in a later round, with all skills together
    planning = read(PL / "planning.jsonl")
    routing = [] if no_routing else read(RT / "routing_train.jsonl")
    new = planning + routing
    train = train_old + [r for r in new if not is_val(r)]
    val = val_old + [r for r in new if is_val(r)]
    ids = [r["id"] for r in train + val]
    dup = len(ids) - len(set(ids))
    random.Random(7).shuffle(train)
    with (RS / "train_all.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in train)
    with (RS / "val_all.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in val)

    total = len(train) + len(val)
    kinds = Counter(r["kind"] for r in train + val)
    lines = [f"train_all.jsonl {len(train)}, val_all.jsonl {len(val)}  (total {total}; duplicate ids: {dup})", "",
             "Share of the data by kind:"]
    for k, v in kinds.most_common():
        lines.append(f"  {k:<14} {v:>5}  {100 * v / total:5.1f}%")
    lay = Counter(layout(r["messages"][-1]["content"]) for r in train + val if r["kind"] != "routing")
    n_lay = sum(lay.values())
    lines += ["", "Answer layout (all examples except routing):"]
    lines += [f"  {k:<14} {v:>5}  {100 * v / n_lay:5.1f}%" for k, v in lay.most_common()]
    warn = []
    for kind, lo, hi in (("planning", 3, 8), ("notcovered", 5, 12)) + (() if no_routing else (("routing", 2, 6),)):
        share = 100 * kinds.get(kind, 0) / total
        if not lo <= share <= hi:
            warn.append(f"{kind} is {share:.1f}% (planned {lo}-{hi}%)")
    if max(v / n_lay for v in lay.values()) > 0.55:
        warn.append("one answer layout is above 55%")
    if dup:
        warn.append("duplicate ids found")
    lines += ["", "CHECK: " + ("; ".join(warn) if warn else "all shares are inside the planned ranges")]
    (RS / "merge_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
