"""
STEP 7 - Validate the training files before you spend GPU time on them.

Checks data/usaf/pretrain*.jsonl and sft*.jsonl for:
  - lines that are not valid JSON, or miss required keys
  - SFT messages not in system -> user -> assistant order, or empty
  - examples longer than --max-len tokens (these get TRUNCATED in training;
    for SFT that can cut off the answer, the part the model learns from)
  - exact duplicates
  - the mix: chunks/pairs and tokens per publication type and per task
  - overlap: SFT instructions that also appear in the val file

SFT length is measured with the Qwen chat template (exactly what training
will see) when transformers is installed.

Run:
    python scripts/usaf/07_validate.py
    python scripts/usaf/07_validate.py --max-len 1024 --no-tokenizer
Exit code is 1 if a hard error (bad JSON / missing keys) is found.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from common import USAF


def load_tok(name):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:
        print(f"[tokenizer] not available ({e}); using approximate lengths")
        return None


def n_tokens_text(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"]) if tok else int(len(s.split()) * 1.4)


def n_tokens_msgs(tok, msgs):
    if tok:
        return len(tok.apply_chat_template(msgs, tokenize=True))
    return int(sum(len(m["content"].split()) for m in msgs) * 1.4) + 12


def check(path, kind, tok, max_len):
    errors, lens, dup, seen, mix = [], [], 0, set(), Counter()
    tok_by = Counter()
    for ln, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {ln}: bad JSON ({e})")
            continue
        if kind == "pretrain":
            if not isinstance(r.get("text"), str) or not r["text"].strip():
                errors.append(f"line {ln}: missing/empty 'text'")
                continue
            key = r["text"]
            n = n_tokens_text(tok, r["text"])
            label = r.get("prefix", "?")
        else:
            m = r.get("messages")
            roles = [x.get("role") for x in m] if isinstance(m, list) else []
            if roles != ["system", "user", "assistant"] or any(not x.get("content", "").strip() for x in m):
                errors.append(f"line {ln}: messages must be system,user,assistant and non-empty (got {roles})")
                continue
            key = m[1]["content"] + "\x00" + m[2]["content"]
            n = n_tokens_msgs(tok, m)
            label = f"{r.get('origin', '?')}/{r.get('task', '?')}"
        if key in seen:
            dup += 1
        seen.add(key)
        lens.append(n)
        mix[label] += 1
        tok_by[label] += n
    return errors, lens, dup, mix, tok_by, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no-tokenizer", action="store_true")
    args = ap.parse_args()
    tok = None if args.no_tokenizer else load_tok(args.tokenizer)

    hard = False
    keys = {}
    for name, kind in [("pretrain.jsonl", "pretrain"), ("pretrain_val.jsonl", "pretrain"),
                       ("sft.jsonl", "sft"), ("sft_val.jsonl", "sft")]:
        p = USAF / name
        if not p.exists():
            print(f"\n== {name}: not found")
            continue
        errors, lens, dup, mix, tok_by, seen = check(p, kind, tok, args.max_len)
        keys[name] = seen
        over = sum(1 for x in lens if x > args.max_len)
        print(f"\n== {name}  ({len(lens)} records, {sum(lens):,} tokens"
              f"{'' if tok else ' approx'})")
        if lens:
            s = sorted(lens)
            print(f"   length  min {s[0]}  median {s[len(s)//2]}  p95 {s[int(len(s)*.95)]}  max {s[-1]}")
        print(f"   over {args.max_len} tokens: {over}   exact duplicates: {dup}   errors: {len(errors)}")
        for e in errors[:10]:
            print("   ERROR", e)
        hard |= bool(errors)
        print(f"   {'group':<32}{'records':>9}{'tokens':>12}")
        for k, v in mix.most_common(25):
            print(f"   {k:<32}{v:>9}{tok_by[k]:>12,}")

    for a, b in [("pretrain.jsonl", "pretrain_val.jsonl"), ("sft.jsonl", "sft_val.jsonl")]:
        if a in keys and b in keys:
            ov = len(keys[a] & keys[b])
            print(f"\n{a} vs {b}: {ov} identical records in both" + ("  <-- fix" if ov else ""))

    print("\nRESULT:", "HARD ERRORS - fix before training" if hard else "OK")
    raise SystemExit(1 if hard else 0)


if __name__ == "__main__":
    main()
