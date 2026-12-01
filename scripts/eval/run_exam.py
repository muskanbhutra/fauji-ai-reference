"""
Let one model answer a whole exam.

Loads the model exactly like server/chatbot_server_v2.py (Qwen2.5-7B-Instruct in
4-bit NF4, plus a LoRA adapter if given), uses the same system prompt and greedy
decoding, and answers every item of the exam file.

    python scripts/eval/run_exam.py --name base                                   # base model, no adapter
    python scripts/eval/run_exam.py --name base_rag --rag                          # with search: top-4 chunks + question
    python scripts/eval/run_exam.py --name base_rag_style --rag --style-prompt     # + register instruction in system prompt
    python scripts/eval/run_exam.py --name sft_v2_pilot --rag --adapter output/sft_v2_pilot/final
    # reasoning exam (separate folders: answers_exam_reasoning_v1/ ...):
    python scripts/eval/run_exam.py --name base_rag --rag --exam data/eval/exam_reasoning_v1.jsonl
    python scripts/eval/run_exam.py --name base_src --oracle --exam data/eval/exam_reasoning_v1.jsonl

-> data/eval/answers/<name>.jsonl for exam_v1, data/eval/answers_<exam>/<name>.jsonl for other exams
   (resumes if interrupted). Needs the GPU: stop the vLLM server first. Score with score_exam.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evalcommon import EVAL, REGISTER_NOTE, ROOT, exam_dirs, fauji_system_prompt, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for this model, e.g. base, sft_ep1")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", help="LoRA adapter / checkpoint folder (omit for the base model)")
    ap.add_argument("--exam", default=str(EVAL / "exam_v1.jsonl"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=700)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--rag", action="store_true", help="look up the top-k document chunks and give them with the question")
    ap.add_argument("--k", type=int, default=4, help="number of chunks for --rag")
    ap.add_argument("--oracle", action="store_true", help="give the item's own source passage instead of searching "
                                                           "(reasoning exam only: tests reasoning without search)")
    ap.add_argument("--style-prompt", action="store_true", help="add the register instruction to the system prompt")
    ap.add_argument("--no-system", action="store_true", help="no system prompt at all: the original Qwen as it is "
                                                              "(same as the left column of the comparison page)")
    args = ap.parse_args()
    if (args.rag or args.oracle) and args.batch == 8:
        args.batch = 4                                # prompts are ~4x longer with excerpts

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    exam = read_jsonl(args.exam)
    answers_dir, _, _ = exam_dirs(args.exam)
    out = answers_dir / f"{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [e for e in exam if e["id"] not in done]
    print(f"{len(exam)} exam items, {len(done)} already answered, {len(todo)} to go -> {out}")
    if not todo:
        return
    if args.oracle and not all(e.get("context") for e in todo):
        raise SystemExit("--oracle needs exam items with a 'context' field (the reasoning exam has it).")

    adapter = Path(args.adapter) if args.adapter else None
    if adapter and not adapter.is_absolute():
        adapter = ROOT / adapter
    tok_src = str(adapter) if adapter and (adapter / "tokenizer_config.json").exists() else args.base_model
    tok = AutoTokenizer.from_pretrained(tok_src)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb,
                                                 device_map={"": args.gpu}, torch_dtype=torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    system = fauji_system_prompt() + (REGISTER_NOTE if args.style_prompt else "")
    hits = {}
    if args.rag or args.oracle:
        from rag import Retriever, rag_prompt
        if args.oracle:
            hits = {e["id"]: [{"doc_id": e.get("doc_id", ""), "text": e["context"]}] for e in todo}
        else:
            retriever = Retriever()
            hits = {e["id"]: retriever.search(e["question"], args.k) for e in todo}

    def user_msg(e):
        return rag_prompt(e["question"], hits[e["id"]]) if hits else e["question"]

    with out.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch):
            batch = todo[i:i + args.batch]
            sysmsg = [] if args.no_system else [{"role": "system", "content": system}]
            texts = [tok.apply_chat_template(sysmsg + [{"role": "user", "content": user_msg(e)}],
                                             tokenize=False, add_generation_prompt=True) for e in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(f"cuda:{args.gpu}")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for e, ids in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                ans = tok.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps({"id": e["id"], "type": e["type"], "model": args.name,
                                    "adapter": str(args.adapter or ""), "answer": ans,
                                    "retrieved": [h["doc_id"] for h in hits.get(e["id"], [])]},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(i + args.batch, len(todo))}/{len(todo)}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
