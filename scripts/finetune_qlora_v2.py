"""
QLoRA fine-tuning of Qwen2.5-7B-Instruct for fauji.ai, in two stages.

  Stage 1 - continued pretraining ("reading"): every chunk of data/pretrain_all.jsonl,
            loss on every token.
      CUDA_VISIBLE_DEVICES=0 python scripts/finetune_qlora_v2.py --stage pretrain

  Stage 2 - SFT ("practising answers"): the conversations in data/usaf/sft.jsonl, in the
            same chat format and with the same system prompt as server/chatbot_server_v2.py,
            loss only on the assistant's answer. Continues from the Stage 1 adapter.
      CUDA_VISIBLE_DEVICES=0 python scripts/finetune_qlora_v2.py --stage sft

Output:
  output/stage1_pretrain/final                 adapter after Stage 1 (Stage 2 starts from it)
  output/stage2_sft/checkpoint-<step>          one adapter per SFT epoch -> run the exam on each
  output/stage2_sft/final                      adapter after the last epoch

  Open-book SFT v2 (search excerpts in every example; starts from the plain base model):
      CUDA_VISIBLE_DEVICES=0 python scripts/finetune_qlora_v2.py --stage sft_v2_pilot   # data/sft_v2/sft_v2_pilot.jsonl
      CUDA_VISIBLE_DEVICES=0 python scripts/finetune_qlora_v2.py --stage sft_v2         # full run, 1 epoch
  Reasoning fine-tune (data/reasoning_sft/ from scripts/usaf/13_build_reasoning_sft.py; rank 64, lr 1e-4, 2 epochs):
      CUDA_VISIBLE_DEVICES=0 python scripts/finetune_qlora_v2.py --stage reasoning
  -> output/sft_v2_pilot/final, output/sft_v2/checkpoint-<step> (every half epoch) and output/sft_v2/final
Validation loss is printed after every epoch (data/pretrain_all_val.jsonl, data/usaf/sft_val.jsonl).

LoRA settings and learning rate default to the earlier run (r=16, alpha=32, lr 2e-4; --lora-r 64 for rank 64,
--run-name ft1_r64 to keep runs in separate folders;
batch 4 x 4 accumulation, max length 1024).
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_LEN = 1024

STAGES = {
    "pretrain": {"train": ROOT / "data" / "pretrain_all.jsonl", "val": ROOT / "data" / "pretrain_all_val.jsonl",
                 "out": ROOT / "output" / "stage1_pretrain", "epochs": 1},
    "sft": {"train": ROOT / "data" / "usaf" / "sft.jsonl", "val": ROOT / "data" / "usaf" / "sft_val.jsonl",
            "out": ROOT / "output" / "stage2_sft", "epochs": 3},
    # open-book SFT v2 (search excerpts in every example -> long inputs): starts from the plain base model,
    # 1 example per step x 16 accumulation (same effective batch of 16), examples longer than max_len are skipped.
    "sft_v2_pilot": {"train": ROOT / "data" / "sft_v2" / "sft_v2_pilot.jsonl",
                     "val": ROOT / "data" / "sft_v2" / "sft_v2_pilot_val.jsonl", "out": ROOT / "output" / "sft_v2_pilot",
                     "epochs": 1, "max_len": 4608, "batch": 1, "accum": 16, "init": "none", "skip_cut": True},
    "sft_v2": {"train": ROOT / "data" / "sft_v2" / "sft_v2.jsonl", "val": ROOT / "data" / "sft_v2" / "sft_v2_val.jsonl",
               "out": ROOT / "output" / "sft_v2", "epochs": 1, "max_len": 4608, "batch": 1, "accum": 16,
               "init": "none", "skip_cut": True, "half_epoch_ckpt": True},
    # reasoning fine-tune (data from scripts/usaf/13_build_reasoning_sft.py): plain base model, rank 64, lr 1e-4,
    # 2 epochs -> output/reasoning/checkpoint-<step> after each epoch (run the exam on both) and output/reasoning/final
    "reasoning": {"train": ROOT / "data" / "reasoning_sft" / "train.jsonl",
                  "val": ROOT / "data" / "reasoning_sft" / "val.jsonl", "out": ROOT / "output" / "reasoning",
                  "epochs": 2, "max_len": 4608, "batch": 1, "accum": 16, "init": "none", "skip_cut": True,
                  "lora_r": 64, "lr": 1e-4},
    # same reasoning examples with answers reformatted (points, sub-headings), continued from the pretrained
    # checkpoint output/cpt_r64/final; 1 epoch (epoch 1 was better than epoch 2 in the first reasoning run)
    "reasoning_fmt": {"train": ROOT / "data" / "reasoning_sft" / "train_all.jsonl",
                      "val": ROOT / "data" / "reasoning_sft" / "val_all.jsonl", "out": ROOT / "output" / "reasoning_fmt",
                      "epochs": 1, "max_len": 4608, "batch": 1, "accum": 16, "init": "output/cpt_r64/final",
                      "skip_cut": True, "lora_r": 64, "lr": 1e-4},
}
SKIP_CUT = False


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode_pretrain(rec, tok):
    """Plain text chunk (header line + text) + end-of-text token; loss on every token."""
    ids = tok(rec["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    cut = len(ids) > MAX_LEN
    ids = ids[:MAX_LEN]
    return ids, list(ids), cut


def encode_sft(rec, tok):
    """Chat template exactly as the server uses it; loss only on the final assistant answer."""
    msgs = rec["messages"]
    if msgs[-1]["role"] != "assistant":
        return None, None, False
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    if not full.startswith(prompt):
        raise SystemExit("Chat template problem: the prompt is not a prefix of the full conversation.")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    cut = len(p_ids) + len(a_ids) > MAX_LEN
    if cut and SKIP_CUT:                           # never train on an answer with its end cut off
        return None, None, cut
    if all(l == -100 for l in labels):            # question alone fills the window: nothing to learn
        return None, None, cut
    return ids, labels, cut


def hidden_md5s():
    """md5s of the hold-out chunks (exam_v1 and the manual-set passages come from these)."""
    p = ROOT / "data" / "eval" / "holdout_chunks.txt"
    if not p.exists():
        return set()
    return {l.split("\t")[0] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def build_dataset(path, stage, tok):
    enc = encode_pretrain if stage == "pretrain" else encode_sft
    ids_l, lab_l, cut, skipped = [], [], 0, 0
    hidden = hidden_md5s() if stage == "pretrain" else set()
    n_hidden = 0
    for rec in read_jsonl(path):
        if hidden and hashlib.md5(rec["text"].encode()).hexdigest() in hidden:
            n_hidden += 1              # hold-out passages are never trained on, so the exams stay fair
            continue
        ids, labels, was_cut = enc(rec, tok)
        cut += was_cut
        if ids is None:
            skipped += 1
            continue
        ids_l.append(ids)
        lab_l.append(labels)
    print(f"  {path.relative_to(ROOT)}: {len(ids_l)} examples, {cut} cut at {MAX_LEN} tokens, {skipped} skipped"
          + (f", {n_hidden} hold-out passages left out" if hidden else ""))
    return Dataset.from_dict({"input_ids": ids_l, "labels": lab_l})


def collate(pad_id):
    """Pad each batch only to its own longest example (much faster than padding everything to 1024)."""
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--epochs", type=float, help="default: 1 for pretrain, 3 for sft")
    ap.add_argument("--init-adapter", help="adapter to continue from (sft default: output/stage1_pretrain/final; "
                                           "pass 'none' to start SFT from the plain base model)")
    ap.add_argument("--max-examples", type=int, help="only for a quick smoke test")
    ap.add_argument("--lora-r", type=int, help="LoRA rank (alpha = 2 x rank). Default: 64 for reasoning, else 16")
    ap.add_argument("--lr", type=float, help="learning rate. Default: 1e-4 for reasoning, else 2e-4")
    ap.add_argument("--run-name", help="output folder name under output/ (default: the stage name), e.g. ft1_r64")
    args = ap.parse_args()
    cfg = STAGES[args.stage]
    global MAX_LEN, SKIP_CUT
    MAX_LEN = cfg.get("max_len", MAX_LEN)
    SKIP_CUT = cfg.get("skip_cut", False)
    batch, accum = cfg.get("batch", 4), cfg.get("accum", 4)
    epochs = args.epochs or cfg["epochs"]
    args.lora_r = args.lora_r or cfg.get("lora_r", 16)
    lr = args.lr or cfg.get("lr", 2e-4)
    if args.run_name:
        cfg = {**cfg, "out": ROOT / "output" / args.run_name}
    print(f"LoRA rank {args.lora_r} (alpha {2 * args.lora_r}), learning rate {lr} -> {cfg['out']}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("Building datasets")
    train = build_dataset(cfg["train"], args.stage, tok)
    val = build_dataset(cfg["val"], args.stage, tok) if cfg["val"].exists() else None
    if args.max_examples:
        train = train.select(range(min(args.max_examples, len(train))))
        val = val.select(range(min(max(args.max_examples // 10, 10), len(val)))) if val else None

    print(f"Loading {BASE_MODEL} in 4-bit")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0},
                                                 torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    init = args.init_adapter or cfg.get("init")
    if init is None and args.stage == "sft":
        init = str(STAGES["pretrain"]["out"] / "final")
    if init and init != "none":
        p = Path(init) if Path(init).is_absolute() else ROOT / init
        if not (p / "adapter_config.json").exists():
            raise SystemExit(f"No adapter at {p}. Run --stage pretrain first, or pass --init-adapter none.")
        print(f"Continuing from adapter {p}")
        model = PeftModel.from_pretrained(model, str(p), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    steps_per_epoch = max(1, len(train) // (batch * accum))
    kw = dict(output_dir=str(cfg["out"]), per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
              gradient_accumulation_steps=accum, num_train_epochs=epochs, learning_rate=lr,
              lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * epochs * steps_per_epoch)),
              bf16=True, logging_steps=10,
              save_strategy="epoch", gradient_checkpointing=True, optim="paged_adamw_8bit",
              remove_unused_columns=False, report_to=[])
    eval_key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters \
        else "evaluation_strategy"
    kw[eval_key] = "epoch" if val is not None else "no"
    if cfg.get("half_epoch_ckpt"):                 # long single-epoch run: checkpoint + val loss every half epoch
        kw.update(save_strategy="steps", save_steps=max(1, steps_per_epoch // 2))
        if val is not None:
            kw.update({eval_key: "steps", "eval_steps": max(1, steps_per_epoch // 2)})
    print(f"  {steps_per_epoch} steps per epoch (batch {batch} x {accum} accumulation), max length {MAX_LEN}")
    allowed = inspect.signature(TrainingArguments).parameters
    unknown = [k for k in kw if k not in allowed]
    if unknown:
        print(f"  (this transformers version has no {unknown}; skipping them)")
        kw = {k: v for k, v in kw.items() if k in allowed}
    trainer = Trainer(model=model, args=TrainingArguments(**kw), train_dataset=train, eval_dataset=val,
                      data_collator=collate(tok.pad_token_id))
    trainer.train()

    final = cfg["out"] / "final"
    model.save_pretrained(str(final))
    tok.save_pretrained(str(final))
    print("\nValidation loss:")
    for h in trainer.state.log_history:
        if "eval_loss" in h:
            print(f"  epoch {h['epoch']:.1f}: eval_loss {h['eval_loss']:.4f}  (step {h['step']})")
    print(f"\nDone. Adapter -> {final}")
    if args.stage != "pretrain":
        print(f"Checkpoints (run the exam on each): {sorted(p.name for p in cfg['out'].glob('checkpoint-*'))}")


if __name__ == "__main__":
    main()
