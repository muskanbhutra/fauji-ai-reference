"""
Loads the base model on GPU 1 (the A5000) and the fine-tuned model on GPU 0
(the A6000), runs the fixed test prompt set against both, and writes a
side-by-side comparison file for your thesis writeup.

Run with:
    python scripts/compare_outputs.py
(no CUDA_VISIBLE_DEVICES needed, this script assigns devices explicitly)
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT / "output" / "iaf-nato-qlora" / "adapter"
PROMPTS_FILE = ROOT / "data" / "test_prompts.json"
OUT_FILE = ROOT / "output" / "comparison_results.json"

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

BASE_DEVICE = 1     # A5000, 24 GB
FT_DEVICE = 0        # A6000, 48 GB, same card training happened on


def make_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_base(device_index):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=make_bnb_config(),
        device_map={"": device_index},
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return model, tokenizer


def load_finetuned(device_index):
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=make_bnb_config(),
        device_map={"": device_index},
        torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, device_index, max_new_tokens=200):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(f"cuda:{device_index}")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main():
    if not ADAPTER_DIR.exists():
        raise RuntimeError(
            f"No adapter found at {ADAPTER_DIR}. Run finetune_qlora.py first."
        )

    prompts = json.loads(PROMPTS_FILE.read_text())

    print("Loading base model on GPU", BASE_DEVICE)
    base_model, base_tok = load_base(BASE_DEVICE)

    print("Loading fine-tuned model on GPU", FT_DEVICE)
    ft_model, ft_tok = load_finetuned(FT_DEVICE)

    results = []
    for item in prompts:
        print(f"\n=== {item['id']} ===")
        print("Prompt:", item["prompt"])

        base_out = generate(base_model, base_tok, item["prompt"], BASE_DEVICE)
        ft_out = generate(ft_model, ft_tok, item["prompt"], FT_DEVICE)

        print("\n--- base model ---")
        print(base_out)
        print("\n--- fine-tuned model ---")
        print(ft_out)

        results.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "base_output": base_out,
            "finetuned_output": ft_out,
        })

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved full comparison to {OUT_FILE}")


if __name__ == "__main__":
    main()
