"""
Shared pieces for the v0 BASELINE servers (chatbot_server_v3.py, inference_server_v3.py):

    base Qwen2.5-7B-Instruct (4-bit NF4, no adapter)
  + BM25 search over the document library (scripts/eval/rag.py, top-4 chunks)
  + (optional) register instruction in the system prompt (REGISTER_NOTE, FAUJI_STYLE_PROMPT=1)

Everything here is imported from the exam code, so the server answers exactly the way
run_exam.py --rag (or --rag --style-prompt) was scored:
  - system prompt = fauji_system_prompt() [+ REGISTER_NOTE]  (source of truth: FAUJI_SYSTEM_PROMPT
                                                             in chatbot_server_v2.py)
  - user message  = rag_prompt(question, top-4 hits)
  - greedy decoding, same 4-bit model load
If you change the prompt or k, re-run the exam with the same settings before deploying.

No internet needed at runtime once the model weights are in the HF cache.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from evalcommon import REGISTER_NOTE, fauji_system_prompt  # noqa: E402
from rag import Retriever, rag_prompt, tokens  # noqa: E402

BASE_MODEL = os.environ.get("FAUJI_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
K = int(os.environ.get("FAUJI_RAG_K", "4"))          # same as run_exam.py default
DEFAULT_MAX_NEW_TOKENS = 1200
SNIPPET_CHARS = 400                                   # how much of each source the UI shows

PLAIN_SYSTEM_PROMPT = fauji_system_prompt()           # what the exam used without --style-prompt
# FAUJI_MODEL_NAME (e.g. "Mistral Small 3.2"): replaces "Qwen" in the identity sentence of the prompt. Not set -> unchanged
# (the fine-tuned Qwen was trained with "built on Qwen", so chatbot_server_v2.py stays as it is).
MODEL_NAME = os.environ.get("FAUJI_MODEL_NAME", "").strip()
if MODEL_NAME:
    PLAIN_SYSTEM_PROMPT = PLAIN_SYSTEM_PROMPT.replace("built on Qwen", "built on " + MODEL_NAME)
# v0 = base_rag (no register note): base_rag_style scored lower on facts, format and no-made-up
# and lost the blind style comparison (47.7% of decided items). Set FAUJI_STYLE_PROMPT=1 to switch it on.
USE_STYLE_PROMPT = os.environ.get("FAUJI_STYLE_PROMPT", "0") == "1"
SYSTEM_PROMPT = PLAIN_SYSTEM_PROMPT + (REGISTER_NOTE if USE_STYLE_PROMPT else "")
VARIANT = "v0_base_rag_style" if USE_STYLE_PROMPT else "v0_base_rag"
# Fine-tuned LoRA adapter (optional): FAUJI_ADAPTER=output/reasoning/checkpoint-495 loads it on top of the base model.
# Not set -> plain base model, exactly as before. The adapter was trained with the same system prompt and rag_prompt.
ADAPTER = os.environ.get("FAUJI_ADAPTER", "").strip()
# FAUJI_FORMAT=1: the chatbot server adds this layout instruction at the end of the question (server only; the exams
# and the training data are unchanged). Stop-gap until the training answers are reformatted.
FORMAT_NOTE = ("\n\nLayout: if the answer covers several aspects, use short bold sub-headings. Put lists of items, "
               "factors, steps, roles, risks or measures as numbered or bulleted points, one line each with a brief "
               "explanation. Keep explanations of why as short paragraphs. For staff products (brief, appreciation, "
               "order, FRAGO, SITREP) use their standard headings and numbered paragraphs. Start with the direct "
               "answer in one or two sentences.") if os.environ.get("FAUJI_FORMAT", "0") == "1" else ""
if ADAPTER:
    VARIANT = os.environ.get("FAUJI_VARIANT", "ft_" + Path(ADAPTER).name) + "_rag"

API_KEY = os.environ.get("FAUJI_LLM_API_KEY")
if not API_KEY:
    raise RuntimeError("Set FAUJI_LLM_API_KEY before starting this server.")


# ---------------------------------------------------------------- model + search

def load_model(device_index: int):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb,
                                                 device_map={"": device_index}, torch_dtype=torch.bfloat16)
    if ADAPTER:
        from peft import PeftModel
        p = Path(ADAPTER) if Path(ADAPTER).is_absolute() else ROOT / ADAPTER
        if not (p / "adapter_config.json").exists():
            raise RuntimeError(f"FAUJI_ADAPTER={ADAPTER}: no adapter_config.json in {p}")
        model = PeftModel.from_pretrained(model, str(p))
        print(f"Loaded fine-tuned adapter {p} (variant {VARIANT})")
    model.eval()
    return model, tok


def load_retriever() -> Retriever:
    return Retriever()      # indexes data/pretrain_all.jsonl + _val (the whole library)


# ---------------------------------------------------------------- prompt building

def retrieval_query(user_msgs: list[str]) -> str:
    """Search with the latest question. A short follow-up ("explain point 2", "and the IAF view?")
    has too few keywords on its own, so the previous question is added to the search."""
    last = user_msgs[-1]
    if len(user_msgs) > 1 and len(tokens(last)) < 6:
        return user_msgs[-2] + " " + last
    return last


def build_rag_messages(history: list[dict], retriever: Retriever, system_prompt: str = SYSTEM_PROMPT):
    """history: [{role, content}, ...] ending with a user turn.
    Only the LAST user turn gets the excerpts (exactly like the exam); earlier turns stay plain
    so the context does not fill up with old excerpts."""
    if not history or history[-1]["role"] != "user":
        raise ValueError("conversation must end with a user message")
    user_msgs = [m["content"] for m in history if m["role"] == "user"]
    query = retrieval_query(user_msgs)
    hits = retriever.search(query, K)
    msgs = [{"role": "system", "content": system_prompt}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in history[:-1]]
    msgs.append({"role": "user", "content": rag_prompt(history[-1]["content"], hits) + FORMAT_NOTE})
    return msgs, hits, query


def sources_payload(hits: list[dict]) -> list[dict]:
    return [{"n": i, "doc_id": h.get("doc_id", ""), "score": h.get("score"),
             "snippet": h["text"][:SNIPPET_CHARS]} for i, h in enumerate(hits, 1)]


# ---------------------------------------------------------------- generation

def stream_generate(model, tok, messages: list[dict], device_index: int, max_new_tokens: int):
    """Yields text chunks as they are generated; the final item is ("__done__", truncated)."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(f"cuda:{device_index}")
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    result = {}

    def run():
        try:
            with torch.no_grad():
                result["ids"] = model.generate(**inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                                               do_sample=False, pad_token_id=tok.pad_token_id)
        except Exception as e:          # make sure the streamer ends even if generation fails
            result["error"] = repr(e)
            streamer.end()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    for chunk in streamer:
        yield chunk
    th.join()
    if "error" in result:
        yield ("__error__", result["error"])
        return
    gen = result["ids"][0][inputs["input_ids"].shape[1]:]
    truncated = len(gen) > 0 and gen[-1].item() != tok.eos_token_id
    yield ("__done__", truncated)


# ---------------------------------------------------------------- logging

_log_lock = threading.Lock()


def log_jsonl(path: Path, record: dict):
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
