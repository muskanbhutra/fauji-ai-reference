"""
Side-by-side comparison server, v0 BASELINE edition (port 8000, used by index.html).

  left  "base"     : plain Qwen2.5-7B-Instruct, no search, no system prompt
  right "baseline" : the deployed v0 = same model + document search (top-4) + register prompt

Both columns share ONE loaded model (only the prompt differs), so this needs ~6-8 GB on one GPU.
Default is GPU 1 (A5000) so the A6000 stays free for the chatbot and the exam judge.

Stream: NDJSON lines {model: "base"|"baseline", chunk, done, truncated}; one extra line
{model: "baseline", sources: [...]} is sent first with the excerpts used.

    export $(cat ~/.config/fauji-ai/api_key | xargs)
    FAUJI_GPU=1 uvicorn inference_server_v3:app --host 127.0.0.1 --port 8000
"""
import json
import os
import queue
import threading

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from baseline_common import (VARIANT, API_KEY, BASE_MODEL, DEFAULT_MAX_NEW_TOKENS, K, build_rag_messages, load_model,
                             load_retriever, sources_payload, stream_generate)

DEVICE = int(os.environ.get("FAUJI_GPU", "1"))
MAX_TOKENS_CAP = 4000
# FAUJI_COMPARE=finetuned: left "base" = original Qwen (no search, no system prompt),
#                          right "baseline" = the fine-tuned model, fetched from the chatbot server (port 8001),
#                          so both use exactly the same search and prompts. Not set: the original plain-vs-search page.
# FAUJI_COMPARE=ft_vs_mistral: left "base" = the fine-tuned Qwen, fetched from the chatbot server (port 8001);
#                          right "baseline" = Mistral Small 3.2 with the same search excerpts and system prompt,
#                          fetched from a vLLM server (default port 8101). No model is loaded in this process.
COMPARE_MODE = os.environ.get("FAUJI_COMPARE", "plain")
CHATBOT_URL = os.environ.get("FAUJI_CHATBOT_URL", "http://127.0.0.1:8001/chat")
MISTRAL_URL = os.environ.get("FAUJI_MISTRAL_URL", "http://127.0.0.1:8101/v1/chat/completions")
MISTRAL_MODEL = os.environ.get("FAUJI_MISTRAL_MODEL", "mistralai/Mistral-Small-3.2-24B-Instruct-2506")

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class CompareRequest(BaseModel):
    prompt: str
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS


if COMPARE_MODE == "ft_vs_mistral":
    model = tokenizer = None
    print("Compare mode ft_vs_mistral: no model loaded here (fine-tuned Qwen via the chatbot server, Mistral via vLLM)")
else:
    print(f"Loading {BASE_MODEL} (no adapter) on GPU {DEVICE}")
    model, tokenizer = load_model(DEVICE)
retriever = load_retriever()
print(f"Search: top-{K} chunks. Compare mode: {COMPARE_MODE}. Both models loaded, server ready.")   # same ready line as before


def run_one(tag, messages, max_new, out_queue):
    for item in stream_generate(model, tokenizer, messages, DEVICE, max_new):
        if isinstance(item, tuple):
            final = {"model": tag, "chunk": "", "done": True, "truncated": item[0] == "__done__" and item[1]}
            if item[0] == "__error__":
                final["error"] = "generation failed, see server log"
                print(f"[{tag}] generation error: {item[1]}")
            out_queue.put(final)
            return
        out_queue.put({"model": tag, "chunk": item, "done": False})


def run_chatbot(tag, prompt, max_new, out_queue):
    """Stream the fine-tuned model's answer from the chatbot server and pass it on in this page's format."""
    import requests
    try:
        with requests.post(CHATBOT_URL, json={"messages": [{"role": "user", "content": prompt}],
                                              "max_new_tokens": max_new},
                           headers={"x-api-key": API_KEY}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if d.get("done"):
                    out_queue.put({"model": tag, "chunk": "", "done": True, "truncated": bool(d.get("truncated"))})
                    return
                if d.get("chunk"):
                    out_queue.put({"model": tag, "chunk": d["chunk"], "done": False})
        out_queue.put({"model": tag, "chunk": "", "done": True, "truncated": False})
    except Exception as e:
        print(f"[{tag}] chatbot server error: {e}")
        out_queue.put({"model": tag, "chunk": "", "done": True, "truncated": False,
                       "error": "fine-tuned chatbot server not reachable, see server log"})


def run_mistral(tag, messages, max_new, out_queue):
    """Stream Mistral Small's answer from the vLLM server (OpenAI-style API) and pass it on in this page's format."""
    import requests
    truncated = False
    try:
        with requests.post(MISTRAL_URL, json={"model": MISTRAL_MODEL, "messages": messages, "max_tokens": max_new,
                                              "temperature": 0, "stream": True}, stream=True, timeout=900) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                if not choices:
                    continue
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    out_queue.put({"model": tag, "chunk": piece, "done": False})
                if choices[0].get("finish_reason") == "length":
                    truncated = True
        out_queue.put({"model": tag, "chunk": "", "done": True, "truncated": truncated})
    except Exception as e:
        print(f"[{tag}] Mistral server error: {e}")
        out_queue.put({"model": tag, "chunk": "", "done": True, "truncated": False,
                       "error": "Mistral server not reachable, see server log"})


@app.post("/compare")
def compare(req: CompareRequest, x_api_key: str = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="empty prompt")
    max_new = max(1, min(req.max_new_tokens, MAX_TOKENS_CAP))

    base_msgs = [{"role": "user", "content": req.prompt}]
    rag_msgs, hits, _ = build_rag_messages([{"role": "user", "content": req.prompt}], retriever)

    out_queue = queue.Queue()
    out_queue.put({"model": "baseline", "sources": sources_payload(hits), "done": False})
    if COMPARE_MODE == "ft_vs_mistral":
        threading.Thread(target=run_chatbot, args=("base", req.prompt, max_new, out_queue), daemon=True).start()
        threading.Thread(target=run_mistral, args=("baseline", rag_msgs, max_new, out_queue), daemon=True).start()
    elif COMPARE_MODE == "finetuned":
        threading.Thread(target=run_one, args=("base", base_msgs, max_new, out_queue), daemon=True).start()
        threading.Thread(target=run_chatbot, args=("baseline", req.prompt, max_new, out_queue), daemon=True).start()
    else:
        for tag, msgs in (("base", base_msgs), ("baseline", rag_msgs)):
            threading.Thread(target=run_one, args=(tag, msgs, max_new, out_queue), daemon=True).start()

    def event_stream():
        finished = 0
        while finished < 2:
            item = out_queue.get()
            yield json.dumps(item) + "\n"
            if item.get("done"):
                finished += 1

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@app.get("/health")
def health():
    return {"status": "ok", "model": VARIANT, "k": K, "compare": COMPARE_MODE}
