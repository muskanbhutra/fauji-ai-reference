"""
fauji.ai chatbot, v0 BASELINE: base Qwen2.5-7B-Instruct + document search + register prompt.
(chatbot_server_v2.py served the old fine-tuned adapter; keep it, it is also where
FAUJI_SYSTEM_PROMPT lives - the exam and this server both read the prompt from there.)

Endpoints (same as v2, so chatbot.html keeps working):
  POST /chat      streams the reply as NDJSON lines {turn_id, chunk, done, ...}
                  the FIRST line also carries "sources": the excerpts the answer was based on
  POST /feedback  logs an up/down vote (+ optional comment) to data/chatbot_feedback.jsonl
  GET  /health
  POST /upload    attach a PDF / DOCX / TXT to a session (doc_upload.py); /chat then takes session_id + doc_ids
  DELETE /upload/{doc_id}   remove an attached file
  POST /skills/patrol_planning/run   run the patrol-planning solver (skills_api.py)
  POST /skills/route                 which skill (if any) a message needs (skills_api.py)
  /chat also takes an optional "plan_context" (text description of a patrol plan made in the side panel);
  the question is then answered from that plan (plan_chat.py)
  /chat also takes an optional "aircraft_ids" (aircraft attached from the aircraft library in the side panel);
  the question is then answered from those aircraft's library data (aircraft_chat.py)

Every answered turn is logged to data/chatbot_log.jsonl (question, search query, retrieved
chunks, answer) - real questions for the next exam and training data.
EXCEPTION: a turn that used an uploaded document or an attached patrol plan is logged WITHOUT question and
answer text, and its feedback vote is stored without the conversation, so the user's data never reaches the logs.

    export $(cat ~/.config/fauji-ai/api_key | xargs)
    FAUJI_GPU=0 uvicorn chatbot_server_v3:app --host 127.0.0.1 --port 8001

FAUJI_BACKEND=vllm: no model is loaded here; answers (and the skill routing) come from a vLLM server
(default Mistral Small 3.2 on port 8101, see vllm_backend.py). Search, prompts, upload, plan and skills are unchanged.
"""
import json
import os
import uuid
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import auth
from baseline_common import (VARIANT, API_KEY, BASE_MODEL, DEFAULT_MAX_NEW_TOKENS, FORMAT_NOTE, K, ROOT,
                             SYSTEM_PROMPT, build_rag_messages, load_model, load_retriever, log_jsonl,
                             retrieval_query, sources_payload, stream_generate)
from doc_upload import UploadError, build_doc_rag_messages, make_router
from plan_chat import PlanError, build_plan_rag_messages
from aircraft_chat import AircraftChatError, build_aircraft_rag_messages
from skills_api import make_skills_router, aircraft_library
from feedback_log import make_feedback_router

DEVICE = int(os.environ.get("FAUJI_GPU", "0"))          # A6000
CHAT_LOG = ROOT / "data" / "chatbot_log.jsonl"
FEEDBACK_LOG = ROOT / "data" / "chatbot_feedback.jsonl"
FEEDBACK_DETAILS_LOG = ROOT / "data" / "chatbot_feedback_details.jsonl"     # the thumbs-down form (reasons + comment)
MAX_TOKENS_CAP = 4000

app = FastAPI()
# Order matters: the one added FIRST sits inside. Sign-in check inside, CORS around it, so that a 401 answer
# also carries the CORS headers and the page can read it (auth.py).
app.add_middleware(auth.AuthMiddleware, api_key=API_KEY)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class Message(BaseModel):
    role: str       # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    session_id: Optional[str] = None        # set together with doc_ids when uploaded files are attached
    doc_ids: Optional[List[str]] = None
    plan_context: Optional[str] = None      # text description of the attached patrol plan (see plan_chat.py)
    aircraft_ids: Optional[List[str]] = None  # aircraft attached from the aircraft library (see aircraft_chat.py)


BACKEND = os.environ.get("FAUJI_BACKEND", "local")
if BACKEND == "vllm":
    from vllm_backend import VLLMBackend
    backend = VLLMBackend()
    VARIANT = backend.variant
    model = tokenizer = None
    print(f"Backend vllm: {backend.model} at {backend.url} (variant {VARIANT}); no model loaded in this process")
else:
    backend = None
    print(f"Loading {BASE_MODEL} (no adapter) on GPU {DEVICE}")
    model, tokenizer = load_model(DEVICE)
retriever = load_retriever()
print(f"System prompt: {SYSTEM_PROMPT}")
print(f"Search: top-{K} chunks. Chatbot server ready.")
print(f"Sign-in: Google {'ready' if auth.GOOGLE_AVAILABLE else 'NOT AVAILABLE (pip install google-auth requests cachecontrol)'}; "
      f"old API key {'still accepted' if auth.ALLOW_API_KEY else 'switched off'}")


def check_key(key):
    """Kept under this name because doc_upload.py and skills_api.py call check_key(x_api_key) in every endpoint.
    The sign-in itself (Google token, or the old key during the switch-over) is checked for every request by
    auth.AuthMiddleware before any endpoint runs; this only confirms that it happened."""
    auth.require_user()


def count_tokens(text: str) -> int:
    if backend is not None:
        return backend.count_tokens(text)
    return len(tokenizer.encode(text, add_special_tokens=False))


def generate(messages, max_new):
    """Text chunks, then ("__done__", truncated) or ("__error__", message)."""
    if backend is not None:
        return backend.stream(messages, max_new)
    return stream_generate(model, tokenizer, messages, DEVICE, max_new)


app.include_router(make_router(check_key, count_tokens))      # POST /upload, DELETE /upload/{doc_id}


def classify(prompt: str) -> str:
    """One short answer from the loaded model, for /skills/route: no system prompt, greedy, at most 8 new tokens."""
    if backend is not None:
        return backend.classify(prompt)
    out = ""
    for item in stream_generate(model, tokenizer, [{"role": "user", "content": prompt}], DEVICE, 8):
        if isinstance(item, tuple):       # ("__done__", ...) or ("__error__", ...) ends the stream
            break
        out += item
    return out


app.include_router(make_skills_router(check_key, classify))    # POST /skills/patrol_planning/run, POST /skills/route


@app.post("/chat")
def chat(req: ChatRequest, x_api_key: str = Header(default=None)):
    check_key(x_api_key)
    history = [{"role": m.role, "content": m.content} for m in req.messages if m.role in ("user", "assistant")]
    doc_chat = None
    plan_chat = None
    air_chat = None
    if req.plan_context and req.doc_ids:
        raise HTTPException(status_code=400, detail="Remove the file or the patrol plan: "
                                                    "the chat can use only one of them at a time.")
    if req.aircraft_ids and (req.plan_context or req.doc_ids):
        raise HTTPException(status_code=400, detail="Remove the file or patrol plan, or the attached aircraft: "
                                                    "the chat can use only one of them at a time.")
    try:
        if req.plan_context:
            plan_chat = build_plan_rag_messages(history, req.plan_context, retriever.search, retrieval_query,
                                                SYSTEM_PROMPT, FORMAT_NOTE, count_tokens)
            messages, hits, query = plan_chat.messages, plan_chat.lib_hits, plan_chat.query
        elif req.aircraft_ids:
            try:
                library = aircraft_library()
            except Exception as e:
                raise HTTPException(status_code=503, detail=f"aircraft library not available: {e}")
            air_chat = build_aircraft_rag_messages(history, req.aircraft_ids, library, retriever.search,
                                                   retrieval_query, SYSTEM_PROMPT, FORMAT_NOTE, count_tokens)
            messages, hits, query = air_chat.messages, air_chat.lib_hits, air_chat.query
        elif req.doc_ids:
            doc_chat = build_doc_rag_messages(history, req.session_id or "", req.doc_ids, retriever.search,
                                              retrieval_query, SYSTEM_PROMPT, FORMAT_NOTE, count_tokens)
            messages, hits, query = doc_chat.messages, doc_chat.lib_hits, doc_chat.query
        else:
            messages, hits, query = build_rag_messages(history, retriever)
    except (UploadError, PlanError, AircraftChatError) as e:
        raise HTTPException(status_code=e.status, detail=e.message)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    turn_id = str(uuid.uuid4())
    max_new = max(1, min(req.max_new_tokens, MAX_TOKENS_CAP))

    def event_stream():
        yield json.dumps({"turn_id": turn_id, "chunk": "", "done": False,
                          "sources": (doc_chat or plan_chat or air_chat).sources if (doc_chat or plan_chat or air_chat)
                          else sources_payload(hits)}) + "\n"
        answer, truncated, error = "", False, None
        for item in generate(messages, max_new):
            if isinstance(item, tuple):
                if item[0] == "__done__":
                    truncated = item[1]
                else:
                    error = item[1]
                break
            answer += item
            yield json.dumps({"turn_id": turn_id, "chunk": item, "done": False}) + "\n"
        final = {"turn_id": turn_id, "chunk": "", "done": True, "truncated": truncated}
        if error:
            final["error"] = "generation failed, see server log"
            print(f"[{turn_id}] generation error: {error}")
        yield json.dumps(final) + "\n"
        retrieved = [{"doc_id": h.get("doc_id", ""), "md5": h.get("md5"), "score": h.get("score")} for h in hits]
        if plan_chat:     # the user's plan (inputs) must not reach the logs: only the follow-up question and answer do
            log_jsonl(CHAT_LOG, {"turn_id": turn_id, "skill": "patrol_planning", "with_plan": True,
                                 "question": history[-1]["content"], "answer": answer,
                                 "plan_tokens": plan_chat.plan_tokens,
                                 "plan_shortened": plan_chat.shortened, "n_previous_turns": len(history) - 1,
                                 "retrieved": retrieved, "truncated": truncated, "error": error})
        elif doc_chat:    # the user's file (and anything quoted from it) must not reach the logs
            log_jsonl(CHAT_LOG, {"turn_id": turn_id, "with_document": True, "n_docs": doc_chat.n_docs,
                                 "doc_mode": doc_chat.mode, "passage_tokens": doc_chat.passage_tokens,
                                 "n_previous_turns": len(history) - 1, "retrieved": retrieved,
                                 "truncated": truncated, "error": error})
        else:
            record = {"turn_id": turn_id, "question": history[-1]["content"], "search_query": query,
                      "n_previous_turns": len(history) - 1, "retrieved": retrieved,
                      "answer": answer, "truncated": truncated, "error": error}
            if air_chat:  # library data, not the user's: logged normally, with the aircraft that were attached
                record.update(skill="aircraft", aircraft_ids=air_chat.aircraft_ids, aircraft_tokens=air_chat.data_tokens)
            log_jsonl(CHAT_LOG, record)

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


app.include_router(make_feedback_router(check_key, log_jsonl, FEEDBACK_LOG, FEEDBACK_DETAILS_LOG, VARIANT))   # POST /feedback, /feedback/details


@app.get("/health")
def health():
    return {"status": "ok", "model": VARIANT, "k": K}
