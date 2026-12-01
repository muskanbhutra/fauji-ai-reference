import sys, json, time
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, "..", "..", "server")
sys.path.insert(0, SERVER)
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from skills_api import make_skills_router
from plan_chat import PlanError, build_plan_rag_messages
from aircraft_chat import AircraftChatError, build_aircraft_rag_messages
from skills_api import aircraft_library
KEY = re.search(r'const API_KEY = "([^"]+)"', open(os.path.join(SERVER, "chatbot_v3.html")).read()).group(1)   # the key the page sends
CHAT_CALLS, ROUTE_CALLS, PLAN_PROMPTS, ROUTE_BODIES, FEEDBACK, ROUTE_PROMPTS = [], [], [], [], [], []
AIRCRAFT_IDS, AIRCRAFT_PROMPTS = [], []   # per /chat call: the aircraft_ids sent (or None) and the prompt built
def check_key(k):
    if k != KEY: raise HTTPException(status_code=401, detail="invalid or missing API key")
def fake_classify(prompt):
    msg = prompt.split("Message: ", 1)[1].split("\n", 1)[0].lower()
    ROUTE_CALLS.append(msg); ROUTE_PROMPTS.append(prompt)
    if "slowrouter" in msg: time.sleep(8)
    if "already been made" in prompt: return "none"      # what the real model is told to do when a plan exists
    if "patrol" in msg and ("plan" in msg or "schedule" in msg): return "patrol_planning"
    return "aircraft_specs" if ("compare" in msg or "specifications" in msg) else "none"
app = FastAPI()
class BearerAsKey:
    """The redesigned page (chatbot_v4.html) sends 'Authorization: Bearer <token>' instead of the API key. For the test
    copy the token ends in '.e2e-sig' (build_site.py); this turns it into the key the rest of this stub checks."""
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope["headers"]).get(b"authorization", b"")
            if auth.startswith(b"Bearer ") and auth.endswith(b".e2e-sig"):
                scope["headers"] = [(k, v) for k, v in scope["headers"] if k != b"x-api-key"] + [(b"x-api-key", KEY.encode())]
        await self.app(scope, receive, send)
app.add_middleware(BearerAsKey)
app.include_router(make_skills_router(check_key, fake_classify))
def fake_search(q, k):
    return [{"doc_id": "doc%d" % i, "score": 1.0, "text": "Library text %d. " % i + "x" * 900} for i in range(1, k + 1)]
@app.post("/chat")
def chat(body: dict, x_api_key: str = Header(default=None)):
    check_key(x_api_key)
    CHAT_CALLS.append(body["messages"][-1]["content"])
    AIRCRAFT_IDS.append(body.get("aircraft_ids"))
    sources = []
    if body.get("aircraft_ids") and (body.get("plan_context") or body.get("doc_ids")):
        raise HTTPException(status_code=400, detail="Remove the file or patrol plan, or the attached aircraft: the chat can use only one of them at a time.")
    if body.get("aircraft_ids"):
        try:
            r = build_aircraft_rag_messages(body["messages"], body["aircraft_ids"], aircraft_library(), fake_search,
                                            lambda u: u[-1], "SYSTEM", "", lambda t: len(t) // 4)
        except AircraftChatError as e:
            raise HTTPException(status_code=e.status, detail=e.message)
        AIRCRAFT_PROMPTS.append(r.messages[-1]["content"]); sources = r.sources
    if body.get("plan_context") and body.get("doc_ids"):
        raise HTTPException(status_code=400, detail="Remove the file or the patrol plan: the chat can use only one of them at a time.")
    if body.get("plan_context"):
        try:
            r = build_plan_rag_messages(body["messages"], body["plan_context"], fake_search, lambda u: u[-1],
                                        "SYSTEM", "", lambda t: len(t) // 3)
        except PlanError as e:
            raise HTTPException(status_code=e.status, detail=e.message)
        PLAN_PROMPTS.append(r.messages[-1]["content"]); sources = r.sources
    else:
        PLAN_PROMPTS.append(None)
    def gen():
        yield json.dumps({"turn_id": "t1", "sources": sources, "chunk": "Stub answer.", "done": False}) + "\n"
        yield json.dumps({"turn_id": "t1", "chunk": "", "done": True, "truncated": False}) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")
@app.post("/feedback/details")
def feedback_details(body: dict, x_api_key: str = Header(default=None)):
    return {"status": "ok"}


@app.post("/feedback")
def feedback(body: dict, x_api_key: str = Header(default=None)):
    check_key(x_api_key); FEEDBACK.append(body); return {"status": "ok"}
@app.get("/_calls")
def calls(): return {"aircraft": AIRCRAFT_IDS, "aircraft_prompts": len(AIRCRAFT_PROMPTS), "chat": CHAT_CALLS, "route": ROUTE_CALLS, "plan_prompts": PLAN_PROMPTS, "route_prompts": ROUTE_PROMPTS, "feedback": FEEDBACK}
app.mount("/", StaticFiles(directory=os.path.join(HERE, "_work", "site"), html=True), name="site")
