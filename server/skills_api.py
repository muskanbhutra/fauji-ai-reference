"""
fauji.ai skills: HTTP endpoints for the downstream decision modules.

Step 1 of the skills framework: the patrol-planning solver as one endpoint.

  POST /skills/patrol_planning/run
       header  x-api-key: <same key as /chat>
       body    JSON, exactly what the Patrol Planner form sends:
               {"N":2, "F":6, "T":24, "tau_p":2, "tau_s":4, "tau_r":4, "seed":0,
                "types":[{"name":"High","n_k":1,"v_k":6}, {"name":"Medium","n_k":1,"v_k":2}]}
       reply   {"ok":true,  "summary":{...}, "payload":{...}}     (payload = what the timetable page draws)
               {"ok":false, "where":"input", "error":"readable message"}

  POST /skills/route
       header  x-api-key: <same key as /chat>
       body    {"message": "<what the user typed>"}
       reply   {"skill": "patrol_planning"}   or   {"skill": "none"}
               {"skill": "aircraft_specs", "aircraft_ids": ["rafale", "su30mki"],
                "aircraft_names": ["Dassault Rafale", "Sukhoi Su-30MKI"]}
                 (aircraft_ids: library aircraft named in the message, found by name matching, not by the model;
                  at most 4, may be empty)
       The model is asked one short question (see build_route_prompt) and only the first word of its
       answer is used; anything that is not a known skill name counts as "none".

  GET  /skills/aircraft_specs/list       aircraft in the library, grouped by category
  POST /skills/aircraft_specs/compare    body {"ids": ["rafale", "su30mki"]} -> the comparison table
       (both read the aircraft library prepared beforehand in data/aircraft/; see aircraft_specs.py)

The solver files in patrol_solver/ are unmodified copies of the Patrol Planner project's
solver/ folder. bridge.solve_json() already validates the inputs and returns readable errors,
so this file only adds: API-key check, size limits, a time limit, and running the solver in a
worker thread so the chat server is not blocked while it runs.

Wired into chatbot_server_v3.py with one line:  app.include_router(make_skills_router(check_key, classify))
(classify(prompt) -> str is a small function that runs the loaded model on one prompt; see /skills/route)
"""
import asyncio
import json
import os
import sys

from fastapi import APIRouter, Header, HTTPException, Request

_SOLVER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patrol_solver")
MAX_BODY_BYTES = 100_000     # a form is a few hundred bytes; this is generous
MAX_TYPES = 12               # stage 2 tries 2^(types-1) combinations, so keep this bounded
RUN_TIMEOUT_S = 60

MAX_MESSAGE_CHARS = 1500     # only the start of a message is needed to see what kind of request it is
ROUTE_TIMEOUT_S = 20

# The skills the router can choose between. Adding a skill later = adding an entry here
# (its name, one line saying what it is for, and a few example requests).
SKILLS = [
    {
        "name": "patrol_planning",
        "description": "the user wants a patrol schedule made for aircraft guarding areas "
                       "(a fleet, its flying hours, the areas to cover, a timetable).",
        "examples": ["Plan patrols for 4 aircraft over 6 airfields",
                     "Make a patrol timetable for my fleet",
                     "How should I schedule 3 aircraft to cover two bases?"],
    },
    {
        "name": "aircraft_specs",
        "description": "the user wants the specifications or figures of particular aircraft, or a side-by-side "
                       "comparison of aircraft (speed, range, weight, weapons, radar).",
        "examples": ["Compare the Rafale and the Su-30MKI",
                     "What is the range and payload of the C-17?",
                     "Give me the specifications of the Tejas"],
    },
]
NONE_DESCRIPTION = "anything else: questions about doctrine, definitions, history, how things work, or writing tasks."
NONE_EXAMPLES = ["What does the doctrine say about air patrols?",
                 "Explain combat air patrol",
                 "What is the role of AWACS?"]


def build_route_prompt(message):
    """The text sent to the model to classify one user message."""
    def block(name, desc, examples):
        ex = ", ".join('"%s"' % e for e in examples)
        return "%s - %s\n  Examples: %s" % (name, desc, ex)
    tools = "\n".join([block(k["name"], k["description"], k["examples"]) for k in SKILLS]
                       + [block("none", NONE_DESCRIPTION, NONE_EXAMPLES)])
    names = " or ".join([k["name"] for k in SKILLS] + ["none"])
    return ("You decide which tool a user message needs.\n\n"
            "Tools:\n%s\n\n"
            "Message: %s\n\n"
            "Answer with exactly one word: %s." % (tools, message[:MAX_MESSAGE_CHARS], names))


def parse_label(reply):
    """First word of the model's reply, if it is exactly a known skill name; otherwise 'none'."""
    words = (reply or "").strip().split()
    if not words:
        return "none"
    first = words[0].strip("\"'`.,:;!*()[]").lower()
    return first if first in {k["name"] for k in SKILLS} else "none"


_bridge = None


def _load_bridge():
    """Import the solver on first use (so the chatbot still starts if scipy is missing)."""
    global _bridge
    if _bridge is None:
        if _SOLVER_DIR not in sys.path:
            sys.path.append(_SOLVER_DIR)     # the solver files import each other by plain name
        import bridge
        _bridge = bridge
    return _bridge


_library = None


def _load_library():
    """Read the aircraft library on first use. If it is missing or broken, only the aircraft endpoints fail
    (with the reason); the chatbot and the patrol planner keep working."""
    global _library
    if _library is None:
        from aircraft_specs import AircraftLibrary
        _library = AircraftLibrary()
        for w in _library.warnings:
            print("aircraft library warning:", w)
    return _library


aircraft_library = _load_library      # used by chatbot_server_v3.py for questions about attached aircraft


def _library_or_503():
    try:
        return _load_library()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"aircraft library not available: {e}")


def make_skills_router(check_key, classify=None):
    router = APIRouter()

    @router.get("/skills/aircraft_specs/list")
    async def aircraft_list(x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        return {"ok": True, "categories": _library_or_503().list_by_category()}

    @router.post("/skills/aircraft_specs/compare")
    async def aircraft_compare(request: Request, x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request too large")
        try:
            ids = json.loads(raw)["ids"]
        except Exception:
            return {"ok": False, "error": 'The request must be JSON like {"ids": ["rafale", "su30mki"]}.'}
        lib = _library_or_503()
        try:
            return dict(ok=True, **lib.compare(ids))
        except ValueError as e:
            return {"ok": False, "error": str(e)}

    @router.post("/skills/patrol_planning/run")
    async def run_patrol_planning(request: Request, x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request too large")
        try:
            spec = json.loads(raw)
        except Exception:
            return {"ok": False, "where": "input", "error": "The request body is not valid JSON."}
        if not isinstance(spec, dict):
            return {"ok": False, "where": "input", "error": "The request body must be a JSON object."}
        types = spec.get("types")
        if isinstance(types, list) and len(types) > MAX_TYPES:
            return {"ok": False, "where": "input",
                    "error": f"At most {MAX_TYPES} area types are supported."}
        try:
            bridge = _load_bridge()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"patrol solver not available: {type(e).__name__}: {e}")
        try:
            out = await asyncio.wait_for(asyncio.to_thread(bridge.solve_json, json.dumps(spec)),
                                         timeout=RUN_TIMEOUT_S)
        except asyncio.TimeoutError:
            return {"ok": False, "where": "timetable",
                    "error": f"The solver took longer than {RUN_TIMEOUT_S} s. Try fewer areas or a smaller fleet."}
        return json.loads(out)

    @router.post("/skills/route")
    async def route_message(request: Request, x_api_key: str = Header(default=None)):
        check_key(x_api_key)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="request too large")
        try:
            body = json.loads(raw)
            message = body["message"]
        except Exception:
            raise HTTPException(status_code=400, detail='expected JSON like {"message": "..."}')
        if not isinstance(message, str):
            raise HTTPException(status_code=400, detail="message must be text")
        message = message.strip()
        if not message:
            return {"skill": "none"}
        if classify is None:
            raise HTTPException(status_code=503, detail="routing is not available on this server")
        try:
            reply = await asyncio.wait_for(asyncio.to_thread(classify, build_route_prompt(message)),
                                           timeout=ROUTE_TIMEOUT_S)
        except asyncio.TimeoutError:
            return {"skill": "none"}          # too slow: let the normal chat answer
        skill = parse_label(reply)
        if skill != "aircraft_specs":
            return {"skill": skill}
        try:
            lib = _load_library()
            ids = lib.match_names(message)
            names = [lib.aircraft[i]["name"] for i in ids]
        except Exception:
            ids, names = [], []               # library broken: the page still offers the picker
        return {"skill": skill, "aircraft_ids": ids, "aircraft_names": names}

    return router
