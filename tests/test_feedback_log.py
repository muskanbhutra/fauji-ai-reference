"""Checks for server/feedback_log.py: the vote record (with the skill label) and the thumbs-down details record.
Run from the Fauji_LLM folder:   python tests/test_feedback_log.py      Needs: fastapi, httpx, google-auth (like test_auth.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from fastapi import FastAPI
from fastapi.testclient import TestClient

import auth
import feedback_log

KEY = "server-key"
VOTES, DETAILS = [], []
app = FastAPI()
app.add_middleware(auth.AuthMiddleware, api_key=KEY)
app.include_router(feedback_log.make_feedback_router(lambda k: auth.require_user(), lambda path, rec: (VOTES if path == "votes" else DETAILS).append(rec),
                                                     "votes", "details", "test-model"))
c = TestClient(app)
H = {"x-api-key": KEY}
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name)
    fails += 0 if ok else 1


MSGS = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
vote = lambda **kw: c.post("/feedback", headers=H, json={"turn_id": "t1", "vote": "down", "messages": MSGS, **kw})
det = lambda body, headers=H: c.post("/feedback/details", headers=headers, json=body)

check("vote without credentials: 401", c.post("/feedback", json={"turn_id": "t1", "vote": "up", "messages": MSGS}).status_code == 401)
check("details without credentials: 401", c.post("/feedback/details", json={"turn_id": "t1", "reasons": ["wrong"]}).status_code == 401)
check("old-style vote (no skill field) still accepted", vote().status_code == 200 and VOTES[-1]["skill"] is None and VOTES[-1]["user"] == "api-key")
check("vote keeps the conversation", VOTES[-1]["messages"] == MSGS)
check("vote with skill 'patrol_planning' stored with its label and conversation", vote(skill="patrol_planning").status_code == 200 and VOTES[-1]["skill"] == "patrol_planning" and VOTES[-1]["messages"] == MSGS)
check("vote with skill 'aircraft' accepted", vote(skill="aircraft").status_code == 200 and VOTES[-1]["skill"] == "aircraft")
n = len(VOTES)
check("unknown skill label rejected (400) and nothing stored", vote(skill="../x").status_code == 400 and len(VOTES) == n)
check("uploaded-file vote: conversation not stored", vote(with_document=True).status_code == 200 and VOTES[-1]["messages"] is None)
check("bad vote value rejected", c.post("/feedback", headers=H, json={"turn_id": "t", "vote": "maybe", "messages": MSGS}).status_code == 400)

r = det({"turn_id": "t1", "reasons": ["wrong", "repeats", "wrong"], "comment": "  uses the 1982 source  "})
check("details accepted; reasons de-duplicated in order; comment trimmed", r.status_code == 200 and DETAILS[-1]["reasons"] == ["wrong", "repeats"] and DETAILS[-1]["comment"] == "uses the 1982 source")
check("details record has the turn_id, user and model, and no conversation", DETAILS[-1]["turn_id"] == "t1" and DETAILS[-1]["user"] == "api-key" and DETAILS[-1]["model"] == "test-model" and "messages" not in DETAILS[-1])
check("comment only (no reasons) is fine", det({"turn_id": "t2", "comment": "bad"}).status_code == 200 and DETAILS[-1]["reasons"] == [])
check("reasons only (no comment) is fine; comment stored as null", det({"turn_id": "t3", "reasons": ["other"]}).status_code == 200 and DETAILS[-1]["comment"] is None)
n = len(DETAILS)
check("unknown reason rejected (400)", det({"turn_id": "t4", "reasons": ["bogus"]}).status_code == 400)
check("empty form rejected (400)", det({"turn_id": "t4", "reasons": [], "comment": "   "}).status_code == 400)
check("overlong turn_id rejected (400)", det({"turn_id": "x" * 65, "reasons": ["wrong"]}).status_code == 400)
check("nothing stored for rejected requests", len(DETAILS) == n)
check("a very long comment is cut to 2000 characters", det({"turn_id": "t5", "comment": "a" * 5000}).status_code == 200 and len(DETAILS[-1]["comment"]) == 2000)
check("the user comes from the sign-in check, not from the body", det({"turn_id": "t6", "reasons": ["wrong"], "user": "someone@else.com"}).status_code == 200 and DETAILS[-1]["user"] == "api-key")
print(f"\n{fails} check(s) FAILED" if fails else "\nAll checks passed")
sys.exit(1 if fails else 0)
