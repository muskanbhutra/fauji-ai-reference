"""Checks for skills_api.py (the solver endpoint and the router). Run from the Fauji_LLM folder:
    python tests/test_skills_api.py
Needs: fastapi, httpx, numpy, scipy. The code under test is in ../server."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from skills_api import make_skills_router, build_route_prompt, parse_label

KEY = "testkey"


def check_key(k):
    if k != KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


SEEN = []


def fake_classify(prompt):
    """Stands in for the model: answers from the message text so the plumbing can be tested without a GPU."""
    SEEN.append(prompt)
    msg = prompt.split("Message: ", 1)[1].split("\n", 1)[0].lower()
    if "plan patrols" in msg:
        return "patrol_planning. This is about patrols"
    return "aircraft_specs" if ("compare" in msg or "specifications" in msg) else "none"


app = FastAPI()
app.include_router(make_skills_router(check_key, fake_classify))
c = TestClient(app)
H = {"x-api-key": KEY}
URL = "/skills/patrol_planning/run"
EX = {"N": 2, "F": 6, "T": 24, "tau_p": 2, "tau_s": 4, "tau_r": 4, "seed": 0,
      "types": [{"name": "High", "n_k": 1, "v_k": 6}, {"name": "Medium", "n_k": 1, "v_k": 2}]}
n_ok = n_bad = 0


def check(name, cond, extra=""):
    global n_ok, n_bad
    if cond:
        n_ok += 1
    else:
        n_bad += 1
        print("FAIL:", name, extra)


r = c.post(URL, json=EX, headers=H)
j = r.json()
check("example returns 200", r.status_code == 200)
check("example ok", j.get("ok") is True, str(j)[:200])
check("game value 1.5", abs(j["summary"]["zStar"] - 1.5) < 1e-9)
check("plan is High=3, Medium=3", j["payload"]["strategies"][0]["label"] == "High=3, Medium=3")
check("6 sorties", len(j["payload"]["strategies"][0]["sorties"]) == 6)
check("same seed, same timetable", c.post(URL, json=EX, headers=H).json()["payload"] == j["payload"])
check("other seed changes start times",
      c.post(URL, json=dict(EX, seed=5), headers=H).json()["payload"]["strategies"][0]["sorties"]
      != j["payload"]["strategies"][0]["sorties"])

bad = c.post(URL, json=dict(EX, F=1), headers=H).json()
check("flying hours < patrol -> readable error", bad.get("ok") is False and bad["where"] == "input"
      and "less than one patrol" in bad["error"], str(bad))
check("missing field -> error not crash", c.post(URL, json={"N": 2}, headers=H).json().get("ok") is False)
check("no areas -> error", c.post(URL, json=dict(EX, types=[]), headers=H).json().get("ok") is False)
check("duplicate area names -> error",
      c.post(URL, json=dict(EX, types=[{"name": "A", "n_k": 1, "v_k": 1}, {"name": "A", "n_k": 1, "v_k": 2}]),
             headers=H).json().get("ok") is False)
check("zero value -> error",
      c.post(URL, json=dict(EX, types=[{"name": "A", "n_k": 1, "v_k": 0}]), headers=H).json().get("ok") is False)
check("not JSON -> error", c.post(URL, content=b"hello", headers=H).json().get("ok") is False)
check("JSON list -> error", c.post(URL, json=[1, 2], headers=H).json().get("ok") is False)
check("13 areas -> error",
      c.post(URL, json=dict(EX, types=[{"name": f"T{i}", "n_k": 1, "v_k": 1} for i in range(13)]),
             headers=H).json().get("ok") is False)
check("wrong key -> 401", c.post(URL, json=EX, headers={"x-api-key": "no"}).status_code == 401)
check("no key -> 401", c.post(URL, json=EX).status_code == 401)
check("huge body -> 413", c.post(URL, content=b"x" * 200_000, headers=H).status_code == 413)

big = dict(EX, N=20, F=12, T=720,
           types=[{"name": "A", "n_k": 10, "v_k": 9}, {"name": "B", "n_k": 20, "v_k": 5}, {"name": "C", "n_k": 30, "v_k": 2}])
check("larger example runs", c.post(URL, json=big, headers=H).json().get("ok") is True)

# ---- routing: POST /skills/route ----
R = "/skills/route"
r = c.post(R, json={"message": "Plan patrols for my 5 aircraft over 8 airfields"}, headers=H)
check("route: patrol request -> patrol_planning", r.status_code == 200 and r.json() == {"skill": "patrol_planning"}, r.text)
check("route: the model prompt contains the message", "Message: Plan patrols for my 5 aircraft over 8 airfields" in SEEN[-1])
check("route: the model prompt lists both skills and none",
      "patrol_planning - " in SEEN[-1] and "aircraft_specs - " in SEEN[-1] and "none - " in SEEN[-1])
check("route: the model prompt asks for one word",
      SEEN[-1].rstrip().endswith("Answer with exactly one word: patrol_planning or aircraft_specs or none."))
r = c.post(R, json={"message": "Compare the Rafale and the Su-30 MKI"}, headers=H).json()
check("route: aircraft comparison -> aircraft_specs with both aircraft in order", r ==
      {"skill": "aircraft_specs", "aircraft_ids": ["rafale", "su30mki"], "aircraft_names": ["Dassault Rafale", "Sukhoi Su-30MKI"]}, r)
r = c.post(R, json={"message": "Compare the F-35 and the J-20"}, headers=H).json()
check("route: aircraft not in the library -> aircraft_specs, no aircraft", r ==
      {"skill": "aircraft_specs", "aircraft_ids": [], "aircraft_names": []}, r)
r = c.post(R, json={"message": "Compare Rafale, Tejas, Su-30MKI, C-17 and P-8I"}, headers=H).json()
check("route: more than 4 named -> the first 4", r["aircraft_ids"] == ["rafale", "tejas", "su30mki", "c17"], r)
r = c.post(R, json={"message": "Plan patrols for my 5 Rafale aircraft"}, headers=H).json()
check("route: patrol request naming an aircraft -> patrol only, no aircraft list", r == {"skill": "patrol_planning"}, r)
check("parse_label: aircraft_specs", parse_label("Aircraft_specs.") == "aircraft_specs")
check("route: doctrine question -> none", c.post(R, json={"message": "What does the doctrine say about air patrols?"}, headers=H).json() == {"skill": "none"})
n_before = len(SEEN)
check("route: empty message -> none, model not called",
      c.post(R, json={"message": "   "}, headers=H).json() == {"skill": "none"} and len(SEEN) == n_before)
c.post(R, json={"message": "x" * 5000}, headers=H)
check("route: long message is cut before it reaches the model", len(SEEN[-1]) < 3000)
check("route: missing message -> 400", c.post(R, json={"text": "hi"}, headers=H).status_code == 400)
check("route: message not text -> 400", c.post(R, json={"message": 5}, headers=H).status_code == 400)
check("route: not JSON -> 400", c.post(R, content=b"hello", headers=H).status_code == 400)
check("route: wrong key -> 401", c.post(R, json={"message": "hi"}, headers={"x-api-key": "no"}).status_code == 401)
check("route: huge body -> 413", c.post(R, content=b"x" * 200_000, headers=H).status_code == 413)
check("parse_label: plain", parse_label("patrol_planning") == "patrol_planning")
check("parse_label: capitals and full stop", parse_label("Patrol_planning.") == "patrol_planning")
check("parse_label: extra words after the first are ignored", parse_label("patrol_planning\nBecause...") == "patrol_planning")
check("parse_label: unknown word -> none", parse_label("banana") == "none")
check("parse_label: empty -> none", parse_label("") == "none" and parse_label(None) == "none")
check("parse_label: skill name only inside a sentence -> none", parse_label("I think patrol_planning") == "none")

# routing not available (server started without a model function)
app2 = FastAPI()
app2.include_router(make_skills_router(check_key))
check("route: no classify function -> 503",
      TestClient(app2).post(R, json={"message": "Plan patrols"}, headers=H).status_code == 503)

print(f"{n_ok} checks passed, {n_bad} failed")
sys.exit(1 if n_bad else 0)
