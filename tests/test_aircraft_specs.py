"""Checks for the aircraft library (aircraft_specs.py) and its two endpoints in skills_api.py.
Run from the Fauji_LLM folder:
    python tests/test_aircraft_specs.py
Needs: fastapi, httpx. No model, no GPU. Reads the real library in data/aircraft/."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from aircraft_specs import AircraftLibrary, MAX_COMPARE
from skills_api import make_skills_router

KEY = "testkey"


def check_key(k):
    if k != KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


app = FastAPI()
app.include_router(make_skills_router(check_key))
c = TestClient(app)
H = {"x-api-key": KEY}
n_ok = n_bad = 0


def check(name, cond, detail=""):
    global n_ok, n_bad
    if cond:
        n_ok += 1
        print("  ok  ", name)
    else:
        n_bad += 1
        print("  FAIL", name, detail)


print("1. Library files")
lib = AircraftLibrary()
check("7 aircraft loaded", len(lib.order) == 7, lib.order)
check("26 criteria per aircraft", len(lib.criteria) == 26, len(lib.criteria))
check("every aircraft has a profile", all(lib.profile(i).strip() for i in lib.order))
check("no data warnings", not lib.warnings, lib.warnings)

print("2. GET /skills/aircraft_specs/list")
r = c.get("/skills/aircraft_specs/list")
check("no key -> 401", r.status_code == 401)
r = c.get("/skills/aircraft_specs/list", headers=H)
j = r.json()
names = [a["id"] for cat in j["categories"] for a in cat["aircraft"]]
check("ok and 7 aircraft", j["ok"] and sorted(names) == sorted(lib.order), names)
check("grouped by category", {cat["category"] for cat in j["categories"]} ==
      {"Fighter / multirole", "Attack helicopter", "Transport", "Maritime patrol", "UAV"},
      [cat["category"] for cat in j["categories"]])
check("Prachand lists both services",
      [a["services"] for cat in j["categories"] for a in cat["aircraft"] if a["id"] == "prachand"]
      == [["Air Force", "Army"]])

print("3. POST /skills/aircraft_specs/compare")
r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": ["rafale", "su30mki"]})
j = r.json()
check("ok", j.get("ok") is True, j)
check("aircraft in the order asked", [a["id"] for a in j["aircraft"]] == ["rafale", "su30mki"])
rows = {row["criterion"]: row for g in j["groups"] for row in g["rows"]}
check("26 rows", len(rows) == 26, len(rows))
check("groups in library order",
      [g["group"] for g in j["groups"]] ==
      ["General", "Dimensions and weights", "Propulsion", "Performance", "Systems", "Armament", "Transport"],
      [g["group"] for g in j["groups"]])
check("two cells per row", all(len(row["cells"]) == 2 for row in rows.values()))
mtow = rows["max_takeoff_weight"]["cells"]
check("Rafale MTOW exactly as in specs.csv", mtow[0]["value"] == "24,500" and mtow[0]["unit"] == "kg", mtow[0])
check("Su-30MKI MTOW exactly as in specs.csv", mtow[1]["value"] == "38,800" and mtow[1]["unit"] == "kg", mtow[1])
check("source name and link kept", mtow[0]["source"].startswith("Dassault") and mtow[0]["source_url"].startswith("https://"))
check("label shown", rows["max_takeoff_weight"]["label"] == "Max take-off weight")
check("'not published' passed through", rows["cruise_speed"]["cells"][0]["value"] == "not published")

r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": ["heron"]})
check("one aircraft is fine", r.json().get("ok") is True and len(r.json()["aircraft"]) == 1)
r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": ["rafale", "rafale", "tejas"]})
check("repeated id counted once", [a["id"] for a in r.json()["aircraft"]] == ["rafale", "tejas"])
five = ["rafale", "su30mki", "tejas", "prachand", "c17"]
r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": five})
check(f"more than {MAX_COMPARE} -> readable error", r.json() == {"ok": False, "error": "At most 4 aircraft can be compared at once."}, r.json())
r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": ["rafale", "f35"]})
check("unknown id -> readable error", r.json() == {"ok": False, "error": "Not in the aircraft library: f35"}, r.json())
r = c.post("/skills/aircraft_specs/compare", headers=H, json={"ids": []})
check("empty -> readable error", r.json()["ok"] is False)
r = c.post("/skills/aircraft_specs/compare", headers=H, content=b"not json")
check("not JSON -> readable error", r.json()["ok"] is False)
r = c.post("/skills/aircraft_specs/compare", json={"ids": ["rafale"]})
check("no key -> 401", r.status_code == 401)

print("4. Finding aircraft names in a message (used for routing in step 4)")
cases = [
    ("Compare Rafale and Su-30MKI", ["rafale", "su30mki"]),
    ("su30 mki vs tejas for strike", ["su30mki", "tejas"]),
    ("How does the Su 30 compare with the LCA?", ["su30mki", "tejas"]),
    ("Is the Rafale M good for carrier ops?", ["rafale"]),
    ("Specs of the LCH Prachand", ["prachand"]),
    ("P8I endurance", ["p8i"]),
    ("Heron Mk II vs C-17 Globemaster", ["heron", "c17"]),
    ("What does the doctrine say about air superiority?", []),
    ("Explain the role of AWACS", []),
    ("Rafale, Tejas, Prachand, C-17 and P-8I", ["rafale", "tejas", "prachand", "c17"]),   # capped at 4
]
for text, want in cases:
    got = lib.match_names(text)
    check(f"{text!r} -> {want}", got == want, got)

print(f"\n{n_ok} passed, {n_bad} failed")
sys.exit(1 if n_bad else 0)
