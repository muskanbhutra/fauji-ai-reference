"""Routing accuracy test: sends a fixed set of messages to the RUNNING chatbot server (POST /skills/route)
and reports how many get the right label, every miss, and how long a call takes.

    cd ~/Fauji_LLM && source venv/bin/activate
    export $(cat ~/.config/fauji-ai/api_key | xargs)
    python tests/test_routing.py                        # server on http://127.0.0.1:8001
    python tests/test_routing.py http://127.0.0.1:8001

Gate: at least 90% correct AND at most 1 ordinary question wrongly sent to a skill AND no patrol request
sent to the aircraft skill. For aircraft requests the aircraft found in the message must also be right.
Keep these messages out of any training data (they are an evaluation set).
"""
import json
import os
import sys
import time
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001").rstrip("/") + "/skills/route"
KEY = os.environ.get("FAUJI_LLM_API_KEY")
if not KEY:
    sys.exit("Set FAUJI_LLM_API_KEY first (see the command at the top of this file).")

PATROL, AIRCRAFT = "patrol_planning", "aircraft_specs"
CASES = [
    # --- patrol-planning requests (should open the planner) ---
    ("Plan patrols for my 5 aircraft over 8 airfields", PATROL),
    ("Make a patrol timetable for my fleet of 12 aircraft", PATROL),
    ("I have 3 aircraft and 2 bases to guard. How should I schedule the patrols?", PATROL),
    ("Create a patrol schedule for 6 fighters covering 4 sectors for the next 24 hours", PATROL),
    ("Can you generate a patrol plan? 8 aircraft, each can fly 6 hours a day", PATROL),
    ("Schedule combat air patrols so that the high value airfield is covered most often", PATROL),
    ("Help me plan aircraft patrols over three areas with different values", PATROL),
    ("I need an optimal patrol roster for my squadron", PATROL),
    ("patrol plan for 4 aircraft please", PATROL),
    ("Work out when each aircraft should fly to keep our two airbases protected", PATROL),
    ("Build a randomised patrol timetable so the enemy cannot predict our sorties", PATROL),
    ("We have 10 jets, patrol duration 2 hours, turnaround 4 hours. Plan the sorties.", PATROL),
    ("Plan a month of patrols for 20 aircraft over 5 radar sites", PATROL),
    ("How should I allocate my aircraft to patrol high, medium and low value areas?", PATROL),
    # --- patrol requests that name an aircraft (must still open the planner) ---
    ("Schedule combat air patrols for 6 Rafale jets over two sectors", PATROL),
    ("How should I schedule my Su-30 fleet to guard three bases?", PATROL),
    # --- aircraft specifications (should offer the aircraft skill; the expected aircraft follow) ---
    ("Compare the Su-30MKI and the Rafale", AIRCRAFT, ["su30mki", "rafale"]),
    ("What is the maximum speed of the Tejas?", AIRCRAFT, ["tejas"]),
    ("Give me the specifications of the C-17 Globemaster", AIRCRAFT, ["c17"]),
    ("How does the P-8I compare with the Heron for maritime surveillance?", AIRCRAFT, ["p8i", "heron"]),
    ("Rafale vs Su-30 MKI: which has the longer range?", AIRCRAFT, ["rafale", "su30mki"]),
    ("Show me the weapons and radar of the Prachand helicopter", AIRCRAFT, ["prachand"]),
    ("Compare the F-35 and the J-20", AIRCRAFT, []),
    # --- ordinary questions (should be answered by the normal chat) ---
    ("What does the doctrine say about air patrols?", "none"),
    ("Explain combat air patrol", "none"),
    ("What is the role of AWACS in an air campaign?", "none"),
    ("Define air superiority", "none"),
    ("What is the difference between offensive and defensive counter air?", "none"),
    ("Explain the air tasking order cycle", "none"),
    ("What is NATO's definition of airspace control?", "none"),
    ("List the principles of war", "none"),
    ("How many aircraft are in a typical fighter squadron?", "none"),
    ("Write a short staff appraisal of the logistics situation", "none"),
    ("What does SEAD stand for?", "none"),
    ("Describe the history of the Indian Air Force", "none"),
    ("Summarise the role of air power in joint operations", "none"),
    ("What are the phases of an air campaign?", "none"),
    ("How are patrols used in maritime surveillance, according to the doctrine?", "none"),
    ("What is a barrier combat air patrol?", "none"),
    ("Explain how aircraft turnaround time affects sortie rate", "none"),
    ("Who commands an air component in a NATO operation?", "none"),
    ("Write an appreciation of the situation for defending an airbase", "none"),
    ("What is the purpose of a flight schedule briefing?", "none"),
    ("Hello", "none"),
]


def route(message):
    req = urllib.request.Request(URL, data=json.dumps({"message": message}).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    return out, time.time() - t


right = 0
false_pos, missed, patrol_to_aircraft = [], [], []
times = []
for msg, want, *ids in CASES:
    out, secs = route(msg)
    got = out.get("skill")
    times.append(secs)
    ok = got == want and (want != AIRCRAFT or out.get("aircraft_ids") == ids[0])
    right += ok
    if not ok:
        (false_pos if want == "none" else missed).append((msg, got))
    if want == PATROL and got == AIRCRAFT:
        patrol_to_aircraft.append(msg)
    found = f"  aircraft {out.get('aircraft_ids')}" if got == AIRCRAFT else ""
    print(("ok   " if ok else "MISS ") + f"{secs:5.2f}s  wanted {want:16s} got {str(got):16s} {msg[:70]}{found}")

n = len(CASES)
print()
print(f"{right}/{n} correct ({100 * right / n:.0f}%)")
print(f"ordinary questions wrongly sent to a skill: {len(false_pos)}")
print(f"skill requests not recognised (or wrong aircraft found): {len(missed)}")
print(f"patrol requests sent to the aircraft skill: {len(patrol_to_aircraft)}")
print(f"time per call: average {sum(times) / n:.2f}s, slowest {max(times):.2f}s")
passed = right / n >= 0.90 and len(false_pos) <= 1 and not patrol_to_aircraft
print("GATE PASSED" if passed else "GATE NOT PASSED")
sys.exit(0 if passed else 1)
