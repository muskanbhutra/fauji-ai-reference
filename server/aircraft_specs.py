"""
fauji.ai skills: the aircraft specification library (aircraft skill, step 1).

The library is prepared beforehand and read once when the server starts, from data/aircraft/:
  aircraft.csv   one row per aircraft: aircraft_id, name, aliases (separated by ";"), category, services
                 (separated by ";"), profile_file
  specs.csv      one row per aircraft and criterion: aircraft_id, group, criterion, value, unit, note,
                 source, source_url.  value is "not published" when no source gives it, and
                 "not applicable" when the criterion does not apply to that aircraft.
  profiles/*.md  one text profile per aircraft (used by the chat in step 3)

Endpoints (added to the skills router in skills_api.py, same API key as /chat):
  GET  /skills/aircraft_specs/list
       reply {"ok": true, "categories": [{"category": "Fighter / multirole",
                                          "aircraft": [{"id": "rafale", "name": "Dassault Rafale",
                                                        "services": ["Air Force"]}, ...]}, ...]}
  POST /skills/aircraft_specs/compare      body {"ids": ["rafale", "su30mki"]}   (1 to MAX_COMPARE ids)
       reply {"ok": true,
              "aircraft": [{"id", "name", "category", "services"}, ...],
              "groups": [{"group": "General",
                          "rows": [{"criterion": "role", "label": "Role",
                                    "cells": [{"value", "unit", "note", "source", "source_url"}, ...]}]}]}
              (one cell per aircraft, in the order of "aircraft")
       reply {"ok": false, "error": "readable message"}   for unknown ids, too many ids, ...

The numbers in the table are exactly the text in specs.csv: nothing is calculated or converted here.
"""
import csv
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                      # the Fauji_LLM folder
LIBRARY_DIR = Path(os.environ.get("FAUJI_AIRCRAFT_DIR", ROOT / "data" / "aircraft"))
MAX_COMPARE = 4
NOT_PUBLISHED, NOT_APPLICABLE = "not published", "not applicable"

# The name shown in the table for each criterion of specs.csv (any criterion not listed here is shown
# with its underscores replaced by spaces).
LABELS = {
    "role": "Role", "manufacturer": "Manufacturer", "origin": "Origin", "crew": "Crew",
    "year_inducted_india": "Year inducted (India)", "operator": "Operator",
    "length": "Length", "wingspan_or_rotor_diameter": "Wingspan / rotor diameter",
    "empty_weight": "Empty weight", "max_takeoff_weight": "Max take-off weight", "max_payload": "Max payload",
    "engines": "Engines", "thrust_or_power_per_engine": "Thrust / power per engine",
    "max_speed": "Max speed", "cruise_speed": "Cruise speed", "range": "Range", "combat_radius": "Combat radius",
    "endurance": "Endurance", "service_ceiling": "Service ceiling", "rate_of_climb": "Rate of climb",
    "radar": "Radar", "other_sensors_and_ew": "Other sensors and EW", "air_to_air_refuelling": "Air-to-air refuelling",
    "gun": "Gun", "hardpoints_and_main_weapons": "Hardpoints and main weapons",
    "troops_cargo_capacity": "Troops / cargo capacity",
}


class LibraryError(Exception):
    """The library files are missing or inconsistent; the message says what to fix."""


def _alias_pattern(alias):
    """Regex for one name: case-insensitive, a space or hyphen in the name may also be written as the other
    or left out ("Su-30" matches "Su 30" and "Su30"), and it must stand as a whole word."""
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", alias.strip()) if p]
    body = r"[\s\-]?".join(parts)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])", re.IGNORECASE)


class AircraftLibrary:
    def __init__(self, directory=LIBRARY_DIR):
        self.dir = Path(directory)
        self.aircraft = {}        # id -> {"id", "name", "aliases", "category", "services", "profile_file"}
        self.order = []           # ids in the order of aircraft.csv
        self.specs = {}           # id -> {criterion: {"group", "value", "unit", "note", "source", "source_url"}}
        self.criteria = []        # [(group, criterion)] in the order of specs.csv (first aircraft)
        self.profiles = {}        # id -> profile text
        self.warnings = []        # data issues that do not stop the library from working
        self._load()
        self._patterns = sorted(
            ((len(a), _alias_pattern(a), i) for i, rec in self.aircraft.items() for a in [rec["name"]] + rec["aliases"]),
            key=lambda t: -t[0])  # longest names first, so "Rafale M" is matched before "Rafale"

    # ------------------------------------------------------------------ loading
    def _read_csv(self, name):
        path = self.dir / name
        if not path.exists():
            raise LibraryError(f"{path} not found")
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _load(self):
        for row in self._read_csv("aircraft.csv"):
            i = row["aircraft_id"].strip()
            if not i or i in self.aircraft:
                raise LibraryError(f"aircraft.csv: empty or repeated aircraft_id '{i}'")
            self.aircraft[i] = {
                "id": i, "name": row["name"].strip(),
                "aliases": [a.strip() for a in row["aliases"].split(";") if a.strip()],
                "category": row["category"].strip(),
                "services": [s.strip() for s in row["services"].split(";") if s.strip()],
                "profile_file": row["profile_file"].strip(),
            }
            self.order.append(i)

        for n, row in enumerate(self._read_csv("specs.csv"), start=2):        # line 1 is the header
            i, crit = row["aircraft_id"].strip(), row["criterion"].strip()
            if i not in self.aircraft:
                raise LibraryError(f"specs.csv line {n}: aircraft_id '{i}' is not in aircraft.csv")
            per = self.specs.setdefault(i, {})
            if crit in per:
                raise LibraryError(f"specs.csv line {n}: '{crit}' appears twice for '{i}'")
            value = row["value"].strip()
            per[crit] = {"group": row["group"].strip(), "value": value, "unit": row["unit"].strip(),
                         "note": row["note"].strip(), "source": row["source"].strip(),
                         "source_url": row["source_url"].strip()}
            if value not in (NOT_PUBLISHED, NOT_APPLICABLE) and not per[crit]["source"]:
                self.warnings.append(f"specs.csv line {n}: {i} / {crit} has a value but no source")

        for i in self.order:
            if i not in self.specs:
                raise LibraryError(f"aircraft '{i}' has no rows in specs.csv")
        first = self.order[0]
        self.criteria = [(v["group"], c) for c, v in self.specs[first].items()]
        expected = [c for _, c in self.criteria]
        for i in self.order[1:]:
            if list(self.specs[i]) != expected:
                raise LibraryError(f"specs.csv: '{i}' does not have the same criteria, in the same order, as '{first}'")

        for i in self.order:
            p = self.dir / self.aircraft[i]["profile_file"]
            if not p.exists():
                raise LibraryError(f"profile file {p} for '{i}' not found")
            self.profiles[i] = p.read_text(encoding="utf-8")

    # ------------------------------------------------------------------ queries
    def list_by_category(self):
        cats = {}
        for i in self.order:
            a = self.aircraft[i]
            cats.setdefault(a["category"], []).append({"id": i, "name": a["name"], "services": a["services"]})
        return [{"category": c, "aircraft": lst} for c, lst in cats.items()]

    def compare(self, ids):
        """Table data for 1 to MAX_COMPARE aircraft. Raises ValueError with a readable message."""
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise ValueError("Choose at least one aircraft.")
        ids = list(dict.fromkeys(i.strip() for i in ids))          # drop repeats, keep the order
        if len(ids) > MAX_COMPARE:
            raise ValueError(f"At most {MAX_COMPARE} aircraft can be compared at once.")
        unknown = [i for i in ids if i not in self.aircraft]
        if unknown:
            raise ValueError("Not in the aircraft library: " + ", ".join(unknown))
        groups = []
        for group, crit in self.criteria:
            row = {"criterion": crit, "label": LABELS.get(crit, crit.replace("_", " ").capitalize()),
                   "cells": [{k: self.specs[i][crit][k] for k in ("value", "unit", "note", "source", "source_url")}
                             for i in ids]}
            if not groups or groups[-1]["group"] != group:
                groups.append({"group": group, "rows": []})
            groups[-1]["rows"].append(row)
        aircraft = [{k: self.aircraft[i][k] for k in ("id", "name", "category", "services")} for i in ids]
        return {"aircraft": aircraft, "groups": groups}

    def match_names(self, text, limit=MAX_COMPARE):
        """Ids of library aircraft named in the text, in the order they appear (each once, at most `limit`).
        A longer name wins over a shorter one at the same place ("Rafale M" over "Rafale")."""
        text = text or ""
        taken, found = [], []           # taken: character spans already matched
        for _, pat, i in self._patterns:
            for m in pat.finditer(text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                found.append((m.start(), i))
        ids = []
        for _, i in sorted(found):
            if i not in ids:
                ids.append(i)
        return ids[:limit]

    def profile(self, i):
        return self.profiles[i]
