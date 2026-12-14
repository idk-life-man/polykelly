"""Load portfolios from JSON."""
from __future__ import annotations

import json
from pathlib import Path

from .core import Contract, Event


def events_from_dict(d: dict) -> list[Event]:
    evs = []
    for e in d["events"]:
        cs = [Contract(c["label"], c["pays_on"], float(c["price"])) for c in e.get("contracts", [])]
        evs.append(Event(e["name"], e["outcomes"], [float(p) for p in e["probs"]], cs,
                         float(e.get("loading", 0.0)), str(e.get("factor", "market"))))
    return evs


def load(path: str | Path) -> tuple[list[Event], float]:
    d = json.loads(Path(path).read_text())
    return events_from_dict(d), float(d.get("bankroll", 1.0))
