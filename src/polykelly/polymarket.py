"""Import a Polymarket wallet into a polykelly book.

Uses Polymarket's public, unauthenticated APIs:
  Data API v2   GET https://data-api.polymarket.com/v2/positions?user=<wallet>
  Gamma API     GET https://gamma-api.polymarket.com/events?slug=<event_slug>

Mapping:
- Negative-risk events (one winner among many, e.g. "Next French Presidential
  Election") become ONE multi-outcome Event. Holding YES on a candidate pays on
  that candidate; holding NO pays on every other outcome.
- Everything else becomes one binary Event per market (condition).
- Default beliefs are the market's own prices. Edit `probs` and `loading` in the
  book file to express your view; with market beliefs, optimal Kelly is to hold
  nothing, so `rebalance` only says something after you edit.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections import defaultdict

DATA_API = "https://data-api.polymarket.com/v2"
GAMMA_API = "https://gamma-api.polymarket.com"
MIN_P, MAX_P = 0.002, 0.998  # treat prices outside this as already decided
UA = {"User-Agent": "polykelly (+https://github.com/idk-life-man/polykelly)"}


def _get(url: str, params: dict) -> object:
    q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    req = urllib.request.Request(f"{url}?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def fetch_positions(wallet: str, get=_get) -> list[dict]:
    out, cursor = [], None
    for _ in range(50):  # hard cap on pages
        page = get(f"{DATA_API}/positions", {"user": wallet, "status": "OPEN", "limit": 100, "cursor": cursor})
        out.extend(page.get("data", []))
        pag = page.get("pagination") or {}
        cursor = pag.get("next_cursor")
        if not pag.get("has_more") or not cursor:
            break
    return out


def fetch_event(slug: str, get=_get) -> dict | None:
    evs = get(f"{GAMMA_API}/events", {"slug": slug})
    return evs[0] if evs else None


def _price(m: dict) -> float:
    bid, ask = m.get("bestBid"), m.get("bestAsk")
    if bid and ask and 0 < bid <= ask < 1:
        return (bid + ask) / 2
    prices = m.get("outcomePrices")
    if isinstance(prices, str):
        prices = json.loads(prices)
    return float(prices[0]) if prices else float(m.get("lastTradePrice") or 0)


def _short(text: str, n: int = 40) -> str:
    text = re.sub(r"^will\s+", "", text.strip().rstrip("?"), flags=re.I)
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0]
    return (cut or text[:n]) + "..."


def _label(p: dict, event_title: str | None = None) -> str:
    """Contract label. Outcomes of multi-outcome events get their event as context,
    so 'Philippe No' reads as 'French election: Philippe No'."""
    group = p.get("group_item_title")
    if group:
        if event_title:
            base = f"{_short(event_title)}: {group}"
        else:  # no event data: the market question already carries the context
            base = _short(p.get("title") or group, 60)
    else:
        base = p.get("title") or p["condition_id"][:10]
    return f"{base} {p['outcome']}".strip()


def build_book(positions: list[dict], events_by_slug: dict[str, dict], cash: float = 0.0,
               wallet: str | None = None) -> dict:
    """Turn raw positions + gamma events into a book dict (see io.events_from_dict)."""
    events, holdings, skipped = [], {}, []
    settled_value = 0.0
    used_labels: set[str] = set()

    def uniq(label: str) -> str:
        base, i = label, 2
        while label in used_labels:
            label, i = f"{base} ({i})", i + 1
        used_labels.add(label)
        return label

    live = []
    for p in positions:
        if p.get("status", "OPEN") != "OPEN" or p.get("redeemable"):
            skipped.append((_label(p), "resolved"))
            continue
        price = float(p["current_price"])
        if not MIN_P < price < MAX_P:
            settled_value += float(p.get("current_value") or 0)
            skipped.append((_label(p), f"price {price:.3f}, treated as settled cash"))
            continue
        live.append(p)

    by_event = defaultdict(list)
    for p in live:
        key = p["event_slug"] if p.get("negative_risk") else f"cond:{p['condition_id']}"
        by_event[key].append(p)

    for key, ps in by_event.items():
        if key.startswith("cond:"):  # one market; may hold both sides
            p0 = ps[0]
            yes_idx = 0
            names = [None, None]
            names[p0["outcome_index"]] = p0["outcome"]
            names[1 - p0["outcome_index"]] = p0.get("opposite_outcome") or ("No" if p0["outcome_index"] == 0 else "Yes")
            held_p = float(p0["current_price"])
            p_first = held_p if p0["outcome_index"] == yes_idx else 1 - held_p
            title = p0.get("title") or names[0]
            contracts = []
            for p in ps:
                lab = uniq(f"{_short(title, 60)} {p['outcome']}")
                contracts.append({"label": lab, "pays_on": [p["outcome"]], "price": float(p["current_price"])})
                holdings[lab] = holdings.get(lab, 0.0) + float(p["current_value"])
            first_token = p0.get("token_id") if p0["outcome_index"] == 0 else p0.get("opposite_token_id")
            events.append({"name": title, "outcomes": names, "probs": [round(p_first, 6), round(1 - p_first, 6)],
                           "loading": 0.0, "factor": "market", "contracts": contracts,
                           "event_slug": p0.get("event_slug"), "condition_id": p0.get("condition_id"),
                           "token_id": first_token})
            continue

        ev = events_by_slug.get(key)
        markets = [m for m in (ev or {}).get("markets", []) if m.get("active", True) and not m.get("closed")]
        ev_title = (ev or {}).get("title")
        if not markets:
            for p in ps:
                skipped.append((_label(p, ev_title), "event data unavailable"))
            continue
        outs, probs = [], []
        for m in markets:
            name = m.get("groupItemTitle") or m.get("question")
            outs.append(name)
            probs.append(max(_price(m), 0.0))
        s = sum(probs)
        if s < 0.999:
            outs.append("Other")
            probs.append(1 - s)
        else:
            probs = [x / s for x in probs]
        contracts = []
        for p in ps:
            target = p.get("group_item_title")
            if target not in outs:
                skipped.append((_label(p, ev_title), "outcome not in active event markets"))
                continue
            pays = [target] if p["outcome_index"] == 0 else [o for o in outs if o != target]
            lab = uniq(_label(p, ev_title))
            contracts.append({"label": lab, "pays_on": pays, "price": float(p["current_price"])})
            holdings[lab] = holdings.get(lab, 0.0) + float(p["current_value"])
        if contracts:
            events.append({"name": ev.get("title", key), "outcomes": outs,
                           "probs": [round(x, 6) for x in probs], "loading": 0.0,
                           "contracts": contracts, "event_slug": key})

    # renormalize any rounding drift
    for e in events:
        tot = sum(e["probs"])
        e["probs"] = [x / tot for x in e["probs"]]

    return {
        "source": {"wallet": wallet, "platform": "polymarket"},
        "cash": float(cash) + settled_value,
        "bankroll": float(cash) + settled_value + sum(holdings.values()),
        "note": "probs default to market prices. Edit them (and loading) to your beliefs, then run `polykelly rebalance`.",
        "holdings": holdings,
        "events": events,
        "skipped": [{"position": a, "reason": b} for a, b in skipped],
    }


def import_wallet(wallet: str, cash: float = 0.0, get=_get) -> dict:
    positions = fetch_positions(wallet, get=get)
    slugs = {p["event_slug"] for p in positions if p.get("negative_risk") and p.get("event_slug")}
    events = {}
    for s in slugs:
        ev = fetch_event(s, get=get)
        if ev:
            events[s] = ev
    return build_book(positions, events, cash=cash, wallet=wallet)
