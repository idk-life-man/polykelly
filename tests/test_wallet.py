import json

import numpy as np
import pytest

from polykelly import Portfolio, binary
from polykelly.audit import Book, implied_conviction, rebalance, risk
from polykelly.polymarket import build_book, import_wallet


def pos(slug, cond, title, outcome, idx, price, value, neg=False, git=None, opp=None, **kw):
    d = dict(event_slug=slug, condition_id=cond, title=title, outcome=outcome, outcome_index=idx,
             current_price=price, current_value=value, current_size=value / price,
             negative_risk=neg, group_item_title=git, opposite_outcome=opp or ("No" if idx == 0 else "Yes"),
             status="OPEN", redeemable=False)
    d.update(kw)
    return d


FRENCH = {
    "title": "Next French Presidential Election",
    "markets": [
        {"groupItemTitle": "Le Pen", "bestBid": .42, "bestAsk": .43, "active": True, "closed": False},
        {"groupItemTitle": "Bardella", "bestBid": .013, "bestAsk": .014, "active": True, "closed": False},
        {"groupItemTitle": "Philippe", "outcomePrices": '["0.30", "0.70"]', "active": True, "closed": False},
        {"groupItemTitle": "Old placeholder", "outcomePrices": '["0", "1"]', "active": True, "closed": True},
    ],
}

POSITIONS = [
    pos("fr", "c1", "Will Le Pen win?", "Yes", 0, .425, 4250, neg=True, git="Le Pen"),
    pos("fr", "c3", "Will Philippe win?", "No", 1, .70, 700, neg=True, git="Philippe"),
    pos("cf", "c9", "Ceasefire holds through Dec?", "Yes", 0, .89, 890, git="December 31"),
    pos("btc", "c7", "BTC above 120k on Dec 31?", "No", 1, .80, 800),
    pos("old", "c8", "Resolved thing", "Yes", 0, .9995, 999.5),
    pos("x", "c6", "Redeemable", "Yes", 0, .5, 10, redeemable=True),
]


def test_build_book_maps_negrisk_and_binary():
    b = build_book(POSITIONS, {"fr": FRENCH}, cash=1000, wallet="0xabc")
    names = {e["name"]: e for e in b["events"]}
    fr = names["Next French Presidential Election"]
    assert fr["outcomes"] == ["Le Pen", "Bardella", "Philippe", "Other"]  # closed market dropped, remainder -> Other
    assert sum(fr["probs"]) == pytest.approx(1)
    assert fr["probs"][0] == pytest.approx(.425, abs=1e-6)
    no_phil = next(c for c in fr["contracts"] if "Philippe" in c["label"])
    assert no_phil["pays_on"] == ["Le Pen", "Bardella", "Other"]
    btc = names["BTC above 120k on Dec 31?"]
    assert btc["outcomes"] == ["Yes", "No"] and btc["probs"][0] == pytest.approx(.2)
    assert b["cash"] == pytest.approx(1000 + 999.5)  # near-certain position counted as cash
    assert len(b["skipped"]) == 2
    assert b["bankroll"] == pytest.approx(b["cash"] + 4250 + 700 + 890 + 800)
    Book.from_dict(json.loads(json.dumps(b)))  # round-trips through JSON and the loader


def test_import_wallet_paginates():
    pages = [
        {"data": POSITIONS[:3], "pagination": {"has_more": True, "next_cursor": "n1"}},
        {"data": POSITIONS[3:], "pagination": {"has_more": False}},
    ]
    calls = []

    def fake_get(url, params):
        calls.append((url, dict(params)))
        if url.endswith("/positions"):
            return pages[0] if params.get("cursor") is None else pages[1]
        return [FRENCH]

    b = import_wallet("0xabc", cash=0, get=fake_get)
    assert len([c for c in calls if c[0].endswith("/positions")]) == 2
    assert calls[1][1]["cursor"] == "n1"
    assert len(b["events"]) == 3


@pytest.mark.parametrize("loading", [0.0, 0.6])
def test_implied_conviction_recovers_true_beliefs(loading):
    # Build the Kelly-optimal book for known beliefs, then hand the audit only
    # the market prices and the holdings. It should recover the beliefs.
    truth = {"a": (.62, .50), "b": (.40, .30), "c": (.75, .70)}
    evs = [binary(k, p, q, loading=loading) for k, (p, q) in truth.items()]
    r = Portfolio(evs).optimize()
    bank = 1000.0
    holdings = {k: v * bank for k, v in r.stakes.items()}
    mkt = [binary(k, q, q, loading=loading) for k, (p, q) in truth.items()]
    book = Book(mkt, holdings, cash=r.cash * bank, bankroll=bank)
    conv = {c.contract: c for c in implied_conviction(book)}
    for k, (p, q) in truth.items():
        c = conv[f"{k} YES"]
        assert c.market_p == pytest.approx(q)
        assert c.implied_p == pytest.approx(p, abs=2e-4)


def test_rebalance_and_risk_run_on_imported_book():
    b = build_book(POSITIONS, {"fr": FRENCH}, cash=1000)
    for e in b["events"]:  # pretend the user edited beliefs: tilt toward what they hold
        if e["outcomes"][0] == "Le Pen":
            e["probs"] = [.5, .01, .2, .29]
    book = Book.from_dict(b)
    rk = risk(book, n=20000)
    assert 0 < rk.worst_case < 1 and 0 <= rk.p_lose_50 <= rk.p_lose_25 <= 1
    rows = rebalance(book)
    assert {r[0] for r in rows} == set(book.holdings)
    tgt = dict((r[0], r[2]) for r in rows)
    assert tgt["Next French Presidential Election: Le Pen Yes"] > 0  # edge on Le Pen after the edit


def test_labels_carry_event_context():
    b = build_book(POSITIONS, {"fr": FRENCH}, cash=1000)
    labels = set(b["holdings"])
    assert "Next French Presidential Election: Le Pen Yes" in labels
    assert "Next French Presidential Election: Philippe No" in labels
    assert "Ceasefire holds through Dec Yes" in labels  # binary: market question, no "Will"/"?"
    assert "BTC above 120k on Dec 31 No" in labels
    skipped = {s["position"] for s in build_book(POSITIONS, {}, cash=0)["skipped"]}  # no event data -> question as context
    assert "Le Pen win Yes" in skipped
