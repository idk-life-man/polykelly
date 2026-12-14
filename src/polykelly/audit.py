"""Audit an existing book: what your sizing implies you believe, how much risk
you are carrying, and what Kelly would hold instead."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares

from .core import Event, Portfolio
from .io import events_from_dict


@dataclass
class Book:
    events: list[Event]
    holdings: dict[str, float]  # dollars at current price, per contract label
    cash: float
    bankroll: float

    @classmethod
    def from_dict(cls, d: dict) -> "Book":
        events = [e for e in events_from_dict(d) if e.contracts]
        holdings = {k: float(v) for k, v in (d.get("holdings") or {}).items()}
        cash = float(d.get("cash", 0.0))
        bankroll = cash + sum(holdings.values())
        return cls(events, holdings, cash, bankroll)

    def weights(self, P: Portfolio) -> tuple[float, np.ndarray]:
        w = np.array([self.holdings.get(lab, 0.0) for lab in P.labels]) / self.bankroll
        return self.cash / self.bankroll, w


@dataclass
class Conviction:
    contract: str
    stake: float  # dollars
    market_p: float  # market-implied P(contract pays)
    your_p: float  # P(contract pays) under the beliefs in the book
    implied_p: float  # P(contract pays) that would make your current size Kelly-optimal


def _tilt(e: Event, theta: float, payout: np.ndarray) -> Event:
    k = len(e.outcomes)
    s = payout[:k]
    s = (s - s.mean()) / (s.std() + 1e-12)
    logp = np.log(np.maximum(np.asarray(e.probs, float), 1e-12)) + theta * s
    p = np.exp(logp - logp.max())
    return replace(e, probs=(p / p.sum()).tolist())


def implied_conviction(book: Book) -> list[Conviction]:
    """Solve for the beliefs under which your current holdings are exactly
    Kelly-optimal (event by event, holding everything else at your book beliefs).

    One parameter per event exponentially tilts that event's outcome
    probabilities toward the outcomes your holdings pay on; we solve the
    event-level Kelly first-order condition sum_j w_j (E[R_j/X] - E[1/X]) = 0.
    """
    base = Portfolio(book.events)
    w0, w = book.weights(base)
    if w0 <= 1e-9:
        raise ValueError("implied conviction needs cash > 0 (pass your idle USDC balance with --cash)")
    held_ev = sorted({int(base.ev_idx[j]) for j in range(base.N) if w[j] > 0})
    if not held_ev:
        return []
    c = base._payout_matrix(w)  # (E, K) payout of holdings per outcome

    def events_for(theta):
        evs = list(book.events)
        for t, i in zip(theta, held_ev):
            evs[i] = _tilt(book.events[i], t, c[i])
        return evs

    def resid(theta):
        P = Portfolio(events_for(theta))
        _, (g0, g) = P.growth(w0, w, grad=True)
        r = []
        for i in held_ev:
            m = (P.ev_idx == i) & (w > 0)
            r.append((w[m] * (g[m] / g0 - 1)).sum() / w[m].sum())
        return np.array(r)

    sol = least_squares(resid, np.zeros(len(held_ev)), bounds=(-25, 25), xtol=1e-10, ftol=1e-12)
    implied = Portfolio(events_for(sol.x))

    out = []
    for j, lab in enumerate(base.labels):
        if w[j] <= 0:
            continue
        i = base.ev_idx[j]
        pays = base.R[j] > 0
        mkt = 1.0 / base.R[j][pays][0]
        out.append(Conviction(lab, w[j] * book.bankroll, mkt,
                              float(base.probs[i][pays].sum()),
                              float(implied.probs[i][pays].sum())))
    return out


@dataclass
class Risk:
    bankroll: float
    invested: float
    growth: float
    worst_case: float
    p_lose_25: float
    p_lose_50: float


def risk(book: Book, n: int = 200_000, seed: int = 0) -> Risk:
    P = Portfolio(book.events)
    w0, w = book.weights(P)
    X = P.simulate(w0, w, n=n, seed=seed)
    return Risk(book.bankroll, float(w.sum() * book.bankroll), float(P.growth(w0, w)),
                P.worst_case(w0, w), float((X <= .75).mean()), float((X <= .5).mean()))


def rebalance(book: Book) -> list[tuple[str, float, float]]:
    """(contract, current $, Kelly-optimal $) under the beliefs in the book."""
    P = Portfolio(book.events)
    r = P.optimize()
    _, w = book.weights(P)
    return [(lab, w[j] * book.bankroll, r.stakes[lab] * book.bankroll) for j, lab in enumerate(P.labels)]


def format_audit(book: Book, conv: list[Conviction] | None, rk: Risk) -> str:
    L = [f"bankroll ${rk.bankroll:,.0f}   invested ${rk.invested:,.0f} ({rk.invested / rk.bankroll:.0%})",
         f"worst case: lose {1 - rk.worst_case:.0%}   P(lose 25%+) {rk.p_lose_25:.1%}   P(lose 50%+) {rk.p_lose_50:.1%}",
         f"expected log growth at book beliefs: {rk.growth:+.4f}", ""]
    if conv:
        L.append(f"{'position':<48} {'stake':>10} {'market':>7} {'implied':>8}")
        for c in sorted(conv, key=lambda c: -c.stake):
            L.append(f"{c.contract[:48]:<48} {c.stake:>10,.0f} {c.market_p:>7.1%} {c.implied_p:>8.1%}")
        L.append("")
        L.append("implied = the probability at which your current size is exactly Kelly.")
        L.append("If it's higher than you actually believe, you're over-betting that position.")
    return "\n".join(L)


def format_rebalance(rows) -> str:
    L = [f"{'contract':<48} {'now':>10} {'kelly':>10} {'trade':>10}"]
    for lab, now, tgt in rows:
        d = tgt - now
        if now < 0.5 and tgt < 0.5:
            continue
        L.append(f"{lab[:48]:<48} {now:>10,.0f} {tgt:>10,.0f} {('+' if d >= 0 else '') + format(d, ',.0f'):>10}")
    return "\n".join(L)
