"""Compare sizing methods under the correlated model you believe is true."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .core import Event, Portfolio


@dataclass
class MethodStats:
    name: str
    total_staked: float
    growth: float  # true expected log growth (under your correlated beliefs)
    p_half_loss: float  # P(lose at least half the bankroll in one period)
    p_quarter_loss: float  # P(lose at least 25%)
    stakes: dict


def compare(events: list[Event], n_sims: int = 200_000, seed: int = 0) -> list[MethodStats]:
    true = Portfolio(events)
    indep = Portfolio([replace(e, loading=0.0) for e in events])

    joint = true.optimize()
    ind = indep.optimize()
    naive = true.naive_kelly()
    if naive.sum() > 1:  # naive Kelly can stake >100% of bankroll; cap it
        naive = naive / naive.sum() * 0.999

    out = []
    for name, w in [
        ("naive (one bet at a time)", naive),
        ("joint Kelly, assumes independence", np.array(list(ind.stakes.values()))),
        ("joint Kelly, correlated (polykelly)", np.array(list(joint.stakes.values()))),
    ]:
        w0 = 1 - w.sum()
        X = true.simulate(w0, w, n=n_sims, seed=seed)
        out.append(MethodStats(
            name=name,
            total_staked=float(w.sum()),
            growth=float(true.growth(w0, w)) if true.worst_case(w0, w) > 0 else float("-inf"),
            p_half_loss=float((X <= 0.5).mean()),
            p_quarter_loss=float((X <= 0.75).mean()),
            stakes=dict(zip(true.labels, w.tolist())),
        ))
    return out


def format_comparison(stats: list[MethodStats], bankroll: float = 1.0) -> str:
    lines = [f"{'method':<38} {'staked':>9} {'log-growth':>11} {'P(-50%)':>8} {'P(-25%)':>8}"]
    for s in stats:
        lines.append(f"{s.name:<38} {s.total_staked*bankroll:>9.2f} {s.growth:>11.4f} "
                     f"{s.p_half_loss:>8.1%} {s.p_quarter_loss:>8.1%}")
    return "\n".join(lines)
