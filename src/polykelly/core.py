"""Joint Kelly sizing for prediction-market portfolios.

Maximizes E[log X] (expected log wealth) over a portfolio of contracts using the
Frullani integral transform

    E[log X] = integral_0^inf (e^{-t} - E[e^{-tX}]) / t dt

following Tepelyan & Lam (2026), "Efficient Multivariate Kelly Optimization",
and extends it in two ways the paper leaves open:

1. Mutually exclusive outcomes. Contracts are grouped by event. The Laplace
   transform factorizes over events, and each event contributes a sum over its
   K outcomes, so cost is linear in K instead of 2^K.
2. Correlated events. A Gaussian factor copula: conditional on a shared factor
   Z, events are independent, so E[e^{-tX}] = E_Z[prod_e A_e(t | Z)], which we
   integrate with Gauss-Hermite quadrature.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, ndtri


@dataclass
class Contract:
    """A contract that pays $1 per share if the event lands in `pays_on`.

    price: cost per share in dollars (0 < price < 1).
    pays_on: outcome names that pay out.
    """

    label: str
    pays_on: Sequence[str]
    price: float


@dataclass
class Event:
    """A set of mutually exclusive, exhaustive outcomes.

    probs: YOUR probabilities for each outcome (must sum to 1).
    loading: exposure to its factor, in (-1, 1). 0 = independent.
        For ordered outcomes, a positive loading means the event tends to land
        on its EARLIER outcomes when the factor is low. For binary markets,
        list the "Yes" outcome first and loading > 0 means YES-correlated
        with other positive-loading events on the same factor.
    factor: name of the factor (cluster) this event loads on. Events on
        different factors are independent of each other. Defaults to one
        shared "market" factor, which reproduces the v0.1/v0.2 model.
    """

    name: str
    outcomes: Sequence[str]
    probs: Sequence[float]
    contracts: list[Contract] = field(default_factory=list)
    loading: float = 0.0
    factor: str = "market"


@dataclass
class Result:
    stakes: dict[str, float]  # fraction of bankroll per contract label
    cash: float
    growth: float  # optimal expected log growth per period
    naive_stakes: dict[str, float]  # single-bet Kelly, sized one at a time
    worst_case: float  # wealth multiple in the worst joint outcome
    converged: bool
    kkt_gap: float = 0.0  # max violation of the Kelly optimality conditions

    def summary(self, bankroll: float = 1.0) -> str:
        lines = [f"{'contract':<40} {'joint':>10} {'naive':>10}"]
        for k, v in self.stakes.items():
            n = self.naive_stakes.get(k, 0.0)
            lines.append(f"{k:<40} {v*bankroll:>10.2f} {n*bankroll:>10.2f}")
        tot = sum(self.stakes.values())
        ntot = sum(self.naive_stakes.values())
        lines.append(f"{'TOTAL STAKED':<40} {tot*bankroll:>10.2f} {ntot*bankroll:>10.2f}")
        lines.append(f"cash kept: {self.cash*bankroll:.2f}")
        lines.append(f"expected log growth: {self.growth:.5f}")
        lines.append(f"worst-case wealth multiple: {self.worst_case:.3f}")
        return "\n".join(lines)


class Portfolio:
    def __init__(self, events: Sequence[Event], factor_nodes: int = 24):
        if not events:
            raise ValueError("need at least one event")
        self.events = list(events)
        E = len(events)
        K = max(len(e.outcomes) for e in events)
        self.E, self.K = E, K

        logp = np.full((E, K), -np.inf)
        self.probs = np.zeros((E, K))
        loads = np.zeros(E)
        labels, ev_idx, R = [], [], []
        for i, ev in enumerate(events):
            p = np.asarray(ev.probs, float)
            if len(p) != len(ev.outcomes):
                raise ValueError(f"{ev.name}: probs/outcomes length mismatch")
            if np.any(p < 0) or abs(p.sum() - 1) > 1e-6:
                raise ValueError(f"{ev.name}: probs must be >= 0 and sum to 1")
            self.probs[i, : len(p)] = p
            with np.errstate(divide="ignore"):
                logp[i, : len(p)] = np.log(p)
            loads[i] = float(np.clip(ev.loading, -0.999, 0.999))
            idx = {o: j for j, o in enumerate(ev.outcomes)}
            for c in ev.contracts:
                if not 0 < c.price < 1:
                    raise ValueError(f"{c.label}: price must be in (0,1)")
                r = np.zeros(K)
                for o in c.pays_on:
                    if o not in idx:
                        raise ValueError(f"{c.label}: unknown outcome {o!r}")
                    r[idx[o]] = 1.0 / c.price  # gross payout per $1 staked
                labels.append(c.label)
                ev_idx.append(i)
                R.append(r)
        if not labels:
            raise ValueError("no contracts")
        if len(set(labels)) != len(labels):
            raise ValueError("contract labels must be unique")
        self.labels = labels
        self.ev_idx = np.array(ev_idx)
        self.R = np.array(R)  # (N, K)
        self.N = len(labels)
        self.valid = np.isfinite(logp)
        self.loads = loads

        # Independent clusters: events with nonzero loading grouped by factor name.
        names = sorted({ev.factor for ev, b in zip(events, loads) if b != 0})
        self.factor_names = names
        self.cluster = np.full(E, -1)  # -1 = independent event
        for i, ev in enumerate(events):
            if loads[i] != 0:
                self.cluster[i] = names.index(ev.factor)

        # Factor quadrature: Z ~ N(0,1)
        if np.all(loads == 0):
            z, wz = np.array([0.0]), np.array([1.0])
        else:
            z, wz = hermegauss(factor_nodes)
            wz = wz / wz.sum()
        self.z, self.wz = z, wz
        self.logP = self._conditional_logp(logp)  # (G, E, K)

    def _conditional_logp(self, logp: np.ndarray) -> np.ndarray:
        """log P(outcome k | Z=z) under the factor copula. Shape (G, E, K)."""
        G = len(self.z)
        out = np.full((G, self.E, self.K), -np.inf)
        for i in range(self.E):
            k = int(self.valid[i].sum())
            p = self.probs[i, :k]
            b = self.loads[i]
            if b == 0:
                out[:, i, :k] = np.log(np.maximum(p, 1e-300))
                continue
            cum = np.clip(np.cumsum(p)[:-1], 1e-15, 1 - 1e-15)
            tau = ndtri(cum)  # thresholds on latent Y
            s = np.sqrt(1 - b * b)
            F = ndtr((tau[None, :] - b * self.z[:, None]) / s)  # (G, k-1)
            F = np.hstack([np.zeros((G, 1)), F, np.ones((G, 1))])
            cp = np.diff(F, axis=1)
            cp[:, p == 0] = 0.0
            with np.errstate(divide="ignore"):
                out[:, i, :k] = np.log(np.maximum(cp, 0.0))
        return out

    # ------------------------------------------------------------------ core
    def _payout_matrix(self, w: np.ndarray) -> np.ndarray:
        c = np.zeros((self.E, self.K))
        np.add.at(c, self.ev_idx, w[:, None] * self.R)
        return c

    def worst_case(self, w0: float, w: np.ndarray) -> float:
        c = self._payout_matrix(w)
        c = np.where(self.valid & (self.probs > 0), c, np.inf)
        return float(w0 + c.min(axis=1).sum())

    def growth(self, w0: float, w: np.ndarray, grad: bool = False, h: float = 0.1):
        """E[log X] and optionally its gradient wrt (w0, w)."""
        c = self._payout_matrix(w)
        xmin = self.worst_case(w0, w)
        if xmin <= 0:
            return (-np.inf, None) if grad else -np.inf
        # Substitute t = e^s (dt/t = ds). The integrand is smooth in s and
        # decays at both ends, so the trapezoid rule converges exponentially.
        s = np.arange(np.log(1e-9), np.log(45.0 / min(xmin, 1.0)) + h, h)
        t = np.exp(s)  # (T,)
        # exponent[t, g, e, k] = log P(k|z_g) - t c[e,k]
        expo = self.logP[None] - t[:, None, None, None] * c[None, None]
        logA = logsumexp(expo, axis=3)  # (T, G, E)
        logw = np.log(self.wz)[None]
        indep = self.cluster < 0
        logQ = -t * w0 + logA[:, 0, indep].sum(axis=1)  # independent events: no z dependence
        Pi = np.broadcast_to(self.wz[None, :, None], logA.shape).copy()  # posterior weights over z
        for ci in range(len(self.factor_names)):
            m = self.cluster == ci
            Lg = logw + logA[:, :, m].sum(axis=2)  # (T, G)
            Lc = logsumexp(Lg, axis=1)  # (T,)
            logQ = logQ + Lc
            Pi[:, :, m] = np.exp(Lg - Lc[:, None])[:, :, None]
        integrand = np.expm1(-t) - np.expm1(logQ)
        f = h * integrand.sum()
        if not grad:
            return f
        Q = np.exp(logQ)
        S = np.exp(expo - logA[..., None])  # softmax over k
        B = np.einsum("tge,tgek->tek", Pi, S)  # (T, E, K)
        dQ_dw0 = -t * Q
        dQ_dw = -(t * Q)[:, None] * np.einsum("tnk,nk->tn", B[:, self.ev_idx, :], self.R)
        g0 = -h * dQ_dw0.sum()
        gw = -h * dQ_dw.sum(axis=0)
        return f, (g0, gw)

    def exact_growth(self, w0: float, w: np.ndarray) -> float:
        """Brute-force E[log X] by enumerating every joint outcome. Exponential."""
        import itertools

        c = self._payout_matrix(w)
        ks = [range(int(self.valid[i].sum())) for i in range(self.E)]
        P = np.exp(self.logP)  # (G, E, K)
        total = 0.0
        for combo in itertools.product(*ks):
            x = w0 + sum(c[i, k] for i, k in enumerate(combo))
            p = 1.0
            for i, k in enumerate(combo):
                if self.cluster[i] < 0:
                    p *= P[0, i, k]
            for ci in range(len(self.factor_names)):
                pg = np.ones(len(self.z))
                for i, k in enumerate(combo):
                    if self.cluster[i] == ci:
                        pg = pg * P[:, i, k]
                p *= float((pg * self.wz).sum())
            if p > 0:
                total += p * np.log(x)
        return total

    def simulate(self, w0: float, w: np.ndarray, n: int = 200_000, seed: int = 0) -> np.ndarray:
        """Monte Carlo wealth multiples, sampling the latent copula directly."""
        rng = np.random.default_rng(seed)
        c = self._payout_matrix(w)
        Zs = rng.standard_normal((max(len(self.factor_names), 1), n))
        X = np.full(n, w0)
        for i in range(self.E):
            k = int(self.valid[i].sum())
            b = self.loads[i]
            Z = Zs[self.cluster[i]] if self.cluster[i] >= 0 else 0.0
            Y = b * Z + np.sqrt(1 - b * b) * rng.standard_normal(n)
            tau = ndtri(np.clip(np.cumsum(self.probs[i, :k])[:-1], 1e-15, 1 - 1e-15))
            out = np.searchsorted(tau, Y)
            X += c[i, out]
        return X

    def naive_kelly(self) -> np.ndarray:
        """Each contract sized alone with single-bet Kelly: f = (p - q) / (1 - q)."""
        f = np.zeros(self.N)
        for j in range(self.N):
            i = self.ev_idx[j]
            p = float(self.probs[i][self.R[j] > 0].sum())
            q = 1.0 / self.R[j][self.R[j] > 0][0]
            f[j] = max(0.0, (p - q) / (1 - q))
        return f

    def optimize(self, max_iter: int = 1000) -> Result:
        """Maximize E[log X] over the simplex {cash, stakes >= 0, sum = 1}.

        Uses the scale invariance of log-optimal portfolios: for unnormalized
        v >= 0, E[log X(v / sum v)] = E[log X(v)] - log(sum v). That turns the
        simplex into a box (handled exactly by L-BFGS-B, so dead bets sit at 0)
        plus a quadratic term that pins the free scale.
        """
        n = self.N

        def obj(v):
            tot = v.sum()
            f, g = self.growth(v[0], v[1:], grad=True)
            if not np.isfinite(f):
                return 1e6, np.zeros_like(v)
            gv = np.concatenate([[g[0]], g[1]]) - 1.0 / tot
            pen = (tot - 1.0) ** 2
            return -(f - np.log(tot)) + pen, -gv + 2 * (tot - 1.0)

        v0 = np.concatenate([[0.9], np.full(n, 0.1 / n)])
        res = minimize(obj, v0, jac=True, method="L-BFGS-B",
                       bounds=[(1e-9, None)] + [(0.0, None)] * n,
                       options={"maxiter": max_iter, "gtol": 1e-9, "ftol": 1e-13})
        v = res.x / res.x.sum()
        w = np.where(v[1:] < 1e-5, 0.0, v[1:])
        w0 = 1.0 - w.sum()
        # Kelly KKT: E[R_i / X] = 1 for every held asset, <= 1 for the rest.
        _, (g0, gw) = self.growth(w0, w, grad=True)
        g = np.concatenate([[g0], gw])
        held = np.concatenate([[w0 > 1e-4], w > 0])
        gap = max(np.abs(g[held] - 1).max(), np.maximum(g[~held] - 1, 0).max(initial=0.0))
        return Result(
            stakes=dict(zip(self.labels, w.tolist())),
            cash=float(w0),
            growth=float(self.growth(w0, w)),
            naive_stakes=dict(zip(self.labels, self.naive_kelly().tolist())),
            worst_case=self.worst_case(w0, w),
            converged=bool(res.success or gap < 1e-3),
            kkt_gap=float(gap),
        )


def binary(name: str, p_yes: float, price_yes: float | None = None,
           price_no: float | None = None, loading: float = 0.0) -> Event:
    """Convenience: a Yes/No market with your P(yes) and the prices you can buy at."""
    cs = []
    if price_yes is not None:
        cs.append(Contract(f"{name} YES", ["Yes"], price_yes))
    if price_no is not None:
        cs.append(Contract(f"{name} NO", ["No"], price_no))
    return Event(name, ["Yes", "No"], [p_yes, 1 - p_yes], cs, loading)
