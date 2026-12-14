import numpy as np
import pytest

from polykelly import Contract, Event, Portfolio, binary


def random_portfolio(seed, n=6, corr=True):
    rng = np.random.default_rng(seed)
    evs = [
        binary(f"m{i}", rng.uniform(.2, .8), rng.uniform(.2, .8), rng.uniform(.2, .8),
               loading=rng.uniform(-.8, .8) if corr else 0.0)
        for i in range(n)
    ]
    evs.append(Event("tri", ["A", "B", "C"], [.5, .3, .2],
                     [Contract("A", ["A"], .4), Contract("not C", ["A", "B"], .75)],
                     loading=.5 if corr else 0.0))
    return Portfolio(evs), rng


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("corr", [False, True])
def test_transform_matches_brute_force(seed, corr):
    P, rng = random_portfolio(seed, corr=corr)
    v = rng.dirichlet(np.ones(P.N + 1))
    for scale in (0.3, 0.9, 0.999):
        w = v[1:] * scale
        w0 = 1 - w.sum()
        assert P.growth(w0, w) == pytest.approx(P.exact_growth(w0, w), abs=1e-8)


def test_gradient_matches_finite_difference():
    P, rng = random_portfolio(3)
    w = rng.dirichlet(np.ones(P.N + 1))[1:] * .7
    w0 = 1 - w.sum()
    f, (g0, g) = P.growth(w0, w, grad=True)
    e = 1e-6
    for j in range(P.N):
        w2 = w.copy(); w2[j] += e
        assert g[j] == pytest.approx((P.growth(w0, w2) - f) / e, rel=1e-4, abs=1e-6)
    assert g0 == pytest.approx((P.growth(w0 + e, w) - f) / e, rel=1e-4)


def test_factor_model_matches_monte_carlo():
    P, rng = random_portfolio(7)
    w = rng.dirichlet(np.ones(P.N + 1))[1:] * .6
    w0 = 1 - w.sum()
    mc = np.log(P.simulate(w0, w, n=1_000_000, seed=1))
    assert P.growth(w0, w) == pytest.approx(mc.mean(), abs=4 * mc.std() / 1000)


def test_single_bet_is_classic_kelly():
    r = Portfolio([binary("x", .6, .5)]).optimize()
    assert r.stakes["x YES"] == pytest.approx(0.2, abs=1e-6)


def test_no_edge_no_bet():
    r = Portfolio([binary("x", .5, .5), binary("y", .3, .3)]).optimize()
    assert sum(r.stakes.values()) == pytest.approx(0, abs=1e-4)


def test_two_independent_bets_known_optimum():
    # Two independent even-money bets at p=0.6: joint optimum is ~0.1907 each
    # (smaller than the single-bet 0.2), from the closed-form first-order conditions.
    r = Portfolio([binary("a", .6, .5), binary("b", .6, .5)]).optimize()
    from scipy.optimize import brentq
    # FOC for symmetric f: .36/(1+2f) - .16/(1-2f) = 0  (the win/lose cross terms cancel)
    f = brentq(lambda f: .36 / (1 + 2 * f) - .16 / (1 - 2 * f), 0, .49)
    assert r.stakes["a YES"] == pytest.approx(f, abs=1e-5)


def test_correlation_shrinks_stakes():
    evs = lambda L: [binary(f"s{i}", .55, .5, loading=L) for i in range(8)]
    ind = sum(Portfolio(evs(0)).optimize().stakes.values())
    cor = sum(Portfolio(evs(.8)).optimize().stakes.values())
    assert cor < ind * .6


def test_optimum_satisfies_kkt():
    P, _ = random_portfolio(2)
    r = P.optimize()
    assert r.converged and r.kkt_gap < 1e-3


def test_multi_outcome_beats_brute_grid():
    ev = Event("race", ["A", "B", "C", "D"], [.4, .3, .2, .1],
               [Contract("A", ["A"], .33), Contract("B", ["B"], .25)])
    P = Portfolio([ev])
    r = P.optimize()
    best = max(
        (P.exact_growth(1 - a - b, np.array([a, b])), a, b)
        for a in np.linspace(0, .5, 51) for b in np.linspace(0, .5, 51) if a + b < 1
    )
    assert r.growth >= best[0] - 1e-9


def multi_cluster_portfolio(seed):
    rng = np.random.default_rng(seed)
    evs = []
    for i in range(6):
        e = binary(f"m{i}", rng.uniform(.2, .8), rng.uniform(.2, .8), rng.uniform(.2, .8),
                   loading=rng.uniform(-.8, .8) if i < 5 else 0.0)
        e.factor = "crypto" if i < 3 else "fed"
        evs.append(e)
    evs.append(Event("tri", ["A", "B", "C"], [.5, .3, .2],
                     [Contract("A", ["A"], .4), Contract("not C", ["A", "B"], .75)],
                     loading=.6, factor="crypto"))
    return Portfolio(evs), rng


@pytest.mark.parametrize("seed", range(4))
def test_multi_cluster_transform_matches_brute_force(seed):
    P, rng = multi_cluster_portfolio(seed)
    assert P.factor_names == ["crypto", "fed"]
    v = rng.dirichlet(np.ones(P.N + 1))
    for scale in (0.4, 0.95):
        w = v[1:] * scale
        assert P.growth(1 - w.sum(), w) == pytest.approx(P.exact_growth(1 - w.sum(), w), abs=1e-8)


def test_multi_cluster_gradient_and_monte_carlo():
    P, rng = multi_cluster_portfolio(9)
    w = rng.dirichlet(np.ones(P.N + 1))[1:] * .6
    w0 = 1 - w.sum()
    f, (g0, g) = P.growth(w0, w, grad=True)
    e = 1e-6
    for j in range(P.N):
        w2 = w.copy(); w2[j] += e
        assert g[j] == pytest.approx((P.growth(w0, w2) - f) / e, rel=1e-4, abs=1e-6)
    mc = np.log(P.simulate(w0, w, n=1_000_000, seed=3))
    assert f == pytest.approx(mc.mean(), abs=4 * mc.std() / 1000)


def test_separate_factors_allow_bigger_book_than_one_shared_factor():
    def book(split):
        evs = [binary(f"s{i}", .56, .5, loading=.8) for i in range(8)]
        for i, e in enumerate(evs):
            e.factor = f"f{i % 4}" if split else "market"
        return sum(Portfolio(evs).optimize().stakes.values())
    assert book(True) > book(False) * 1.3
