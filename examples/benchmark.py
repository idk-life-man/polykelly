"""Time one objective+gradient evaluation and a full solve at various sizes.

Brute force needs 2^N joint outcomes per evaluation; the transform is linear in N.
"""
import time

import numpy as np

from polykelly import Portfolio, binary


def make(n, loading, seed=0):
    rng = np.random.default_rng(seed)
    evs = []
    for i in range(n):
        q = rng.uniform(.1, .9)
        p = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + rng.normal(0, .3))))
        evs.append(binary(f"m{i}", p, q, loading=loading))
    return Portfolio(evs)


print(f"{'N':>5} {'loading':>8} {'eval (ms)':>10} {'solve (s)':>10} {'2^N outcomes':>14}")
for n in (20, 50, 100, 200):
    for L in (0.0, 0.6):
        P = make(n, L)
        w = np.full(n, 0.5 / n)
        t = time.perf_counter()
        for _ in range(5):
            P.growth(0.5, w, grad=True)
        ev = (time.perf_counter() - t) / 5 * 1000
        t = time.perf_counter()
        P.optimize(max_iter=300)
        print(f"{n:>5} {L:>8} {ev:>10.1f} {time.perf_counter() - t:>10.2f} {2.0**n:>14.2e}")
