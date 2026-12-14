# polykelly

**Correlated Kelly sizing for prediction-market portfolios.**

Every Kelly calculator sizes each bet alone. Real Polymarket and Kalshi portfolios are full of bets that move together: state-level election markets, BTC price ladders, every outcome of the same event. Sizing them one at a time over-bets you, sometimes into negative expected growth.

polykelly finds the stakes that maximize long-run growth for the **whole portfolio at once**, with correlation and mutually exclusive outcomes handled directly.

![naive vs independent vs correlated Kelly](assets/swing_states.png)

Seven markets, each about 6 points underpriced, all driven by one shared factor. Sizing them one at a time, or with joint Kelly that assumes independence, stakes $777 to $859 out of $1,000. Under the correlation you actually believe, that has **negative** expected log growth and a 26% chance of losing half your bankroll in one shot. polykelly stakes $211, and the worst case is a 21% loss.

## Install

```bash
pip install git+https://github.com/idk-life-man/polykelly
# with the MCP server:
pip install "polykelly[mcp] @ git+https://github.com/idk-life-man/polykelly"
```

## Audit your Polymarket wallet (v0.2)

```bash
polykelly import 0xYOUR_WALLET --cash 800   # cash = idle USDC not in positions
```

```
bankroll $6,000   invested $5,200 (87%)
worst case: lose 87%   P(lose 25%+) 38.7%   P(lose 50%+) 7.3%

position                                              stake  market  implied
Le Pen Yes                                            1,800   42.5%    61.0%
Ceasefire holds through Dec? Yes                      1,200   89.0%    92.0%
Fed cuts in January? No                                 900   78.0%    82.4%
BTC above 120k on Dec 31? Yes                           700   35.0%    45.9%
BTC above 110k on Dec 31? Yes                           600   55.0%    64.3%
```

**Implied conviction** is the probability at which your current size would be exactly Kelly-optimal, given everything else you hold. Your $1,800 on Le Pen only makes sense if you think she wins about 61%, while the market says 42.5%. If you don't actually believe 61%, you're over-betting. (Output above is from `examples/sample_book.json`.)

`import` writes `book.json` with every open position:
- Negative-risk events (one winner among many) become a single multi-outcome event, so YES on one candidate and NO on another are sized together correctly.
- Everything else becomes a binary event.
- `probs` default to market prices. Edit them to your beliefs, set `loading` on markets that move together, then:

```bash
polykelly audit book.json       # re-run the audit offline
polykelly rebalance book.json   # current $ vs Kelly-optimal $, per position
```

It only reads public data (Polymarket Data API v2 and Gamma API). No keys, no wallet connection, nothing is signed.

## Correlations from real data (v0.3)

Every event can sit on its own factor. Events on different factors are independent, so the model is a set of separate clusters instead of one global driver. That matches what Polymarket actually looks like: [polyfactors](https://github.com/idk-life-man/polyfactors) finds the biggest factor explains about 3% of moves, with a handful of real clusters such as a crypto plus "AI bubble" risk-off group.

```bash
polyfactors scan -o scan.json
polyfactors apply scan.json book.json   # sets "factor" and "loading" on matching markets
polykelly rebalance book.json
```

Or set it by hand in the book: `"factor": "risk-off", "loading": 0.6`. Without a `factor`, events share one "market" factor, which is the v0.1/v0.2 behaviour.

The calculation stays cheap. Conditional on each cluster's factor, events are independent, so the Laplace transform becomes a product over clusters of one-dimensional Gauss-Hermite integrals, never a G^C grid.

## Use

```bash
polykelly solve examples/swing_states.json     # optimal stakes vs naive
polykelly compare examples/swing_states.json   # naive vs independent vs correlated
```

```python
from polykelly import Portfolio, Event, Contract, binary

p = Portfolio([
    binary("A wins PA", p_yes=0.56, price_yes=0.50, loading=0.85),
    binary("A wins MI", p_yes=0.58, price_yes=0.52, loading=0.85),
    Event("Fed decision", ["cut", "hold", "hike"], [0.55, 0.40, 0.05],
          [Contract("cut", ["cut"], 0.48), Contract("no hike", ["cut", "hold"], 0.93)]),
])
r = p.optimize()
print(r.summary(bankroll=1000))
```

**Inputs are your beliefs.** Kelly needs your probabilities, not the market's. `probs` are what you think, `price` is what you can buy at, and `loading` (from -1 to 1) is how strongly an event moves with the shared factor. 0 means independent, and a negative loading means it moves against the others.

### MCP (Claude, Cursor, any MCP client)

```json
{ "mcpServers": { "polykelly": { "command": "polykelly-mcp" } } }
```

Tools: `size_portfolio`, `compare_methods`, `audit_polymarket_wallet` and `rebalance_book`. Ask your agent: "I think these 5 markets are mispriced and they're correlated. How much should I put on each?"

## How it works

Kelly maximizes **E[log X]**, where X is wealth after the bets resolve. With N binary bets there are 2^N joint outcomes, so brute force dies around N = 25.

Following [Tepelyan & Lam (2026)](https://arxiv.org/abs/2604.24723), polykelly rewrites the objective with the Frullani identity:

```
E[log X] = ∫₀^∞ (e^(-t) - E[e^(-tX)]) / t  dt
```

E[e^(-tX)] is the Laplace transform of wealth. When bets are independent it factorizes into a product, so each evaluation is linear in N. The paper assumes independence throughout and leaves dependence as future work. polykelly adds two extensions:

1. **Mutually exclusive outcomes, exactly.** Contracts are grouped by event, and each event contributes Σₖ πₖ·e^(-t·cₖ), where πₖ is your probability of outcome k and cₖ is the portfolio payout if k happens. An event with K outcomes costs K terms, not 2^K. YES, NO and "any of these outcomes" contracts on the same event are handled together.
2. **Correlated events, through a Gaussian factor copula.** Each event is driven by a latent Y = β·Z + √(1-β²)·ε, where β is the loading and Z is the shared factor. Conditional on Z the events are independent, so the transform becomes E_Z[∏ₑ Aₑ(t | Z)], integrated with Gauss-Hermite quadrature. Each event's marginal probabilities are preserved exactly.

The integral is done in log-t space with the trapezoid rule, which converges exponentially for this integrand, using an analytic gradient. The optimizer uses the scale invariance of log-optimal portfolios to turn the simplex constraint into simple bounds, solves with L-BFGS-B, and reports the Kelly KKT gap (E[Rᵢ/X] = 1 for every held position) so you can see that it actually converged.

## Validation

`pytest` checks:
- the transform against brute-force enumeration (agreement to 1e-8, independent and correlated, including near-ruin portfolios)
- the analytic gradient against finite differences
- the factor model against 1M-draw Monte Carlo sampled directly from the latent copula
- closed-form optima (single-bet Kelly, two independent bets) and a grid search on multi-outcome events
- implied conviction: build the Kelly-optimal book for known beliefs, give the audit only market prices and holdings, and it recovers the beliefs (to 2e-4, independent and correlated)
- wallet import: negative-risk grouping, settled and redeemable positions, cursor pagination
- multi-cluster model against brute force (1e-8), finite differences and 1M-draw Monte Carlo

## Speed

On a 2-core cloud VM, with one objective+gradient evaluation and a full solve:

| N bets | loading | eval | solve | brute-force outcomes |
|---:|---:|---:|---:|---:|
| 20 | 0 | 0.5 ms | 0.02 s | 1e6 |
| 50 | 0.6 | 16 ms | 1.0 s | 1e15 |
| 200 | 0 | 2.8 ms | 3.1 s | 1e60 |
| 200 | 0.6 | 90 ms | 8.4 s | 1e60 |

Reproduce with `python examples/benchmark.py`.

## Limits (read before betting)

- Garbage beliefs in, garbage sizes out. Kelly is extremely sensitive to probability error, so most people should bet a fraction (¼ to ½) of what it says.
- Fees and slippage are not modeled. Imported positions are marked at the current mid price.
- Implied conviction tilts one event at a time while holding your other beliefs fixed. It needs `--cash` greater than 0.
- Not financial advice.

## Roadmap

- [x] Paste a Polymarket wallet and import positions automatically (v0.2)
- [ ] Treat strike ladders (BTC above 110k / 120k) as one ordered event instead of correlated binaries
- [x] Multi-factor copula, with correlations estimated from price history via polyfactors (v0.3)
- [ ] Fractional Kelly and drawdown constraints
- [ ] Web demo

MIT licensed. Built by [@ashtoashhh](https://x.com/ashtoashhh).
