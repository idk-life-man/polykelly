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

Tools: `size_portfolio` and `compare_methods`. Ask your agent: "I think these 5 markets are mispriced and they're correlated. How much should I put on each?"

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
- v0.1 uses a single shared factor. Multi-factor (e.g. separate "election" and "crypto" clusters) is next.
- Fees and slippage are not modeled. Use your effective fill price.
- Not financial advice.

## Roadmap

- [ ] Paste a Polymarket wallet and import positions automatically
- [ ] Multi-factor copula, and correlations estimated from historical price co-movement
- [ ] Fractional Kelly and drawdown constraints
- [ ] Web demo

MIT licensed. Built by [@ashtoashhh](https://x.com/ashtoashhh).
