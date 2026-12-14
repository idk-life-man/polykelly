"""MCP server: lets Claude (or any MCP client) size a prediction-market portfolio.

    {"mcpServers": {"polykelly": {"command": "polykelly-mcp"}}}
"""
from __future__ import annotations

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from .core import Portfolio
from .io import events_from_dict
from .report import compare

mcp = _Server("polykelly")


@mcp.tool()
def size_portfolio(events: list[dict], bankroll: float = 1000.0) -> dict:
    """Joint Kelly stakes for correlated prediction-market bets.

    Each event: {"name", "outcomes": [...], "probs": [your probabilities],
    "loading": factor exposure in (-1, 1), 0 = independent,
    "contracts": [{"label", "pays_on": [outcome names], "price": 0-1}]}.
    Returns dollar stakes, plus naive one-at-a-time Kelly for comparison.
    """
    r = Portfolio(events_from_dict({"events": events})).optimize()
    return {
        "stakes": {k: round(v * bankroll, 2) for k, v in r.stakes.items()},
        "cash": round(r.cash * bankroll, 2),
        "expected_log_growth": r.growth,
        "naive_stakes": {k: round(v * bankroll, 2) for k, v in r.naive_stakes.items()},
        "worst_case_wealth_multiple": r.worst_case,
    }


@mcp.tool()
def compare_methods(events: list[dict], bankroll: float = 1000.0) -> list[dict]:
    """Naive Kelly vs independent joint Kelly vs correlated joint Kelly, scored
    under the correlated model: total staked, true log growth, P(lose 50%)."""
    return [
        {"method": s.name, "total_staked": round(s.total_staked * bankroll, 2),
         "log_growth": s.growth, "p_lose_50pct": s.p_half_loss, "p_lose_25pct": s.p_quarter_loss}
        for s in compare(events_from_dict({"events": events}))
    ]


@mcp.tool()
def audit_polymarket_wallet(wallet: str, cash: float = 0.0) -> dict:
    """Pull a Polymarket wallet's open positions and audit them.

    Returns the book (edit `probs`/`loading` and pass it to rebalance_book),
    risk stats, and implied conviction: the probability at which each current
    position size would be exactly Kelly-optimal. Pass idle USDC as `cash`.
    """
    from .audit import Book, implied_conviction, risk
    from .polymarket import import_wallet

    d = import_wallet(wallet, cash=cash)
    book = Book.from_dict(d)
    out = {"book": d}
    if book.holdings:
        rk = risk(book)
        out["risk"] = rk.__dict__
        if book.cash > 0:
            out["implied_conviction"] = [c.__dict__ for c in implied_conviction(book)]
    return out


@mcp.tool()
def rebalance_book(book: dict) -> list[dict]:
    """Current vs Kelly-optimal dollars per position, under the beliefs in `book`
    (a book from audit_polymarket_wallet with probs edited to your view)."""
    from .audit import Book, rebalance

    return [{"contract": c, "now": round(n, 2), "kelly": round(k, 2), "trade": round(k - n, 2)}
            for c, n, k in rebalance(Book.from_dict(book))]


def main():
    mcp.run()


if __name__ == "__main__":
    main()
