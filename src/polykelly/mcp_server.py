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


def main():
    mcp.run()


if __name__ == "__main__":
    main()
