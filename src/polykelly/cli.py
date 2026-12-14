"""polykelly command line.

    polykelly solve portfolio.json          # optimal stakes
    polykelly compare portfolio.json        # naive vs independent vs correlated
"""
from __future__ import annotations

import argparse
import json
import sys

from .core import Portfolio
from .io import load
from .report import compare, format_comparison


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="polykelly", description="Correlated Kelly sizing for prediction markets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("solve", "compare"):
        p = sub.add_parser(name)
        p.add_argument("portfolio", help="path to portfolio JSON")
        p.add_argument("--bankroll", type=float, default=None, help="override bankroll in the file")
        p.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args(argv)

    events, bankroll = load(a.portfolio)
    if a.bankroll is not None:
        bankroll = a.bankroll

    if a.cmd == "solve":
        r = Portfolio(events).optimize()
        if a.json:
            print(json.dumps({
                "stakes": {k: v * bankroll for k, v in r.stakes.items()},
                "cash": r.cash * bankroll, "log_growth": r.growth,
                "naive_stakes": {k: v * bankroll for k, v in r.naive_stakes.items()},
                "worst_case_multiple": r.worst_case, "converged": r.converged,
            }, indent=2))
        else:
            print(r.summary(bankroll))
    else:
        stats = compare(events)
        if a.json:
            print(json.dumps([s.__dict__ for s in stats], indent=2))
        else:
            print(format_comparison(stats, bankroll))
    return 0


if __name__ == "__main__":
    sys.exit(main())
