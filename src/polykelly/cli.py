"""polykelly command line.

    polykelly solve portfolio.json          # optimal stakes
    polykelly compare portfolio.json        # naive vs independent vs correlated
    polykelly import 0xWALLET --cash 500    # pull a Polymarket wallet into book.json and audit it
    polykelly audit book.json               # implied conviction + risk of current holdings
    polykelly rebalance book.json           # current vs Kelly-optimal, after you edit beliefs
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
    p = sub.add_parser("import", help="import a Polymarket wallet")
    p.add_argument("wallet")
    p.add_argument("--cash", type=float, default=0.0, help="idle USDC not in positions")
    p.add_argument("-o", "--out", default="book.json")
    for name in ("audit", "rebalance"):
        p = sub.add_parser(name)
        p.add_argument("book", help="book JSON from `polykelly import`")
    a = ap.parse_args(argv)

    if a.cmd in ("import", "audit", "rebalance"):
        return _book_cmd(a)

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


def _book_cmd(a) -> int:
    from pathlib import Path

    from .audit import Book, format_audit, format_rebalance, implied_conviction, rebalance, risk

    if a.cmd == "import":
        from .polymarket import import_wallet

        d = import_wallet(a.wallet, cash=a.cash)
        Path(a.out).write_text(json.dumps(d, indent=2))
        print(f"wrote {a.out}: {len(d['events'])} events, {len(d['holdings'])} positions, "
              f"{len(d['skipped'])} skipped (resolved or near-certain)\n")
    else:
        d = json.loads(Path(a.book).read_text())
    book = Book.from_dict(d)
    if not book.holdings:
        print("no open positions to analyze")
        return 0
    if a.cmd == "rebalance":
        print(format_rebalance(rebalance(book)))
        return 0
    conv = None
    if book.cash > 0:
        conv = implied_conviction(book)
    print(format_audit(book, conv, risk(book)))
    if book.cash <= 0:
        print("\n(pass --cash with your idle USDC balance to see implied conviction)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
