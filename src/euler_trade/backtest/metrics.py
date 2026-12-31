import math
from statistics import mean, stdev

from euler_trade.backtest.trade_log import Trade


def compute_metrics(equity: list[float], trades: list[Trade], periods_per_year: float = 252.0) -> dict:
    """Az equity első eleme a kezdőtőke. Nem számítható érték: None."""
    r = [b / a - 1 for a, b in zip(equity, equity[1:])]
    ann = math.sqrt(periods_per_year)
    sd = stdev(r) if len(r) > 1 else 0.0
    downside = math.sqrt(mean(min(x, 0.0) ** 2 for x in r)) if r else 0.0
    closed = [t.net_pnl for t in trades if t.exit_step is not None]
    wins = sum(p for p in closed if p > 0)
    losses = -sum(p for p in closed if p < 0)
    return {
        "sharpe": mean(r) / sd * ann if sd > 0 else None,
        "sortino": mean(r) / downside * ann if downside > 0 else None,
        "win_rate": sum(p > 0 for p in closed) / len(closed) if closed else None,
        "profit_factor": wins / losses if losses > 0 else None,
        "avg_trade": mean(closed) if closed else None,
        "closed_trades": len(closed),
    }


def format_metrics(m: dict) -> str:
    def f(v, spec=".2f"):
        return "n/a" if v is None else format(v, spec)

    text = (
        f"Sharpe: {f(m['sharpe'])} | Sortino: {f(m['sortino'])} | "
        f"Nyerő arány: {f(m['win_rate'], '.0%')} | Profit factor: {f(m['profit_factor'])} | "
        f"Átlagos kötés: {f(m['avg_trade'])} | Lezárt kötések: {m['closed_trades']}"
    )
    if m["closed_trades"] < 30:
        text += " (kevés kötés, a mutatók bizonytalanok)"
    return text
