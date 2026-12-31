from dataclasses import dataclass, replace
from euler_trade.backtest.engine import BacktestConfig, BacktestSummary, run_backtest
from euler_trade.strategy.policy import Action, TradeIntent


@dataclass(frozen=True)
class BenchmarkReport:
    strategy: BacktestSummary
    buy_and_hold: BacktestSummary
    excess_return_pct: float
    drawdown_diff_pct: float


def compare_with_buy_and_hold(
    prices: list[float],
    intents: list[TradeIntent],
    config: BacktestConfig = BacktestConfig(),
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    atr: list[float] | None = None,
) -> BenchmarkReport:
    strategy_summary = run_backtest(prices, intents, config, opens, highs, lows, atr)

    bh_intents = [TradeIntent(Action.BUY, 1.0, "buy_and_hold") for _ in prices]
    bh_summary = run_backtest(prices, bh_intents, replace(config, stop_atr_mult=None), opens)

    excess_return = round(strategy_summary.total_return_pct - bh_summary.total_return_pct, 4)
    drawdown_diff = round(strategy_summary.max_drawdown_pct - bh_summary.max_drawdown_pct, 4)

    return BenchmarkReport(
        strategy=strategy_summary,
        buy_and_hold=bh_summary,
        excess_return_pct=excess_return,
        drawdown_diff_pct=drawdown_diff,
    )
