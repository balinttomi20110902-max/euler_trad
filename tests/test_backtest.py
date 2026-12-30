from euler_trade.backtest.engine import BacktestConfig, run_backtest
from euler_trade.strategy.policy import Action, TradeIntent


def test_backtest_deducts_costs_and_tracks_drawdown():
    prices = [100.0, 102.0, 101.0, 104.0]
    intents = [
        TradeIntent(Action.BUY, 0.5, "entry"),
        TradeIntent(Action.BUY, 0.5, "hold"),
        TradeIntent(Action.FLAT, 0.0, "exit"),
        TradeIntent(Action.FLAT, 0.0, "flat"),
    ]
    summary = run_backtest(prices, intents, BacktestConfig(initial_capital=10_000.0))

    assert summary.trade_count == 2
    assert summary.total_costs_paid > 0
    assert summary.max_drawdown_pct > 0
    assert len(summary.points) == 3
