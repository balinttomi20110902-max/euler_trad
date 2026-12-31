import pytest

from euler_trade.backtest.engine import BacktestConfig, run_backtest
from euler_trade.strategy.policy import Action, TradeIntent

CFG = BacktestConfig(fee_bps=0, spread_bps=0, slippage_bps=0, stop_atr_mult=2.0)
BUY = TradeIntent(Action.BUY, 1.0, "entry_buy")


def _run(opens, highs, lows, closes):
    n = len(closes)
    return run_backtest(closes, [BUY] * n, CFG, opens, highs, lows, [2.0] * n)


def test_stop_loses_one_percent_and_blocks_reentry() -> None:
    # stop = 100 - 4 = 96, méret = 0.01 / 0.04 = 0.25
    s = _run([100, 100, 97], [101, 101, 99], [99, 95, 96], [100, 97, 98])
    t = s.trades[0]
    assert (t.weight, t.exit_price, t.exit_reason) == (0.25, 96, "stop_loss")
    assert s.final_equity == pytest.approx(9900.0)
    assert len(s.trades) == 1


def test_gap_beyond_stop_fills_at_open() -> None:
    s = _run([100, 100, 90], [101, 101, 92], [99, 99, 89], [100, 100, 91])
    assert s.trades[0].exit_price == 90
    assert s.final_equity == pytest.approx(9750.0)
