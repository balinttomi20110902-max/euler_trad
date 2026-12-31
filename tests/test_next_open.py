import pytest

from euler_trade.backtest.engine import BacktestConfig, run_backtest
from euler_trade.strategy.policy import Action, TradeIntent

FREE = BacktestConfig(fee_bps=0, spread_bps=0, slippage_bps=0)
BUY = TradeIntent(Action.BUY, 1.0, "t")
FLAT = TradeIntent(Action.FLAT, 0.0, "t")


def test_entry_is_filled_at_next_open() -> None:
    # döntés 100-as záráskor, másnap 110-en nyit és 121-en zár
    s = run_backtest([100, 121], [BUY, BUY], FREE, opens=[100, 110])
    assert s.final_equity == pytest.approx(11000.0)


def test_old_position_carries_overnight_gap() -> None:
    # long 100 -> 100, majd kilépés: a 90-es nyitáson teljesül
    s = run_backtest([100, 100, 95], [BUY, FLAT, FLAT], FREE, opens=[100, 100, 90])
    assert s.final_equity == pytest.approx(9000.0)
