import pytest

from euler_trade.backtest.engine import run_backtest
from euler_trade.backtest.trade_log import write_trades_csv
from euler_trade.strategy.policy import Action, TradeIntent

BUY = TradeIntent(Action.BUY, 0.5, "entry_buy")
SELL = TradeIntent(Action.SELL, 0.5, "flip_sell")
FLAT = TradeIntent(Action.FLAT, 0.0, "exit_sell")


def test_trades_are_logged_and_sum_to_equity_change() -> None:
    s = run_backtest([100, 102, 101, 99, 100], [BUY, BUY, SELL, FLAT, FLAT])
    assert [t.direction for t in s.trades] == ["LONG", "SHORT"]
    assert s.trades[0].exit_reason == "flip_sell"
    assert s.trades[1].exit_step == 4
    assert sum(t.net_pnl for t in s.trades) == pytest.approx(s.final_equity - 10_000, abs=1e-3)
    assert sum(t.fees for t in s.trades) == pytest.approx(s.total_costs_paid, abs=1e-3)


def test_open_trade_and_csv(tmp_path) -> None:
    s = run_backtest([100, 110], [BUY, BUY])
    assert s.trades[0].exit_step is None
    write_trades_csv(s.trades, tmp_path / "t.csv")
    assert len((tmp_path / "t.csv").read_text(encoding="utf-8-sig").splitlines()) == 2
