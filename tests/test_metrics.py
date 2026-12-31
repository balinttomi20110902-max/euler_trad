import pytest

from euler_trade.backtest.metrics import compute_metrics, format_metrics
from euler_trade.backtest.trade_log import Trade


def _trade(pnl: float) -> Trade:
    return Trade(1, "LONG", 1.0, 100.0, "t", 10_000.0, exit_step=2, net_pnl=pnl)


def test_metrics_by_hand() -> None:
    # hozamok: +10%, -10%, +10%
    m = compute_metrics([100, 110, 99, 108.9], [_trade(30), _trade(-10), _trade(10)], 1.0)
    assert m["sharpe"] == pytest.approx(0.28868, abs=1e-4)
    assert m["sortino"] == pytest.approx(0.57735, abs=1e-4)
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(4.0)
    assert m["avg_trade"] == pytest.approx(10.0)


def test_empty_values_show_na() -> None:
    assert "n/a" in format_metrics(compute_metrics([100, 100], []))
