import numpy as np
import pandas as pd
from euler_trade.backtest.engine import BacktestConfig, run_backtest
from euler_trade.emsv.components import compute_emsv_series
from euler_trade.emsv.model import EMSVEngine
from euler_trade.strategy.policy import PolicyConfig, PolicyFilter


def main() -> None:
    rng = np.random.default_rng(42)
    n = 200
    rets = rng.normal(0.0005, 0.01, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    high = close * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = close * (1.0 - rng.uniform(0.001, 0.012, size=n))
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    volume = rng.integers(500, 5000, size=n).astype(float)

    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close, "volume": volume})

    emsv_inputs = compute_emsv_series(df)
    engine = EMSVEngine()
    policy = PolicyFilter(PolicyConfig())
    intents = [
        policy.step(engine.evaluate(item), volatility=item.volatility, liquidity=item.liquidity)
        for item in emsv_inputs
    ]

    summary = run_backtest(close.tolist(), intents, BacktestConfig())
    print(f"Final equity: {summary.final_equity}")
    print(f"Total return %: {summary.total_return_pct}")
    print(f"Max drawdown %: {summary.max_drawdown_pct}")
    print(f"Trades: {summary.trade_count}")
    print(f"Total costs: {summary.total_costs_paid}")


if __name__ == "__main__":
    main()
