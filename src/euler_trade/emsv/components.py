import numpy as np
import pandas as pd
from euler_trade.emsv.model import EMSVInput


def _clip_sym(series: pd.Series, limit: float = 1.0) -> pd.Series:
    return series.clip(lower=-limit, upper=limit)


def compute_emsv_series(
    df: pd.DataFrame,
    momentum_window: int = 14,
    vol_window: int = 20,
    liq_window: int = 20,
    dev_window: int = 20,
) -> list[EMSVInput]:
    """
    OHLCV DataFrame-ből (oszlopok: open, high, low, close, volume) számolja
    az EMSV komponenseket SZIGORÚAN look-ahead bias nélkül (csak múltbeli ablakok).
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Hiányzó oszlopok a DataFrame-ben: {sorted(missing)}")

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    # 1. Momentum (M_t): relatív hozam / rolling std normalizálva [-1, 1]
    ret = close.pct_change()
    roll_ret = close.pct_change(momentum_window)
    roll_std = ret.rolling(vol_window, min_periods=max(5, vol_window // 2)).std().replace(0, np.nan)
    m_raw = np.tanh((roll_ret / (roll_std * np.sqrt(momentum_window))).replace([np.inf, -np.inf], np.nan))
    m_series = _clip_sym(m_raw)

    # 2. Volatility (V_t): [0, 1] skálán, percentilis rangsor a múltbeli ablakon
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_pct = tr / close.replace(0, np.nan)
    v_series = atr_pct.rolling(vol_window, min_periods=max(5, vol_window // 2)).rank(pct=True).clip(0.0, 1.0)

    # 3. Liquidity (L_t): [0, 1] skálán, relatív forgalom-intenzitás
    vol_mean = volume.rolling(liq_window, min_periods=max(5, liq_window // 2)).mean().replace(0, np.nan)
    l_series = (volume / vol_mean).clip(lower=0.0)
    l_series = (l_series / (1.0 + l_series)).clip(0.0, 1.0)

    # 4. Order Flow proxy (O_t): gyertyatesten belüli zárási pozíció * forgalom-arány
    candle_range = (high - low).replace(0, np.nan)
    clv = ((close - low) - (high - close)) / candle_range  # [-1, +1]
    o_series = _clip_sym(np.tanh(clv * (volume / vol_mean).clip(0.0, 3.0)))

    # 5. Price Deviation (D_t): eltérés a rolling SMA-tól, z-score -> tanh
    sma = close.rolling(dev_window, min_periods=max(5, dev_window // 2)).mean()
    dev_pct = (close - sma) / sma.replace(0, np.nan)
    dev_std = dev_pct.rolling(dev_window, min_periods=max(5, dev_window // 2)).std().replace(0, np.nan)
    d_series = _clip_sym(np.tanh((dev_pct / dev_std).replace([np.inf, -np.inf], np.nan)))

    result: list[EMSVInput] = []
    for i in range(len(df)):
        def _val(s: pd.Series) -> float | None:
            v = s.iloc[i]
            return None if pd.isna(v) else float(v)

        result.append(
            EMSVInput(
                momentum=_val(m_series),
                volatility=_val(v_series),
                liquidity=_val(l_series),
                order_flow=_val(o_series),
                price_deviation=_val(d_series),
            )
        )
    return result
