import pandas as pd


def compute_atr(df: pd.DataFrame, window: int = 14) -> list[float]:
    """Átlagos True Range; az első window-1 gyertyán NaN."""
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window).mean().tolist()
