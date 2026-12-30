from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def load_ohlcv_csv(path: str | Path, timestamp_col: str | None = None) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Nem található CSV fájl: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Hiányzó OHLCV oszlopok: {missing}")

    if timestamp_col:
        col = timestamp_col.strip().lower()
        if col not in df.columns:
            raise ValueError(f"Hiányzó időbélyeg oszlop: {col}")
        df[col] = pd.to_datetime(df[col], utc=False, errors="coerce")
        df = df.dropna(subset=[col]).sort_values(col).reset_index(drop=True)

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=list(REQUIRED_COLUMNS)).reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("A CSV-nek legalább 2 érvényes sort kell tartalmaznia.")

    return df
