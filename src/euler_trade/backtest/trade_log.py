import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Trade:
    entry_step: int
    direction: str          # LONG vagy SHORT
    weight: float           # a tőke hányada belépéskor
    entry_price: float
    entry_reason: str
    start_equity: float     # tőke a belépési díj előtt
    fees: float = 0.0
    exit_step: int | None = None   # None: még nyitott
    exit_price: float | None = None
    exit_reason: str = "open"
    net_pnl: float = 0.0    # nyitott kötésnél az utolsó záróáron számolva


def write_trades_csv(trades: list[Trade], path: str | Path, times: list | None = None) -> None:
    def when(step):
        if step is None:
            return ""
        return step if times is None else times[step]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["belepes", "kilepes", "irany", "tokearany", "belepo_ar", "kilepo_ar",
                    "dij", "netto_eredmeny", "belepes_oka", "kilepes_oka"])
        for t in trades:
            w.writerow([when(t.entry_step), when(t.exit_step), t.direction, round(t.weight, 4),
                        round(t.entry_price, 4),
                        "" if t.exit_price is None else round(t.exit_price, 4),
                        round(t.fees, 4), round(t.net_pnl, 4), t.entry_reason, t.exit_reason])
