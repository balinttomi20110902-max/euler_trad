from dataclasses import dataclass
from enum import Enum

from euler_trade.emsv.model import EMSVResult, MarketState


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    FLAT = "FLAT"


@dataclass(frozen=True)
class TradeIntent:
    action: Action
    size: float
    reason: str

    @property
    def target_weight(self) -> float:
        return self.size


@dataclass(frozen=True)
class PolicyConfig:
    entry_q: float = 0.35          # belépési küszöb |Q_t|
    exit_q: float = 0.15           # kilépési küszöb |Q_t| (hiszterézis sáv)
    cooldown_bars: int = 4         # ennyi gyertyáig tiltott az irányváltás váltás után
    max_volatility: float = 0.92   # e fölött FLAT
    min_liquidity: float = 0.15    # e alatt FLAT
    min_size: float = 0.15
    allow_short: bool = True


class PolicyFilter:
    """Állapottartó döntési szűrő hiszterézissel és cooldownnal."""

    def __init__(self, config: PolicyConfig = PolicyConfig()) -> None:
        self.config = config
        self.current_action: Action = Action.FLAT
        self._cooldown_left: int = 0
        self.current_size: float = 0.0  # belépéskor rögzített méret

    def step(
        self,
        result: EMSVResult,
        volatility: float | None = None,
        liquidity: float | None = None,
    ) -> TradeIntent:
        cfg = self.config

        if self._cooldown_left > 0:
            self._cooldown_left -= 1

        if result.state == MarketState.INSUFFICIENT_DATA or result.q_score is None:
            self.current_action = Action.FLAT
            return TradeIntent(Action.FLAT, 0.0, "insufficient_data")

        if volatility is not None and volatility > cfg.max_volatility:
            self.current_action = Action.FLAT
            return TradeIntent(Action.FLAT, 0.0, "high_volatility")

        if liquidity is not None and liquidity < cfg.min_liquidity:
            self.current_action = Action.FLAT
            return TradeIntent(Action.FLAT, 0.0, "low_liquidity")

        q = float(result.q_score)
        abs_q = abs(q)
        base_size = max(cfg.min_size, min(1.0, abs_q))

        # Ha cooldown fut, tartjuk az aktuális pozíciót (nem rángatjuk ki-be).
        if self._cooldown_left > 0:
            size = self.current_size if self.current_action != Action.FLAT else 0.0
            return TradeIntent(self.current_action, size, "cooldown_hold")

        desired = self.current_action
        reason = "hold_hysteresis"

        if self.current_action == Action.FLAT:
            if q >= cfg.entry_q and result.state != MarketState.NEGATIVE_BIAS:
                desired = Action.BUY
                reason = "entry_buy"
            elif q <= -cfg.entry_q and result.state != MarketState.POSITIVE_BIAS:
                desired = Action.SELL
                reason = "entry_sell"
        elif self.current_action == Action.BUY:
            if q <= -cfg.entry_q:
                desired = Action.SELL
                reason = "flip_sell"
            elif q <= cfg.exit_q or result.state == MarketState.NEGATIVE_BIAS:
                desired = Action.FLAT
                reason = "exit_buy"
        elif self.current_action == Action.SELL:
            if q >= cfg.entry_q:
                desired = Action.BUY
                reason = "flip_buy"
            elif q >= -cfg.exit_q or result.state == MarketState.POSITIVE_BIAS:
                desired = Action.FLAT
                reason = "exit_sell"

        if desired == Action.SELL and not cfg.allow_short:
            desired = Action.FLAT
            reason = "short_disabled"

        if desired != self.current_action:
            self.current_action = desired
            self.current_size = base_size
            # +1, mert a számláló a következő step() elején azonnal csökken
            self._cooldown_left = cfg.cooldown_bars + 1

        size = self.current_size if self.current_action != Action.FLAT else 0.0
        return TradeIntent(self.current_action, size, reason)


def build_intent(
    result: EMSVResult,
    volatility: float | None = None,
    liquidity: float | None = None,
    min_q: float = 0.25,
    max_volatility: float = 0.92,
    min_liquidity: float = 0.15,
) -> TradeIntent:
    """Stateless kompatibilitási segédfüggvény (pl. régi tesztekhez)."""
    if result.state == MarketState.INSUFFICIENT_DATA or result.q_score is None:
        return TradeIntent(Action.FLAT, 0.0, "insufficient_data")
    if volatility is not None and volatility > max_volatility:
        return TradeIntent(Action.FLAT, 0.0, "high_volatility")
    if liquidity is not None and liquidity < min_liquidity:
        return TradeIntent(Action.FLAT, 0.0, "low_liquidity")

    q = float(result.q_score)
    if q >= min_q and result.state != MarketState.NEGATIVE_BIAS:
        return TradeIntent(Action.BUY, min(1.0, abs(q)), "q_buy")
    if q <= -min_q and result.state != MarketState.POSITIVE_BIAS:
        return TradeIntent(Action.SELL, min(1.0, abs(q)), "q_sell")
    return TradeIntent(Action.FLAT, 0.0, "neutral")
