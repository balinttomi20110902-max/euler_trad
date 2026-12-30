from dataclasses import dataclass
from enum import Enum
import math


class MarketState(str, Enum):
    POSITIVE_BIAS = "POSITIVE BIAS"
    NEGATIVE_BIAS = "NEGATIVE BIAS"
    MIXED_NEUTRAL = "MIXED / NEUTRAL"
    INSUFFICIENT_DATA = "INSUFFICIENT DATA"


@dataclass(frozen=True)
class EMSVInput:
    momentum: float | None = None
    volatility: float | None = None
    liquidity: float | None = None
    order_flow: float | None = None
    price_deviation: float | None = None


@dataclass(frozen=True)
class EMSVResult:
    q_score: float | None
    w_available: float
    state: MarketState


class EMSVEngine:
    def __init__(
        self,
        weight_m: float = 0.40,
        weight_o: float = 0.35,
        weight_d: float = 0.25,
        min_available_weight: float = 0.60,
        bias_threshold: float = 0.25,
    ):
        self.weights = {
            "momentum": weight_m,
            "order_flow": weight_o,
            "price_deviation": weight_d,
        }
        self.min_available_weight = min_available_weight
        self.bias_threshold = bias_threshold

    @staticmethod
    def _is_valid(value: float | None) -> bool:
        return value is not None and not math.isnan(value) and not math.isinf(value)

    def evaluate(self, data: EMSVInput) -> EMSVResult:
        weighted_sum = 0.0
        w_available = 0.0
        components = {
            "momentum": data.momentum,
            "order_flow": data.order_flow,
            "price_deviation": data.price_deviation,
        }
        for name, weight in self.weights.items():
            val = components[name]
            if self._is_valid(val):
                weighted_sum += weight * float(val)
                w_available += weight

        if w_available < self.min_available_weight:
            return EMSVResult(None, round(w_available, 4), MarketState.INSUFFICIENT_DATA)

        q_score = weighted_sum / w_available
        if q_score >= self.bias_threshold:
            state = MarketState.POSITIVE_BIAS
        elif q_score <= -self.bias_threshold:
            state = MarketState.NEGATIVE_BIAS
        else:
            state = MarketState.MIXED_NEUTRAL

        return EMSVResult(round(q_score, 4), round(w_available, 4), state)
