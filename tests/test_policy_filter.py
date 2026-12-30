from euler_trade.emsv.model import EMSVResult, MarketState
from euler_trade.strategy.policy import Action, PolicyConfig, PolicyFilter


def test_hysteresis_and_cooldown_blocks_whipsaw() -> None:
    pf = PolicyFilter(PolicyConfig(entry_q=0.35, exit_q=0.15, cooldown_bars=3))

    r_buy = EMSVResult(q_score=0.5, state=MarketState.POSITIVE_BIAS, w_available=1.0)
    r_mid = EMSVResult(q_score=0.2, state=MarketState.MIXED_NEUTRAL, w_available=1.0)
    r_sell = EMSVResult(q_score=-0.6, state=MarketState.NEGATIVE_BIAS, w_available=1.0)

    assert pf.step(r_buy).action == Action.BUY
    assert pf.step(r_sell).action == Action.BUY   # cooldown: 3 -> 2
    assert pf.step(r_sell).action == Action.BUY   # cooldown: 2 -> 1
    assert pf.step(r_sell).action == Action.SELL  # cooldown lejárt (1 -> 0), flip engedélyezett
    assert pf.step(r_mid).action == Action.SELL   # hiszterézis sávban (0.2 > 0.15)
