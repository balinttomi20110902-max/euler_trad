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
    assert pf.step(r_sell).action == Action.BUY   # cooldown: 3. tiltott gyertya
    assert pf.step(r_sell).action == Action.SELL  # cooldown lejárt (1 -> 0), flip engedélyezett
    assert pf.step(r_mid).action == Action.SELL   # hiszterézis sávban (0.2 > 0.15)


def _r(q: float) -> EMSVResult:
    return EMSVResult(q_score=q, state=MarketState.MIXED_NEUTRAL, w_available=1.0)


def test_weak_opposite_signal_closes_position() -> None:
    for entry, weak in ((0.5, -0.2), (-0.5, 0.2)):
        pf = PolicyFilter(PolicyConfig(cooldown_bars=0))
        pf.step(_r(entry))
        assert pf.step(_r(weak)).action == Action.FLAT


def test_size_is_fixed_at_entry() -> None:
    pf = PolicyFilter(PolicyConfig())
    assert pf.step(_r(0.5)).size == 0.5
    assert pf.step(_r(0.9)).size == 0.5


def test_short_can_be_disabled() -> None:
    pf = PolicyFilter(PolicyConfig(allow_short=False))
    assert pf.step(_r(-0.9)).action == Action.FLAT
