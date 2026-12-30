from euler_trade.emsv.model import EMSVEngine, EMSVInput, MarketState
from euler_trade.strategy.policy import Action, build_intent


def test_buy_intent():
    engine = EMSVEngine()
    emsv = engine.evaluate(EMSVInput(momentum=0.8, order_flow=0.7, price_deviation=0.5))
    intent = build_intent(emsv, volatility=0.2, liquidity=0.8)
    assert emsv.state == MarketState.POSITIVE_BIAS
    assert intent.action == Action.BUY
