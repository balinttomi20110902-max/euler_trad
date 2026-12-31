from dataclasses import dataclass, field
from euler_trade.backtest.trade_log import Trade
from euler_trade.strategy.policy import Action, TradeIntent


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    fee_bps: float = 2.0        # jutalék bázispontban (0.02%)
    spread_bps: float = 1.0     # spread bázispontban
    slippage_bps: float = 1.0   # csúszás bázispontban
    stop_atr_mult: float | None = None   # pl. 2.0; None = nincs stop
    risk_per_trade: float = 0.01         # stop mellett: a tőke 1%-a


@dataclass(frozen=True)
class BacktestPoint:
    step: int
    price: float
    position_weight: float
    step_return_gross: float
    cost_paid: float
    equity: float


@dataclass(frozen=True)
class BacktestSummary:
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    trade_count: int
    total_costs_paid: float
    points: list[BacktestPoint]
    trades: list[Trade] = field(default_factory=list)


def _target_from_intent(intent: TradeIntent) -> float:
    w = max(0.0, min(1.0, abs(intent.target_weight)))
    if intent.action == Action.BUY:
        return w
    if intent.action == Action.SELL:
        return -w
    return 0.0


def run_backtest(
    prices: list[float],
    intents: list[TradeIntent],
    config: BacktestConfig = BacktestConfig(),
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    atr: list[float] | None = None,
) -> BacktestSummary:
    if len(prices) < 2 or len(intents) != len(prices):
        raise ValueError("prices legalább 2 elemű legyen, és intents hossza egyezzen meg vele.")

    if opens is not None and len(opens) != len(prices):
        raise ValueError("opens hossza egyezzen meg a prices hosszával.")

    use_stop = config.stop_atr_mult is not None
    if use_stop and any(x is None or len(x) != len(prices) for x in (highs, lows, atr)):
        raise ValueError("Stop-losshoz highs, lows és atr is kell, a prices hosszával.")
    stop = 0.0
    blocked = 0   # stop után ebbe az irányba nincs újranyitás, amíg a jel nem vált

    equity = config.initial_capital
    peak = equity
    max_dd = 0.0
    pos = 0.0
    trade_count = 0
    total_costs = 0.0
    points: list[BacktestPoint] = []
    trades: list[Trade] = []
    open_trade: Trade | None = None

    cost_rate_per_turnover = (config.fee_bps + config.spread_bps + config.slippage_bps) / 10_000.0

    for i in range(1, len(prices)):
        prev_price = prices[i - 1]
        curr_price = prices[i]
        price_ret = (curr_price - prev_price) / prev_price
        # nyitóár nélkül a régi viselkedés: teljesülés az előző záróáron
        fill_price = prev_price if opens is None else opens[i]

        # 1. a régi pozíció viszi át az éjszakát: előző záró -> mai nyitó
        equity += equity * pos * (fill_price - prev_price) / prev_price

        # 2. váltás a mai nyitóáron, az előző záráskor hozott döntés alapján
        desired_pos = _target_from_intent(intents[i - 1])
        reason = intents[i - 1].reason
        side = (pos > 0) - (pos < 0)

        if use_stop:
            # árrés: a nyitóár már a stopon túl van -> kilépés nyitóáron
            if side != 0 and (fill_price - stop) * side <= 0:
                blocked, desired_pos, reason = side, 0.0, "stop_loss"
            want = (desired_pos > 0) - (desired_pos < 0)
            if blocked and want == blocked:
                desired_pos = 0.0
            else:
                blocked = 0
                if want != 0 and want == side:
                    desired_pos = pos          # a méret kötés közben nem változik
                elif want != 0:
                    a = atr[i - 1]             # csak a döntéskor ismert ATR
                    if a > 0:                  # NaN vagy 0 esetén nincs belépés
                        dist = config.stop_atr_mult * a
                        desired_pos = want * min(1.0, config.risk_per_trade / (dist / fill_price))
                        stop = fill_price - want * dist
                    else:
                        desired_pos = 0.0
        turnover = abs(desired_pos - pos)
        if turnover > 0:
            trade_count += 1
        cost_paid = equity * turnover * cost_rate_per_turnover
        total_costs += cost_paid

        # kötésnapló: új kötés akkor, ha az irány változik
        if (desired_pos > 0) - (desired_pos < 0) != (pos > 0) - (pos < 0):
            exit_fee = equity * abs(pos) * cost_rate_per_turnover
            if open_trade is not None:
                open_trade.fees += exit_fee
                open_trade.exit_step = i
                open_trade.exit_price = fill_price
                open_trade.exit_reason = reason
                open_trade.net_pnl = equity - exit_fee - open_trade.start_equity
                open_trade = None
            if desired_pos != 0:
                open_trade = Trade(
                    entry_step=i,
                    direction="LONG" if desired_pos > 0 else "SHORT",
                    weight=abs(desired_pos),
                    entry_price=fill_price,
                    entry_reason=reason,
                    start_equity=equity - exit_fee,
                    fees=equity * abs(desired_pos) * cost_rate_per_turnover,
                )
                trades.append(open_trade)
        elif open_trade is not None:
            open_trade.fees += cost_paid

        pos = desired_pos
        side = (pos > 0) - (pos < 0)
        hit = use_stop and side != 0 and (lows[i] <= stop if side > 0 else highs[i] >= stop)
        exit_price = stop if hit else curr_price
        equity -= cost_paid
        # a bruttó eredmény a belépési díj előtti tőkére számol
        equity += (equity + cost_paid) * pos * (exit_price - fill_price) / fill_price

        if hit:
            exit_fee = equity * abs(pos) * cost_rate_per_turnover
            equity -= exit_fee
            cost_paid += exit_fee
            total_costs += exit_fee
            trade_count += 1
            open_trade.fees += exit_fee
            open_trade.exit_step = i
            open_trade.exit_price = stop
            open_trade.exit_reason = "stop_loss"
            open_trade.net_pnl = equity - open_trade.start_equity
            open_trade = None
            blocked, pos = side, 0.0

        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

        points.append(
            BacktestPoint(
                step=i,
                price=curr_price,
                position_weight=round(pos, 4),
                step_return_gross=round(price_ret, 6),
                cost_paid=round(cost_paid, 4),
                equity=round(equity, 4),
            )
        )

    if open_trade is not None:
        open_trade.net_pnl = equity - open_trade.start_equity

    total_ret_pct = ((equity - config.initial_capital) / config.initial_capital) * 100.0
    return BacktestSummary(
        final_equity=round(equity, 4),
        total_return_pct=round(total_ret_pct, 4),
        max_drawdown_pct=round(max_dd * 100.0, 4),
        trade_count=trade_count,
        total_costs_paid=round(total_costs, 4),
        points=points,
        trades=trades,
    )
