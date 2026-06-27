"""Structured market analysis: ICT concepts, top strategies, 1% max account risk."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

MAX_ACCOUNT_RISK_PCT = 1.0


@dataclass
class PriceZone:
    label: str
    high: float
    low: float
    direction: str = "Neutral"


@dataclass
class StrategySignal:
    name: str
    signal: str
    score: float
    rationale: str


@dataclass
class StructuredAnalysisResult:
    setup_type: str
    confluence_score: float
    market_structure_bias: str
    structure_event: str
    premium_discount: str
    kill_zone: str
    fair_value_gaps: list[PriceZone] = field(default_factory=list)
    order_blocks: list[PriceZone] = field(default_factory=list)
    liquidity_levels: list[str] = field(default_factory=list)
    ote_zone: Optional[PriceZone] = None
    strategies: list[StrategySignal] = field(default_factory=list)
    max_risk_percent: float = MAX_ACCOUNT_RISK_PCT
    risk_reward_ratio: float = 0.0
    stop_distance_percent: float = 0.0
    recommended_position_percent: float = 0.0
    invalidation_price: float = 0.0
    entry: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    recommendation: str = "Hold"
    confidence: float = 0.0
    direction: str = "Neutral"
    insights: list[str] = field(default_factory=list)


def _calc_rsi(closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 1) :])
    gains = deltas[deltas > 0].sum() if np.any(deltas > 0) else 0.0
    losses = -deltas[deltas < 0].sum() if np.any(deltas < 0) else 0.0
    if losses == 0:
        return 100.0
    rs = gains / losses
    return float(100 - (100 / (1 + rs)))


def _calc_ema(closes: np.ndarray, period: int) -> float:
    if len(closes) == 0:
        return 0.0
    if len(closes) < period:
        return float(np.mean(closes))
    k = 2 / (period + 1)
    ema = float(np.mean(closes[:period]))
    for price in closes[period:]:
        ema = price * k + ema * (1 - k)
    return ema


def _calc_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    if len(closes) < 2:
        return float(closes[-1] * 0.002)
    trs = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    return float(np.mean(trs[-min(period, len(trs)) :]))


def _calc_bollinger(closes: np.ndarray, period: int = 20) -> tuple[float, float, float]:
    if len(closes) < period:
        mid = float(closes[-1])
        return mid * 1.01, mid, mid * 0.99
    window = closes[-period:]
    mid = float(np.mean(window))
    std = float(np.std(window))
    return mid + 2 * std, mid, mid - 2 * std


def _find_pivots(highs: np.ndarray, lows: np.ndarray, left: int = 2, right: int = 2) -> tuple[list[int], list[int]]:
    swing_highs: list[int] = []
    swing_lows: list[int] = []
    for i in range(left, len(highs) - right):
        if all(highs[i] >= highs[i - j] for j in range(1, left + 1)) and all(
            highs[i] >= highs[i + j] for j in range(1, right + 1)
        ):
            swing_highs.append(i)
        if all(lows[i] <= lows[i - j] for j in range(1, left + 1)) and all(
            lows[i] <= lows[i + j] for j in range(1, right + 1)
        ):
            swing_lows.append(i)
    return swing_highs, swing_lows


def _detect_market_structure(
    closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, swing_highs: list[int], swing_lows: list[int]
) -> tuple[str, str]:
    if not swing_highs or not swing_lows:
        return "Neutral", "Insufficient swing data"

    last_sh = swing_highs[-1]
    last_sl = swing_lows[-1]
    last_close = closes[-1]

    if last_sh > last_sl:
        bias = "Bullish" if closes[last_sh] >= closes[last_sl] else "Neutral"
    else:
        bias = "Bearish" if closes[last_sl] <= closes[last_sh] else "Neutral"

    prev_sh = highs[swing_highs[-2]] if len(swing_highs) >= 2 else highs[last_sh]
    prev_sl = lows[swing_lows[-2]] if len(swing_lows) >= 2 else lows[last_sl]

    if last_close > prev_sh and bias == "Bullish":
        return "Bullish", "BOS (Break of Structure) — bullish continuation"
    if last_close < prev_sl and bias == "Bearish":
        return "Bearish", "BOS (Break of Structure) — bearish continuation"
    if last_close < prev_sl and bias == "Bullish":
        return "Bearish", "CHoCH (Change of Character) — bullish structure broken"
    if last_close > prev_sh and bias == "Bearish":
        return "Bullish", "CHoCH (Change of Character) — bearish structure broken"

    return bias, f"Structure intact — last swing H/L holding"


def _detect_fvgs(highs: np.ndarray, lows: np.ndarray, opens: np.ndarray, closes: np.ndarray) -> list[PriceZone]:
    fvgs: list[PriceZone] = []
    for i in range(2, len(closes)):
        if lows[i] > highs[i - 2]:
            fvgs.append(PriceZone("Bullish FVG", float(lows[i]), float(highs[i - 2]), "Bullish"))
        if highs[i] < lows[i - 2]:
            fvgs.append(PriceZone("Bearish FVG", float(lows[i - 2]), float(highs[i]), "Bearish"))
    return fvgs[-3:]


def _detect_order_blocks(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, atr: float
) -> list[PriceZone]:
    blocks: list[PriceZone] = []
    threshold = atr * 1.5
    for i in range(1, len(closes) - 1):
        move = closes[i + 1] - closes[i]
        if move > threshold and closes[i] < opens[i]:
            blocks.append(PriceZone("Bullish Order Block", float(highs[i]), float(lows[i]), "Bullish"))
        elif move < -threshold and closes[i] > opens[i]:
            blocks.append(PriceZone("Bearish Order Block", float(highs[i]), float(lows[i]), "Bearish"))
    return blocks[-2:]


def _detect_liquidity(highs: np.ndarray, lows: np.ndarray, swing_highs: list[int], swing_lows: list[int]) -> list[str]:
    levels: list[str] = []
    tolerance = 0.001

    for i in range(len(swing_highs) - 1):
        for j in range(i + 1, len(swing_highs)):
            h1, h2 = highs[swing_highs[i]], highs[swing_highs[j]]
            if abs(h1 - h2) / max(h1, 1e-9) < tolerance:
                levels.append(f"Buy-side liquidity (equal highs @ {h1:.4f})")

    for i in range(len(swing_lows) - 1):
        for j in range(i + 1, len(swing_lows)):
            l1, l2 = lows[swing_lows[i]], lows[swing_lows[j]]
            if abs(l1 - l2) / max(l1, 1e-9) < tolerance:
                levels.append(f"Sell-side liquidity (equal lows @ {l1:.4f})")

    if highs[-1] >= np.max(highs[-10:]) * 0.999:
        levels.append("Liquidity sweep above recent highs")
    if lows[-1] <= np.min(lows[-10:]) * 1.001:
        levels.append("Liquidity sweep below recent lows")

    return levels[:4]


def _premium_discount(last_close: float, swing_high: float, swing_low: float) -> str:
    if swing_high <= swing_low:
        return "Equilibrium"
    eq = swing_low + (swing_high - swing_low) * 0.5
    if last_close > eq + (swing_high - swing_low) * 0.25:
        return "Premium (sell zone)"
    if last_close < eq - (swing_high - swing_low) * 0.25:
        return "Discount (buy zone)"
    return "Equilibrium (50%)"


def _kill_zone(timestamp: str) -> str:
    try:
        ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        hour = ts.hour
    except ValueError:
        hour = datetime.utcnow().hour

    if 0 <= hour < 6:
        return "Asian Session (00:00–06:00 UTC)"
    if 7 <= hour < 10:
        return "London Kill Zone (07:00–10:00 UTC)"
    if 12 <= hour < 15:
        return "New York Kill Zone (12:00–15:00 UTC)"
    if 15 <= hour < 17:
        return "London Close (15:00–17:00 UTC)"
    return "Off-session"


def _ote_zone(swing_high: float, swing_low: float, bias: str) -> Optional[PriceZone]:
    if swing_high <= swing_low:
        return None
    rng = swing_high - swing_low
    if bias == "Bullish":
        low = swing_high - rng * 0.79
        high = swing_high - rng * 0.62
    else:
        low = swing_low + rng * 0.62
        high = swing_low + rng * 0.79
    return PriceZone("OTE Zone (62–79% Fib)", high, low, bias)


def _score_strategies(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    volumes: np.ndarray,
    rsi: float,
    ema20: float,
    ema50: float,
    macd: float,
    macd_signal: float,
    bb_upper: float,
    bb_lower: float,
    structure_bias: str,
    fvgs: list[PriceZone],
    order_blocks: list[PriceZone],
    liquidity: list[str],
    premium_discount: str,
    last_close: float,
    swing_high: float,
    swing_low: float,
) -> list[StrategySignal]:
    strategies: list[StrategySignal] = []

    # 1. ICT / Smart Money Concepts
    ict_score = 0.0
    ict_signal = "Hold"
    if structure_bias == "Bullish":
        ict_score += 0.3
    elif structure_bias == "Bearish":
        ict_score -= 0.3
    if "Discount" in premium_discount and structure_bias == "Bullish":
        ict_score += 0.2
    if "Premium" in premium_discount and structure_bias == "Bearish":
        ict_score -= 0.2
    if any(f.direction == "Bullish" for f in fvgs) and structure_bias == "Bullish":
        ict_score += 0.15
    if any(f.direction == "Bearish" for f in fvgs) and structure_bias == "Bearish":
        ict_score -= 0.15
    if any("sweep below" in l for l in liquidity) and structure_bias == "Bullish":
        ict_score += 0.15
    if any("sweep above" in l for l in liquidity) and structure_bias == "Bearish":
        ict_score -= 0.15
    if ict_score > 0.25:
        ict_signal = "Buy"
    elif ict_score < -0.25:
        ict_signal = "Sell"
    strategies.append(StrategySignal(
        "ICT / Smart Money Concepts",
        ict_signal,
        round(min(abs(ict_score), 1.0), 2),
        f"Structure {structure_bias}, {premium_discount}, {len(fvgs)} FVG(s), {len(order_blocks)} OB(s)",
    ))

    # 2. Trend Following (EMA)
    if last_close > ema20 > ema50:
        strategies.append(StrategySignal("Trend Following (EMA)", "Buy", 0.75, "Price above EMA20 > EMA50 — uptrend"))
    elif last_close < ema20 < ema50:
        strategies.append(StrategySignal("Trend Following (EMA)", "Sell", 0.75, "Price below EMA20 < EMA50 — downtrend"))
    else:
        strategies.append(StrategySignal("Trend Following (EMA)", "Hold", 0.3, "EMAs not aligned — no clear trend"))

    # 3. Mean Reversion (RSI + Bollinger)
    if rsi < 30 and last_close <= bb_lower * 1.002:
        strategies.append(StrategySignal("Mean Reversion (RSI+BB)", "Buy", 0.7, f"RSI {rsi:.0f} oversold at lower Bollinger Band"))
    elif rsi > 70 and last_close >= bb_upper * 0.998:
        strategies.append(StrategySignal("Mean Reversion (RSI+BB)", "Sell", 0.7, f"RSI {rsi:.0f} overbought at upper Bollinger Band"))
    else:
        strategies.append(StrategySignal("Mean Reversion (RSI+BB)", "Hold", 0.25, f"RSI {rsi:.0f} — no extreme"))

    # 4. Momentum (MACD)
    if macd > macd_signal:
        strategies.append(StrategySignal("Momentum (MACD)", "Buy", 0.65, "MACD above signal line"))
    elif macd < macd_signal:
        strategies.append(StrategySignal("Momentum (MACD)", "Sell", 0.65, "MACD below signal line"))
    else:
        strategies.append(StrategySignal("Momentum (MACD)", "Hold", 0.2, "MACD neutral"))

    # 5. Breakout
    vol_avg = float(np.mean(volumes[-10:])) if len(volumes) >= 10 else float(volumes[-1])
    vol_spike = float(volumes[-1]) > vol_avg * 1.3 if vol_avg > 0 else False
    if last_close >= swing_high * 0.999 and vol_spike:
        strategies.append(StrategySignal("Breakout Trading", "Buy", 0.72, "Breakout above swing high with volume"))
    elif last_close <= swing_low * 1.001 and vol_spike:
        strategies.append(StrategySignal("Breakout Trading", "Sell", 0.72, "Breakdown below swing low with volume"))
    else:
        strategies.append(StrategySignal("Breakout Trading", "Hold", 0.2, "No confirmed breakout"))

    # 6. Support / Resistance (Price Action)
    near_support = abs(last_close - swing_low) / max(last_close, 1e-9) < 0.003
    near_resistance = abs(last_close - swing_high) / max(last_close, 1e-9) < 0.003
    if near_support:
        strategies.append(StrategySignal("Price Action (S/R)", "Buy", 0.68, f"Price at support ({swing_low:.4f})"))
    elif near_resistance:
        strategies.append(StrategySignal("Price Action (S/R)", "Sell", 0.68, f"Price at resistance ({swing_high:.4f})"))
    else:
        strategies.append(StrategySignal("Price Action (S/R)", "Hold", 0.2, "Price between key S/R levels"))

    return strategies


def _aggregate_recommendation(strategies: list[StrategySignal], structure_bias: str) -> tuple[str, float]:
    buy = sell = hold = 0.0
    for s in strategies:
        if s.signal == "Buy":
            buy += s.score
        elif s.signal == "Sell":
            sell += s.score
        else:
            hold += s.score * 0.5

    if structure_bias == "Bullish":
        buy += 0.15
    elif structure_bias == "Bearish":
        sell += 0.15

    total = buy + sell + hold
    if total == 0:
        return "Hold", 0.35

    buy /= total
    sell /= total
    hold /= total

    if buy >= sell and buy > hold and buy >= 0.38:
        return "Buy", buy
    if sell >= buy and sell > hold and sell >= 0.38:
        return "Sell", sell
    return "Hold", max(hold, buy, sell)


def _build_trade_levels(
    recommendation: str,
    last_close: float,
    swing_high: float,
    swing_low: float,
    atr: float,
    order_blocks: list[PriceZone],
    fvgs: list[PriceZone],
    sl_mult: float = 1.75,
    min_rr: float = 2.0,
) -> tuple[float, float, float, float]:
    entry = last_close

    if recommendation == "Buy":
        ob_sl = min((ob.low for ob in order_blocks if ob.direction == "Bullish"), default=swing_low)
        stop_loss = min(swing_low, ob_sl, entry - atr * sl_mult)
        risk = entry - stop_loss
        if risk <= 0:
            stop_loss = entry - atr * sl_mult
            risk = atr * sl_mult
        take_profit = entry + risk * min_rr
        bullish_fvgs = [f for f in fvgs if f.direction == "Bullish"]
        if bullish_fvgs:
            take_profit = max(take_profit, bullish_fvgs[-1].high + risk * 0.5)
        invalidation = stop_loss
    elif recommendation == "Sell":
        ob_sl = max((ob.high for ob in order_blocks if ob.direction == "Bearish"), default=swing_high)
        stop_loss = max(swing_high, ob_sl, entry + atr * sl_mult)
        risk = stop_loss - entry
        if risk <= 0:
            stop_loss = entry + atr * sl_mult
            risk = atr * sl_mult
        take_profit = entry - risk * min_rr
        bearish_fvgs = [f for f in fvgs if f.direction == "Bearish"]
        if bearish_fvgs:
            take_profit = min(take_profit, bearish_fvgs[-1].low - risk * 0.5)
        invalidation = stop_loss
    else:
        stop_loss = entry - atr
        take_profit = entry + atr
        invalidation = stop_loss
        risk = atr

    return round(entry, 4), round(stop_loss, 4), round(take_profit, 4), round(invalidation, 4)


def _risk_management(entry: float, stop_loss: float, take_profit: float) -> tuple[float, float, float]:
    stop_dist_pct = abs(entry - stop_loss) / max(entry, 1e-9) * 100
    risk_amt = abs(entry - stop_loss)
    reward_amt = abs(take_profit - entry)
    rr = reward_amt / risk_amt if risk_amt > 0 else 0.0
    position_pct = min(100.0, MAX_ACCOUNT_RISK_PCT / stop_dist_pct * 100) if stop_dist_pct > 0 else 0.0
    return round(stop_dist_pct, 3), round(rr, 2), round(position_pct, 1)


def run_structured_analysis(
    candles: list,
    data_hours: int,
    sl_mult: float = 1.75,
) -> StructuredAnalysisResult:
    sorted_candles = sorted(candles, key=lambda c: c.timestamp)
    opens = np.array([c.open for c in sorted_candles], dtype=float)
    highs = np.array([c.high for c in sorted_candles], dtype=float)
    lows = np.array([c.low for c in sorted_candles], dtype=float)
    closes = np.array([c.close for c in sorted_candles], dtype=float)
    volumes = np.array([c.volume for c in sorted_candles], dtype=float)

    last_close = float(closes[-1])
    atr = _calc_atr(highs, lows, closes)
    rsi = _calc_rsi(closes)
    ema20 = _calc_ema(closes, 20)
    ema50 = _calc_ema(closes, 50)
    bb_upper, _, bb_lower = _calc_bollinger(closes)
    macd = _calc_ema(closes, 12) - _calc_ema(closes, 26)
    macd_signal = _calc_ema(np.array([_calc_ema(closes[: i + 1], 12) - _calc_ema(closes[: i + 1], 26) for i in range(25, len(closes))]), 9) if len(closes) > 26 else macd

    swing_highs, swing_lows = _find_pivots(highs, lows)
    swing_high = float(np.max(highs[-30:]))
    swing_low = float(np.min(lows[-30:]))

    structure_bias, structure_event = _detect_market_structure(closes, highs, lows, swing_highs, swing_lows)
    fvgs = _detect_fvgs(highs, lows, opens, closes)
    order_blocks = _detect_order_blocks(opens, highs, lows, closes, atr)
    liquidity = _detect_liquidity(highs, lows, swing_highs, swing_lows)
    premium_discount = _premium_discount(last_close, swing_high, swing_low)
    kill_zone = _kill_zone(sorted_candles[-1].timestamp)
    ote = _ote_zone(swing_high, swing_low, structure_bias)

    strategies = _score_strategies(
        closes, highs, lows, volumes, rsi, ema20, ema50, macd, macd_signal,
        bb_upper, bb_lower, structure_bias, fvgs, order_blocks, liquidity,
        premium_discount, last_close, swing_high, swing_low,
    )

    recommendation, confidence = _aggregate_recommendation(strategies, structure_bias)
    entry, stop_loss, take_profit, invalidation = _build_trade_levels(
        recommendation, last_close, swing_high, swing_low, atr, order_blocks, fvgs, sl_mult,
    )
    stop_dist_pct, rr, position_pct = _risk_management(entry, stop_loss, take_profit)

    buy_votes = sum(1 for s in strategies if s.signal == "Buy")
    sell_votes = sum(1 for s in strategies if s.signal == "Sell")
    ict_confluence = len(fvgs) + len(order_blocks) + len(liquidity)
    confluence = min(100.0, confidence * 60 + ict_confluence * 8 + max(buy_votes, sell_votes) * 5)

    setup_type = "ICT Structure + Multi-Strategy Confluence"
    if recommendation == "Buy" and any(ob.direction == "Bullish" for ob in order_blocks):
        setup_type = "ICT Order Block Long"
    elif recommendation == "Sell" and any(ob.direction == "Bearish" for ob in order_blocks):
        setup_type = "ICT Order Block Short"
    elif recommendation != "Hold":
        setup_type = f"{recommendation} — {strategies[0].name}"

    direction = {"Buy": "Bullish", "Sell": "Bearish"}.get(recommendation, structure_bias)

    insights = [
        f"Market structure: {structure_bias} — {structure_event}",
        f"Premium/Discount: {premium_discount}",
        f"Session: {kill_zone}",
        f"Confluence score: {confluence:.0f}/100 across {len(strategies)} strategies",
        f"Risk capped at {MAX_ACCOUNT_RISK_PCT}% account — SL distance {stop_dist_pct:.2f}%, position size {position_pct:.1f}% of account",
        f"Risk:Reward = 1:{rr:.1f} | Invalidation @ {invalidation}",
    ]
    if ote:
        insights.append(f"OTE zone: {ote.low:.4f} – {ote.high:.4f}")
    for liq in liquidity[:2]:
        insights.append(f"Liquidity: {liq}")

    return StructuredAnalysisResult(
        setup_type=setup_type,
        confluence_score=round(confluence, 1),
        market_structure_bias=structure_bias,
        structure_event=structure_event,
        premium_discount=premium_discount,
        kill_zone=kill_zone,
        fair_value_gaps=fvgs,
        order_blocks=order_blocks,
        liquidity_levels=liquidity,
        ote_zone=ote,
        strategies=strategies,
        max_risk_percent=MAX_ACCOUNT_RISK_PCT,
        risk_reward_ratio=rr,
        stop_distance_percent=stop_dist_pct,
        recommended_position_percent=position_pct,
        invalidation_price=invalidation,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        recommendation=recommendation,
        confidence=round(confidence * 100, 1),
        direction=direction,
        insights=insights,
    )
