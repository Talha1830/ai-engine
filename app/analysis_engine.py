from datetime import datetime, timedelta

from typing import Optional



import numpy as np

from sklearn.ensemble import GradientBoostingRegressor

from sklearn.preprocessing import StandardScaler



from .models import (

    AnalysisRequest,

    AnalysisResult,

    ForecastPoint,

    ImageAnalysis,

    Pattern,

    PriceZone,

    ProbabilityChart,

    SignalStrengthPoint,

    StrategySignal,

    StructuredAnalysis,

)

from .structured_analysis import run_structured_analysis

from .window_params import for_hours





DISCLAIMER = (

    "This system is designed to maximize prediction accuracy using AI-driven "

    "market analysis and historical trading patterns. No financial outcome is guaranteed."

)





def _to_structured_model(result) -> StructuredAnalysis:

    return StructuredAnalysis(

        setupType=result.setup_type,

        confluenceScore=result.confluence_score,

        marketStructureBias=result.market_structure_bias,

        structureEvent=result.structure_event,

        premiumDiscount=result.premium_discount,

        killZone=result.kill_zone,

        fairValueGaps=[

            PriceZone(label=z.label, high=z.high, low=z.low, direction=z.direction)

            for z in result.fair_value_gaps

        ],

        orderBlocks=[

            PriceZone(label=z.label, high=z.high, low=z.low, direction=z.direction)

            for z in result.order_blocks

        ],

        liquidityLevels=result.liquidity_levels,

        oteZone=(

            PriceZone(

                label=result.ote_zone.label,

                high=result.ote_zone.high,

                low=result.ote_zone.low,

                direction=result.ote_zone.direction,

            )

            if result.ote_zone

            else None

        ),

        strategies=[

            StrategySignal(name=s.name, signal=s.signal, score=s.score, rationale=s.rationale)

            for s in result.strategies

        ],

        maxRiskPercent=result.max_risk_percent,

        riskRewardRatio=result.risk_reward_ratio,

        stopDistancePercent=result.stop_distance_percent,

        recommendedPositionPercent=result.recommended_position_percent,

        invalidationPrice=result.invalidation_price,

    )





def run_analysis(request: AnalysisRequest, image_results: Optional[list[dict]] = None) -> AnalysisResult:

    window = for_hours(request.dataHours)

    candles = sorted(request.candles, key=lambda c: c.timestamp)

    structured = run_structured_analysis(candles, request.dataHours, sl_mult=window.atr_sl_mult)



    buy_score = sell_score = hold_score = 0.33

    for s in structured.strategies:

        if s.signal == "Buy":

            buy_score += s.score * 0.1

        elif s.signal == "Sell":

            sell_score += s.score * 0.1

        else:

            hold_score += s.score * 0.05



    if image_results:

        for img in image_results:

            if img["detected_trend"] == "Bullish":

                buy_score += 0.08 * img["image_confidence"]

            elif img["detected_trend"] == "Bearish":

                sell_score += 0.08 * img["image_confidence"]



    total = buy_score + sell_score + hold_score

    buy_score /= total

    sell_score /= total

    hold_score /= total



    recommendation = structured.recommendation

    confidence = structured.confidence

    entry = structured.entry

    stop_loss = structured.stop_loss

    take_profit = structured.take_profit

    direction = structured.direction



    risk = "High" if structured.stop_distance_percent > 1.5 else (

        "Medium" if structured.stop_distance_percent > 0.75 else "Low"

    )



    forecast = _forecast_prices(candles, recommendation, window)

    signal_strength = _build_signal_strength(candles, buy_score, sell_score, window.signal_strength_bars)

    patterns = _detect_candlestick_patterns(candles)



    image_analysis = None

    if image_results:

        avg_conf = float(np.mean([r["image_confidence"] for r in image_results]))

        trends = [r["detected_trend"] for r in image_results]

        dominant_trend = max(set(trends), key=trends.count)

        all_patterns: list[str] = []

        for r in image_results:

            all_patterns.extend(r.get("detected_patterns", []))

        image_analysis = ImageAnalysis(

            chartDetected=any(r["chart_detected"] for r in image_results),

            detectedTrend=dominant_trend,

            detectedPatterns=list(dict.fromkeys(all_patterns)),

            imageConfidence=round(avg_conf, 2),

            marketMatch=all(r.get("market_match", True) for r in image_results),

        )



    insights = list(structured.insights)

    insights.append(f"Setup: {structured.setup_type}")

    if image_analysis:

        insights.append(f"Chart image trend: {image_analysis.detectedTrend}")



    return AnalysisResult(

        recommendation=recommendation,

        confidenceScore=confidence,

        riskLevel=risk,

        expectedDirection1H=direction,

        entryPrice=entry,

        stopLoss=stop_loss,

        takeProfit=take_profit,

        summary=(

            f"Structured {request.marketType.value} analysis ({request.dataHours}h): "

            f"{recommendation} @ {entry} — {structured.setup_type}. "

            f"Confluence {structured.confluence_score}/100, R:R 1:{structured.risk_reward_ratio}, "

            f"max {structured.max_risk_percent}% account risk. Outlook: {window.horizon_label}."

        ),

        insights=insights,

        detectedPatterns=patterns,

        forecast=forecast,

        signalStrength=signal_strength,

        probabilityChart=ProbabilityChart(

            buyProbability=round(buy_score * 100, 1),

            sellProbability=round(sell_score * 100, 1),

            holdProbability=round(hold_score * 100, 1),

        ),

        imageAnalysis=image_analysis,

        structuredAnalysis=_to_structured_model(structured),

        disclaimer=DISCLAIMER,

    )





def _forecast_prices(candles, recommendation: str, window) -> list[ForecastPoint]:

    closes = np.array([c.close for c in candles], dtype=float)

    n = len(closes)

    if n < 15:

        return _simple_forecast(candles, recommendation, window)



    X, y = [], []

    for i in range(10, n):

        w = closes[i - 10 : i]

        X.append([w[-1], w[-1] - w[0], np.std(w), np.mean(np.diff(w))])

        y.append(closes[i])



    X_arr = np.array(X)

    y_arr = np.array(y)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_arr)



    model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)

    model.fit(X_scaled, y_arr)



    last_window = closes[-10:]

    base_time = datetime.fromisoformat(candles[-1].timestamp.replace("Z", "+00:00"))



    forecast: list[ForecastPoint] = []

    current_window = list(last_window)

    drift = {"Buy": window.drift_per_step, "Sell": -window.drift_per_step}.get(recommendation, 0.0)

    for step in range(1, window.forecast_steps + 1):

        feat = np.array([[

            current_window[-1],

            current_window[-1] - current_window[0],

            np.std(current_window),

            np.mean(np.diff(current_window)),

        ]])

        pred = float(model.predict(scaler.transform(feat))[0])

        if drift:

            pred = current_window[-1] * (1 + drift)

        band = np.std(closes[-min(20, n):]) * (1 + step * 0.05)

        ts = (base_time + timedelta(minutes=step * window.forecast_interval_minutes)).isoformat()

        forecast.append(

            ForecastPoint(

                timestamp=ts,

                predictedClose=round(pred, 4),

                lowerBound=round(pred - band, 4),

                upperBound=round(pred + band, 4),

            )

        )

        current_window = current_window[1:] + [pred]



    return forecast





def _simple_forecast(candles, recommendation: str, window) -> list[ForecastPoint]:

    drift = {"Buy": window.drift_per_step, "Sell": -window.drift_per_step}.get(recommendation, 0.0)

    last = candles[-1]

    base_time = datetime.fromisoformat(last.timestamp.replace("Z", "+00:00"))

    close = last.close

    result = []

    for step in range(1, window.forecast_steps + 1):

        pred = close * (1 + drift * step)

        band = close * 0.0015 * step

        ts = (base_time + timedelta(minutes=step * window.forecast_interval_minutes)).isoformat()

        result.append(

            ForecastPoint(

                timestamp=ts,

                predictedClose=round(pred, 4),

                lowerBound=round(pred - band, 4),

                upperBound=round(pred + band, 4),

            )

        )

    return result





def _build_signal_strength(candles, buy_score: float, sell_score: float, max_bars: int) -> list[SignalStrengthPoint]:

    recent = candles[-max_bars:]

    points = []

    for c in recent:

        bias = 1.05 if c.close >= c.open else 0.95

        points.append(

            SignalStrengthPoint(

                timestamp=c.timestamp,

                buyStrength=round(buy_score * 100 * bias, 1),

                sellStrength=round(sell_score * 100 * (2 - bias), 1),

            )

        )

    return points





def _detect_candlestick_patterns(candles) -> list[Pattern]:

    if len(candles) < 3:

        return []

    patterns: list[Pattern] = []

    c1, c2, c3 = candles[-3], candles[-2], candles[-1]

    if c2.close < c2.open and c3.close > c3.open and c3.close > c2.open:

        patterns.append(Pattern(name="Bullish Engulfing", confidence=0.78))

    if c2.close > c2.open and c3.close < c3.open and c3.close < c2.open:

        patterns.append(Pattern(name="Bearish Engulfing", confidence=0.78))

    if c3.close > c1.high:

        patterns.append(Pattern(name="Breakout High", confidence=0.7))

    if c3.close < c1.low:

        patterns.append(Pattern(name="Breakdown Low", confidence=0.7))

    body = abs(c3.close - c3.open)

    wick = c3.high - c3.low

    if wick > 0 and body / wick < 0.25:

        patterns.append(Pattern(name="Doji (indecision)", confidence=0.6))

    return patterns


