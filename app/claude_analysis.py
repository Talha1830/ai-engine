from __future__ import annotations

import json
import os
import re
from typing import Any

from .models import AnalysisRequest, AnalysisResult


DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"


def is_claude_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


async def enrich_with_claude(
    request: AnalysisRequest,
    result: AnalysisResult,
    image_results: list[dict] | None = None,
) -> AnalysisResult:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return result

    try:
        from anthropic import AsyncAnthropic
    except ImportError:
        return result

    client = AsyncAnthropic(api_key=api_key)
    model = os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)

    try:
        message = await client.messages.create(
            model=model,
            max_tokens=900,
            temperature=0.2,
            system=(
                "You are a cautious trading analysis assistant. You refine the provided "
                "algorithmic market analysis without inventing unavailable data. Return only "
                "valid JSON matching the requested schema. This is not financial advice."
            ),
            messages=[
                {
                    "role": "user",
                    "content": _build_prompt(request, result, image_results),
                }
            ],
        )
    except Exception:
        return result

    payload = _message_text(message)
    if not payload:
        return result

    updates = _parse_updates(payload)
    if not updates:
        return result

    return _apply_updates(result, updates)


def _build_prompt(
    request: AnalysisRequest,
    result: AnalysisResult,
    image_results: list[dict] | None,
) -> str:
    recent_candles = request.candles[-40:]
    compact_request = {
        "marketType": request.marketType.value,
        "dataHours": request.dataHours,
        "notes": request.notes,
        "technicalIndicators": request.technicalIndicators.model_dump() if request.technicalIndicators else None,
        "marketTrend": request.marketTrend.model_dump() if request.marketTrend else None,
        "recentCandles": [c.model_dump() for c in recent_candles],
        "tradeSignals": [s.model_dump() for s in request.tradeSignals[-10:]],
        "tradeHistory": [h.model_dump() for h in request.tradeHistory[-10:]],
        "imageAnalysis": image_results or [],
    }
    base_result = result.model_dump(mode="json")

    return (
        "Review the market payload and the existing deterministic analysis. "
        "Return a JSON object with these keys: recommendation, confidenceScore, "
        "riskLevel, expectedDirection1H, entryPrice, stopLoss, takeProfit, summary, insights.\n"
        "Rules:\n"
        "- recommendation must be Buy, Sell, or Hold.\n"
        "- confidenceScore must be a number from 0 to 100.\n"
        "- riskLevel must be Low, Medium, or High.\n"
        "- expectedDirection1H must be Bullish, Bearish, or Neutral.\n"
        "- entryPrice, stopLoss, and takeProfit may be numbers or null.\n"
        "- insights must contain 3 to 8 concise strings.\n"
        "- Prefer the deterministic levels unless the candle data strongly contradicts them.\n"
        "- Keep the summary practical and include a risk reminder.\n\n"
        f"Market payload:\n{json.dumps(compact_request, separators=(',', ':'))}\n\n"
        f"Deterministic analysis:\n{json.dumps(base_result, separators=(',', ':'))}"
    )


def _message_text(message: Any) -> str:
    chunks: list[str] = []
    for block in getattr(message, "content", []):
        if getattr(block, "type", None) == "text":
            chunks.append(getattr(block, "text", ""))
    return "\n".join(chunks).strip()


def _parse_updates(payload: str) -> dict[str, Any] | None:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", payload, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _apply_updates(result: AnalysisResult, updates: dict[str, Any]) -> AnalysisResult:
    clean: dict[str, Any] = {}

    recommendation = updates.get("recommendation")
    if recommendation in {"Buy", "Sell", "Hold"}:
        clean["recommendation"] = recommendation

    risk_level = updates.get("riskLevel")
    if risk_level in {"Low", "Medium", "High"}:
        clean["riskLevel"] = risk_level

    direction = updates.get("expectedDirection1H")
    if direction in {"Bullish", "Bearish", "Neutral"}:
        clean["expectedDirection1H"] = direction

    confidence = _number_or_none(updates.get("confidenceScore"))
    if confidence is not None:
        clean["confidenceScore"] = round(min(100.0, max(0.0, confidence)), 1)

    for key in ("entryPrice", "stopLoss", "takeProfit"):
        value = updates.get(key)
        if value is None:
            clean[key] = None
        else:
            numeric = _number_or_none(value)
            if numeric is not None:
                clean[key] = round(numeric, 4)

    summary = updates.get("summary")
    if isinstance(summary, str) and summary.strip():
        clean["summary"] = summary.strip()

    insights = updates.get("insights")
    if isinstance(insights, list):
        clean["insights"] = [
            str(item).strip()
            for item in insights[:8]
            if str(item).strip()
        ] or result.insights

    return result.model_copy(update=clean)


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None
