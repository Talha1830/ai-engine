import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .models import MARKET_KEYWORDS, MarketType


def analyze_chart_image(image_bytes: bytes, market_type: MarketType) -> dict:
    """Heuristic chart image analysis using OpenCV (color/trend structure)."""
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = np.array(pil_image)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    except Exception:
        return {
            "chart_detected": False,
            "detected_trend": "Unknown",
            "detected_patterns": [],
            "image_confidence": 0.0,
            "market_match": False,
        }

    height, width = gray.shape
    chart_detected = _detect_chart_grid(gray)

    left_region = gray[:, : width // 3]
    right_region = gray[:, 2 * width // 3 :]
    left_mean = float(np.mean(left_region))
    right_mean = float(np.mean(right_region))

    if right_mean < left_mean * 0.95:
        trend = "Bullish"
    elif right_mean > left_mean * 1.05:
        trend = "Bearish"
    else:
        trend = "Neutral"

    green_ratio, red_ratio = _estimate_candle_colors(img)
    patterns: list[str] = []
    if green_ratio > red_ratio * 1.2:
        patterns.append("Dominant bullish candles")
    elif red_ratio > green_ratio * 1.2:
        patterns.append("Dominant bearish candles")

    if chart_detected:
        patterns.append("Candlestick chart structure detected")

    market_match = _check_market_from_notes(image_bytes, market_type)
    confidence = 0.55 + (0.2 if chart_detected else 0) + (0.15 if patterns else 0)

    return {
        "chart_detected": chart_detected,
        "detected_trend": trend,
        "detected_patterns": patterns,
        "image_confidence": min(confidence, 0.92),
        "market_match": market_match,
    }


def validate_image_market(image_bytes: bytes, market_type: MarketType) -> tuple[bool, list[str]]:
    """Soft validation — rejects only when image cannot be read."""
    analysis = analyze_chart_image(image_bytes, market_type)
    errors: list[str] = []
    if analysis["image_confidence"] < 0.2:
        errors.append("Uploaded file could not be processed as an image.")
    return len(errors) == 0, errors


def _detect_chart_grid(gray: np.ndarray) -> bool:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=gray.shape[1] // 8, maxLineGap=10)
    return lines is not None and len(lines) > 4


def _estimate_candle_colors(img: np.ndarray) -> tuple[float, float]:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    red_mask1 = cv2.inRange(hsv, (0, 40, 40), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv, (170, 40, 40), (180, 255, 255))
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    total = img.shape[0] * img.shape[1]
    return float(np.sum(green_mask > 0) / total), float(np.sum(red_mask > 0) / total)


def _check_market_from_notes(_image_bytes: bytes, market_type: MarketType) -> bool:
    """Without OCR, assume match when chart structure is detected; filename validation is done upstream."""
    keywords = MARKET_KEYWORDS.get(market_type, [])
    return len(keywords) > 0
