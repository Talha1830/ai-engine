from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class MarketType(str, Enum):
    forex = "Forex"
    gold = "Gold"
    bitcoin = "Bitcoin"
    ethereum = "Ethereum"
    stocks = "Stocks"
    commodities = "Commodities"


MARKET_KEYWORDS: dict[MarketType, list[str]] = {
    MarketType.forex: ["EUR", "USD", "GBP", "JPY", "FOREX", "FX"],
    MarketType.gold: ["XAU", "GOLD", "XAUUSD"],
    MarketType.bitcoin: ["BTC", "BITCOIN", "BTCUSD", "BTCUSDT"],
    MarketType.ethereum: ["ETH", "ETHEREUM", "ETHUSD", "ETHUSDT"],
    MarketType.stocks: ["AAPL", "MSFT", "NASDAQ", "NYSE", "STOCK"],
    MarketType.commodities: ["OIL", "WTI", "BRENT", "SILVER", "XAG", "COMMODITY"],
}


class TradeSignal(BaseModel):
    timestamp: str
    action: str = "Hold"
    price: float
    symbol: Optional[str] = None


class TradeHistory(BaseModel):
    timestamp: str
    side: str = "Buy"
    entryPrice: float
    exitPrice: Optional[float] = None
    profitLoss: Optional[float] = None
    symbol: Optional[str] = None


class TechnicalIndicators(BaseModel):
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macdSignal: Optional[float] = None
    ema20: Optional[float] = None
    ema50: Optional[float] = None
    bollingerUpper: Optional[float] = None
    bollingerLower: Optional[float] = None
    atr: Optional[float] = None


class MarketTrend(BaseModel):
    direction: str = "Neutral"
    strength: float = 0.5
    timeframe: str = "1H"


class Candle(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0


class AnalysisRequest(BaseModel):
    marketType: MarketType
    dataHours: int = Field(ge=4, le=24, default=7)
    tradeSignals: list[TradeSignal] = []
    tradeHistory: list[TradeHistory] = []
    technicalIndicators: Optional[TechnicalIndicators] = None
    marketTrend: Optional[MarketTrend] = None
    candles: list[Candle] = []
    notes: Optional[str] = None


class Pattern(BaseModel):
    name: str
    confidence: float


class ForecastPoint(BaseModel):
    timestamp: str
    predictedClose: float
    lowerBound: float
    upperBound: float


class SignalStrengthPoint(BaseModel):
    timestamp: str
    buyStrength: float
    sellStrength: float


class ProbabilityChart(BaseModel):
    buyProbability: float
    sellProbability: float
    holdProbability: float


class ImageAnalysis(BaseModel):
    chartDetected: bool
    detectedTrend: str
    detectedPatterns: list[str] = []
    imageConfidence: float
    marketMatch: bool


class PriceZone(BaseModel):
    label: str
    high: float
    low: float
    direction: str = "Neutral"


class StrategySignal(BaseModel):
    name: str
    signal: str
    score: float
    rationale: str


class StructuredAnalysis(BaseModel):
    setupType: str
    confluenceScore: float
    marketStructureBias: str
    structureEvent: str
    premiumDiscount: str
    killZone: str
    fairValueGaps: list[PriceZone] = []
    orderBlocks: list[PriceZone] = []
    liquidityLevels: list[str] = []
    oteZone: Optional[PriceZone] = None
    strategies: list[StrategySignal] = []
    maxRiskPercent: float = 1.0
    riskRewardRatio: float = 0.0
    stopDistancePercent: float = 0.0
    recommendedPositionPercent: float = 0.0
    invalidationPrice: float = 0.0


class AnalysisResult(BaseModel):
    recommendation: str
    confidenceScore: float
    riskLevel: str
    expectedDirection1H: str
    entryPrice: Optional[float] = None
    stopLoss: Optional[float] = None
    takeProfit: Optional[float] = None
    summary: str
    insights: list[str] = []
    detectedPatterns: list[Pattern] = []
    forecast: list[ForecastPoint] = []
    signalStrength: list[SignalStrengthPoint] = []
    probabilityChart: ProbabilityChart
    imageAnalysis: Optional[ImageAnalysis] = None
    structuredAnalysis: Optional[StructuredAnalysis] = None
    disclaimer: str = (
        "This system is designed to maximize prediction accuracy using AI-driven "
        "market analysis and historical trading patterns. No financial outcome is guaranteed."
    )


class ValidationResult(BaseModel):
    isValid: bool
    errors: list[str] = []
    warnings: list[str] = []
