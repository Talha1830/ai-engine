import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .analysis_engine import run_analysis
from .claude_analysis import enrich_with_claude, is_claude_configured
from .image_analysis import analyze_chart_image, validate_image_market
from .models import AnalysisRequest, AnalysisResult, MarketType, ValidationResult

app = FastAPI(
    title="Trading Signals AI Engine",
    description="AI-powered trading signal analysis microservice",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "ai-engine",
        "claudeEnabled": is_claude_configured(),
    }


def _parse_market(market_type: str) -> MarketType:
    try:
        return MarketType(market_type)
    except ValueError:
        return MarketType[market_type.lower()]


@app.post("/api/v1/validate-images", response_model=ValidationResult)
async def validate_images(request):
    form = await request.form()
    market = _parse_market(str(form.get("market_type", "Forex")))
    errors: list[str] = []
    warnings: list[str] = []

    for key in sorted(form.keys()):
        if not key.startswith("chart"):
            continue
        upload = form[key]
        if not hasattr(upload, "read"):
            continue
        content = await upload.read()
        valid, img_errors = validate_image_market(content, market)
        if not valid:
            errors.extend(img_errors)
        else:
            analysis = analyze_chart_image(content, market)
            if not analysis["chart_detected"]:
                warnings.append(f"{key}: chart structure could not be confirmed.")

    return ValidationResult(isValid=len(errors) == 0, errors=errors, warnings=warnings)


@app.post("/api/v1/analyze", response_model=AnalysisResult)
async def analyze(request):
    form = await request.form()
    payload = str(form.get("payload", "{}"))
    data = json.loads(payload)
    analysis_request = AnalysisRequest(**data)

    image_results: list[dict] = []
    for key in sorted(form.keys()):
        if not key.startswith("chart"):
            continue
        upload = form[key]
        if hasattr(upload, "read"):
            content = await upload.read()
            image_results.append(analyze_chart_image(content, analysis_request.marketType))

    result = run_analysis(analysis_request, image_results if image_results else None)
    return await enrich_with_claude(
        analysis_request,
        result,
        image_results if image_results else None,
    )
