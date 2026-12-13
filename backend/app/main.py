"""FastAPI backend for the AI News Credibility Checker."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .classifier import NewsCredibilityClassifier

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(
    title="AI News Credibility Checker",
    description="Paste a news headline or article and get a credibility "
    "score, the words that influenced the model, and a clickbait rating.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = NewsCredibilityClassifier()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=20000,
                      description="News headline or article text to check")


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=20)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model": "tfidf + logistic regression"}


@app.get("/api/model-info")
def model_info() -> dict:
    return {
        "model": "TF-IDF (1-2 grams) + Logistic Regression",
        "training_examples": classifier.training_size,
        "holdout_accuracy": classifier.holdout_accuracy,
        "note": "Trained on a small bundled demonstration dataset. "
        "Treat scores as a signal to verify, not as proof.",
    }


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    try:
        return classifier.analyze(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/analyze/batch")
def analyze_batch(request: BatchRequest) -> dict:
    results = []
    for text in request.texts:
        if len(text.strip()) < 10:
            results.append({"error": "text too short", "input": text[:80]})
        else:
            results.append(classifier.analyze(text))
    return {"count": len(results), "results": results}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
