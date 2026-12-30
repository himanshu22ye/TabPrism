"""Local recommendation API. Run with python -m uvicorn api:app."""

import os

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Form, HTTPException, UploadFile

from cli import recommend_csv

app = FastAPI(title="TabPrism", description="Rank classifiers for a labeled CSV.")


origin = os.getenv("FRONTEND_ORIGIN", "").rstrip("/")
if origin:
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["POST"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend")
def recommend(file: UploadFile, target: str = Form(), budget: float = Form(),
              gpu: bool = Form(False)):
    """Estimate balanced accuracy and median fold seconds on benchmark hardware."""
    try:
        return recommend_csv(file.file, target, budget, gpu)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
