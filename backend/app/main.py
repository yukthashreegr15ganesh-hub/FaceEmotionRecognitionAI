"""FastAPI application entry point for Face Emotion Recognition AI."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.image_validator import ImageValidationError, validate_and_decode_image
from app.model_service import (
    CLASS_GUIDE_DATA,
    ModelNotReadyError,
    NoFaceDetectedError,
    model_service,
)
from app.schemas import (
    ClassesResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
)


def _get_cors_origins() -> list[str]:
    raw = (
        os.getenv("ALLOWED_ORIGINS")
        or os.getenv("CORS_ORIGINS")
        or "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
    )
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:5173"]


def _get_max_upload_mb() -> float:
    try:
        return max(0.5, float(os.getenv("MAX_UPLOAD_SIZE_MB", "5")))
    except ValueError:
        return 5.0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_service.load()
    yield


app = FastAPI(
    title="Face Emotion Recognition AI API",
    description=(
        "REST API powered by a custom PyTorch CNN trained on FER2013 for 7-class facial "
        "expression classification with OpenCV face detection and Grad-CAM visual explanations. "
        "Does not identify individuals or infer true internal feelings."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Return service readiness and compute device information."""
    cuda_avail = model_service.device.type == "cuda"
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        device=str(model_service.device),
        cuda_available=cuda_avail,
        version="1.0.0",
    )


@app.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info() -> ModelInfoResponse:
    """Return CNN architecture details, normalization parameters, training config, and actual test metrics."""
    try:
        info = model_service.get_model_info()
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ModelInfoResponse(**info)


@app.get("/api/v1/classes", response_model=ClassesResponse, tags=["Model"])
async def get_classes() -> ClassesResponse:
    """Return the seven FER2013 facial expression categories with educational cues."""
    return ClassesResponse(num_classes=len(CLASS_GUIDE_DATA), classes=CLASS_GUIDE_DATA)


@app.post("/api/v1/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_expression(
    file: UploadFile = File(..., description="JPEG, PNG, WebP, or BMP image containing one or more faces"),
    include_gradcam: bool = Query(True, description="Include Grad-CAM heatmap and overlay visualizations"),
) -> PredictResponse:
    """Detect faces, classify facial expressions, and return top-3 probabilities + Grad-CAM."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=model_service.load_error or "Model is currently unavailable.",
        )

    raw_bytes = await file.read()
    try:
        validated = validate_and_decode_image(
            raw_bytes=raw_bytes,
            content_type=file.content_type,
            max_size_mb=_get_max_upload_mb(),
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    try:
        result = model_service.predict(
            validated=validated,
            filename=file.filename or "upload.png",
            include_gradcam=include_gradcam,
        )
    except NoFaceDetectedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return PredictResponse(**result)
