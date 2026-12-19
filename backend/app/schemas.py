"""Pydantic response and request schemas for the FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    model_loaded: bool
    device: str
    cuda_available: bool
    version: str = "1.0.0"


class ExpressionClassInfo(BaseModel):
    index: int
    label: str
    description: str
    visual_cues: list[str]
    disclaimer: str


class ClassesResponse(BaseModel):
    num_classes: int
    classes: list[ExpressionClassInfo]


class ArchitectureLayer(BaseModel):
    stage: str
    output_shape: str
    details: str


class ModelInfoResponse(BaseModel):
    model_name: str
    framework: str
    classes: list[str]
    input_shape: list[int]
    parameters: dict[str, int]
    architecture_summary: list[ArchitectureLayer]
    normalization: dict[str, float]
    training_config: dict
    best_validation: dict
    test_metrics: dict | None = None
    dataset_summary: dict | None = None
    artifact: dict | None = None
    device: str
    responsible_use_notice: str


class TopPrediction(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class GradCAMOutputs(BaseModel):
    original_crop: str = Field(..., description="Base64 PNG data URI of the 48x48 upscaled grayscale face crop")
    heatmap: str = Field(..., description="Base64 PNG data URI of the Grad-CAM activation heatmap")
    overlay: str = Field(..., description="Base64 PNG data URI of the Grad-CAM overlay on the face crop")
    explanation_note: str


class FacePrediction(BaseModel):
    face_id: int
    bbox: BoundingBox
    predicted_expression: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_three: list[TopPrediction]
    all_probabilities: dict[str, float]
    gradcam: GradCAMOutputs | None = None


class PredictResponse(BaseModel):
    status: str = "success"
    filename: str
    image_width: int
    image_height: int
    num_faces_detected: int
    faces: list[FacePrediction]
    quality_warnings: list[str] = Field(default_factory=list)
    annotated_image: str | None = Field(
        default=None,
        description="Base64 PNG data URI of the uploaded image with detected face bounding boxes",
    )
    processing_time_ms: float
    disclaimer: str
