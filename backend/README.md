# Face Emotion Recognition AI — FastAPI Backend

## Endpoints
- `GET /health` — Service health, model load status, and compute device.
- `GET /api/v1/model-info` — Custom CNN architecture, parameter count, normalization, training config, and actual held-out test metrics.
- `GET /api/v1/classes` — Seven FER2013 expression categories with visual cues and disclaimers.
- `POST /api/v1/predict` — Multipart image upload (`file`) with optional `include_gradcam=true` query parameter. Detects multiple faces via OpenCV Haar Cascades, runs `EmotionCNN`, returns top-3 predictions, full probability distribution, annotated bounding-box preview, and Grad-CAM visuals.

## Environment Variables
- `CORS_ORIGINS` — Comma-separated allowed origins (default: `http://localhost:5173,http://127.0.0.1:5173`).
- `MODEL_PATH` — Path to `.pth` checkpoint (default: `models/best_emotion_cnn.pth`).
- `MAX_UPLOAD_SIZE_MB` — Maximum upload size in MB (default: `5`).

## Run Locally
From `backend/`:
```bash
uvicorn app.main:app --reload --port 8000
```
Interactive Swagger documentation: `http://localhost:8000/docs`.
