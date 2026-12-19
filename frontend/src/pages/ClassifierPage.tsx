import { useCallback, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  ImagePlus,
  Loader2,
  ScanFace,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { predictExpression } from '../api/client';
import { usePrediction } from '../context/PredictionContext';
import { formatPercent, getEmotionStyle } from '../utils/emotionTheme';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'];
const MAX_SIZE_MB = 5;

export function ClassifierPage() {
  const navigate = useNavigate();
  const { setPrediction, lastResult } = usePrediction();
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = useCallback((file: File) => {
    setError(null);
    if (!ACCEPTED_TYPES.includes(file.type)) {
      setError('Unsupported file type. Please upload a JPEG, PNG, WebP, or BMP image.');
      return;
    }
    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      setError(`File size exceeds ${MAX_SIZE_MB} MB limit. Please select a smaller image.`);
      return;
    }
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = () => setPreviewUrl(typeof reader.result === 'string' ? reader.result : null);
    reader.readAsDataURL(file);
  }, []);

  const onDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFile(file);
  };

  const clearSelection = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Please upload an image first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const response = await predictExpression(selectedFile, includeGradcam);
      setPrediction(response, previewUrl);
      navigate('/results');
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Prediction failed. Check that the FastAPI backend is running.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
          Expression Classifier
        </h1>
        <p className="text-slate-600 mt-1 text-sm sm:text-base">
          Upload a face photo to detect faces, classify visual expressions into seven FER2013
          categories, and optionally generate Grad-CAM attention heatmaps.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Upload & Preview Column */}
        <div className="lg:col-span-3 card-surface p-6 space-y-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={onDrop}
            className={`relative rounded-2xl border-2 border-dashed p-6 sm:p-8 transition text-center ${
              dragActive
                ? 'border-sky-500 bg-sky-50/70'
                : 'border-slate-300 bg-slate-50/60 hover:border-sky-400'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPTED_TYPES.join(',')}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
              }}
              className="hidden"
              id="image-upload-input"
              data-testid="image-upload-input"
            />

            {previewUrl ? (
              <div className="space-y-4">
                <div className="mx-auto max-h-80 overflow-hidden rounded-xl border border-slate-200 bg-white inline-block shadow-sm">
                  <img
                    src={previewUrl}
                    alt="Uploaded preview"
                    className="max-h-80 w-auto object-contain"
                  />
                </div>
                <div className="flex flex-wrap items-center justify-center gap-3">
                  <button
                    type="button"
                    onClick={() => inputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-white border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                  >
                    <ImagePlus className="h-4 w-4" />
                    Change Image
                  </button>
                  <button
                    type="button"
                    onClick={clearSelection}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-rose-50 border border-rose-200 px-3.5 py-2 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                  >
                    <Trash2 className="h-4 w-4" />
                    Remove
                  </button>
                </div>
                {selectedFile && (
                  <p className="text-xs text-slate-500">
                    {selectedFile.name} • {(selectedFile.size / 1024).toFixed(1)} KB
                  </p>
                )}
              </div>
            ) : (
              <label
                htmlFor="image-upload-input"
                className="cursor-pointer flex flex-col items-center gap-3 py-6"
              >
                <div className="h-14 w-14 rounded-2xl bg-gradient-to-br from-sky-100 to-teal-100 flex items-center justify-center text-sky-700">
                  <UploadCloud className="h-7 w-7" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-slate-900">
                    Drop an image here, or <span className="text-sky-600 underline">browse</span>
                  </p>
                  <p className="text-xs text-slate-500 mt-1">
                    JPEG, PNG, WebP, or BMP • Maximum {MAX_SIZE_MB} MB
                  </p>
                </div>
              </label>
            )}
          </div>

          {/* Options & Action */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-1">
            <label className="inline-flex items-center gap-2.5 text-sm text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={includeGradcam}
                onChange={(e) => setIncludeGradcam(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-teal-600 focus:ring-teal-500"
              />
              <Eye className="h-4 w-4 text-teal-600" />
              Include Grad-CAM attention heatmap
            </label>

            <button
              type="button"
              onClick={handlePredict}
              disabled={!selectedFile || loading}
              className="inline-flex items-center justify-center gap-2 rounded-xl gradient-primary px-6 py-3 text-sm font-semibold text-white shadow-sm hover:opacity-95 disabled:opacity-50 disabled:cursor-not-allowed transition"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analyzing Faces...
                </>
              ) : (
                <>
                  <ScanFace className="h-4 w-4" />
                  Analyze Expression
                </>
              )}
            </button>
          </div>

          {error && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
            >
              <AlertCircle className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold">Unable to classify image</p>
                <p className="mt-0.5 text-xs text-rose-700">{error}</p>
              </div>
            </div>
          )}
        </div>

        {/* Tips & Last Prediction Summary */}
        <div className="lg:col-span-2 space-y-4">
          <div className="card-surface p-6 space-y-3">
            <h2 className="text-base font-bold text-slate-900">Tips for Best Detection</h2>
            <ul className="space-y-2.5 text-sm text-slate-600">
              {[
                'Use clear, front-facing photos with even lighting.',
                'Avoid heavy occlusions (sunglasses, hands covering face).',
                'Group photos are supported — up to 10 detected faces are scored individually.',
                'Images are processed solely for inference and are not stored on disk.',
              ].map((tip) => (
                <li key={tip} className="flex items-start gap-2">
                  <CheckCircle2 className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
                  <span>{tip}</span>
                </li>
              ))}
            </ul>
          </div>

          {lastResult && (
            <div className="card-surface p-6 space-y-3 bg-gradient-to-br from-sky-50/60 to-white">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-slate-900">Most Recent Result</h3>
                <button
                  type="button"
                  onClick={() => navigate('/results')}
                  className="text-xs font-semibold text-sky-700 hover:underline"
                >
                  Open Results →
                </button>
              </div>
              <p className="text-xs text-slate-500">
                {lastResult.num_faces_detected} face(s) in {lastResult.filename}
              </p>
              <div className="flex flex-wrap gap-2">
                {lastResult.faces.map((f) => {
                  const s = getEmotionStyle(f.predicted_expression);
                  return (
                    <span
                      key={f.face_id}
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${s.badge}`}
                    >
                      <span>{s.emoji}</span>#{f.face_id} {f.predicted_expression} (
                      {formatPercent(f.confidence, 0)})
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          <div className="rounded-2xl border border-slate-200 bg-white/80 p-4 text-xs text-slate-500 leading-relaxed">
            <strong className="text-slate-700">Important limitation:</strong> Outputs represent
            statistical similarity to labeled FER2013 facial expression images. They cannot verify
            a person&apos;s real emotions, intentions, or well-being.
          </div>
        </div>
      </div>
    </div>
  );
}
