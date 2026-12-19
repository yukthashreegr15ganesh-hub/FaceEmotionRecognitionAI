import { useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle, Clock, Eye, ScanFace, Users } from 'lucide-react';
import { usePrediction } from '../context/PredictionContext';
import { formatPercent, getEmotionStyle } from '../utils/emotionTheme';

export function ResultsPage() {
  const { lastResult, lastPreviewUrl } = usePrediction();
  const [selectedFaceIdx, setSelectedFaceIdx] = useState(0);

  if (!lastResult) {
    return (
      <div className="card-surface p-10 text-center max-w-xl mx-auto space-y-4">
        <div className="mx-auto h-14 w-14 rounded-2xl bg-sky-50 text-sky-600 flex items-center justify-center">
          <ScanFace className="h-7 w-7" />
        </div>
        <h1 className="text-2xl font-bold text-slate-900">No Prediction Yet</h1>
        <p className="text-sm text-slate-600">
          Upload an image in the Expression Classifier to inspect predicted categories, confidence
          scores, detected face boxes, and Grad-CAM attention heatmaps.
        </p>
        <Link
          to="/classify"
          className="inline-flex items-center gap-2 rounded-xl gradient-primary px-5 py-2.5 text-sm font-semibold text-white shadow-sm"
        >
          Go to Classifier
        </Link>
      </div>
    );
  }

  const safeIdx = Math.min(selectedFaceIdx, Math.max(0, lastResult.faces.length - 1));
  const activeFace = lastResult.faces[safeIdx];
  const style = getEmotionStyle(activeFace.predicted_expression);
  const sortedProbs = Object.entries(activeFace.all_probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
            Prediction Results
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-3 text-xs sm:text-sm text-slate-500">
            <span className="font-medium text-slate-700">{lastResult.filename}</span>
            <span className="inline-flex items-center gap-1">
              <Users className="h-4 w-4 text-teal-600" />
              {lastResult.num_faces_detected}{' '}
              {lastResult.num_faces_detected === 1 ? 'face' : 'faces'} detected
            </span>
            <span className="inline-flex items-center gap-1">
              <Clock className="h-4 w-4 text-sky-600" />
              {lastResult.processing_time_ms.toFixed(0)} ms
            </span>
          </div>
        </div>
        <Link
          to="/classify"
          className="inline-flex items-center gap-2 rounded-xl bg-white border border-slate-200 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-50 shrink-0"
        >
          Analyze Another Image
        </Link>
      </div>

      {lastResult.quality_warnings.length > 0 && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 space-y-1">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-800">
            <AlertTriangle className="h-4 w-4" />
            Image Quality Notice
          </div>
          <ul className="list-disc list-inside text-xs text-amber-700 space-y-0.5">
            {lastResult.quality_warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Multi-face selector */}
      {lastResult.faces.length > 1 && (
        <div className="flex flex-wrap gap-2">
          {lastResult.faces.map((face, idx) => {
            const fs = getEmotionStyle(face.predicted_expression);
            const active = idx === safeIdx;
            return (
              <button
                key={face.face_id}
                type="button"
                onClick={() => setSelectedFaceIdx(idx)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold border transition ${
                  active
                    ? 'gradient-primary text-white border-transparent shadow-sm'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                }`}
              >
                <span>{fs.emoji}</span>
                Face #{face.face_id}: {face.predicted_expression} ({formatPercent(face.confidence, 0)})
              </button>
            );
          })}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Annotated Image */}
        <div className="lg:col-span-5 card-surface p-5 space-y-3">
          <h2 className="text-sm font-bold text-slate-900">Detected Faces Overview</h2>
          <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-100 flex items-center justify-center">
            {lastResult.annotated_image || lastPreviewUrl ? (
              <img
                src={lastResult.annotated_image || lastPreviewUrl || ''}
                alt="Detected faces with expression labels"
                className="max-h-[420px] w-full object-contain"
              />
            ) : null}
          </div>
          <p className="text-xs text-slate-500">
            Face #{activeFace.face_id} bounding box: x={activeFace.bbox.x}, y={activeFace.bbox.y},{' '}
            {activeFace.bbox.width}×{activeFace.bbox.height} px
          </p>
        </div>

        {/* Prediction Details */}
        <div className="lg:col-span-7 space-y-6">
          {/* Primary Prediction */}
          <div className={`card-surface p-6 bg-gradient-to-br ${style.softBg}`}>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <div className="h-16 w-16 rounded-2xl bg-white border border-slate-200 shadow-sm flex items-center justify-center text-4xl">
                  {style.emoji}
                </div>
                <div>
                  <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Face #{activeFace.face_id} Predicted Expression
                  </div>
                  <div className="text-3xl font-extrabold text-slate-900">
                    {activeFace.predicted_expression}
                  </div>
                </div>
              </div>
              <div className="text-right">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Confidence
                </div>
                <div className={`text-3xl font-extrabold ${style.text}`}>
                  {formatPercent(activeFace.confidence, 1)}
                </div>
              </div>
            </div>

            {/* Top 3 Pills */}
            <div className="mt-5 pt-5 border-t border-slate-200/70">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                Top-Three Predictions
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {activeFace.top_three.map((item, rank) => {
                  const ts = getEmotionStyle(item.label);
                  return (
                    <div
                      key={item.label}
                      className="rounded-xl bg-white border border-slate-200 p-3 flex items-center justify-between"
                    >
                      <div className="flex items-center gap-2">
                        <span className="text-lg">{ts.emoji}</span>
                        <div>
                          <div className="text-[11px] text-slate-400 font-medium">#{rank + 1}</div>
                          <div className="text-sm font-bold text-slate-900">{item.label}</div>
                        </div>
                      </div>
                      <span className="text-sm font-bold text-slate-700">
                        {formatPercent(item.confidence, 1)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* All 7 Probability Bars */}
          <div className="card-surface p-6 space-y-3">
            <h2 className="text-sm font-bold text-slate-900">Full Probability Distribution</h2>
            <div className="space-y-2.5">
              {sortedProbs.map(([label, prob]) => {
                const ps = getEmotionStyle(label);
                return (
                  <div key={label} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-slate-700">
                        {ps.emoji} {label}
                      </span>
                      <span className="font-mono text-slate-600">{formatPercent(prob, 2)}</span>
                    </div>
                    <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${ps.bar}`}
                        style={{ width: `${Math.max(1, prob * 100)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Grad-CAM Section */}
      {activeFace.gradcam && (
        <section className="card-surface p-6 space-y-4">
          <div className="flex items-center gap-2">
            <Eye className="h-5 w-5 text-teal-600" />
            <h2 className="text-lg font-bold text-slate-900">
              Grad-CAM Visual Explanation (Face #{activeFace.face_id})
            </h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
            {[
              {
                title: 'Original Face Crop (48×48)',
                src: activeFace.gradcam.original_crop,
                caption: 'Grayscale input fed to EmotionCNN',
              },
              {
                title: 'Activation Heatmap',
                src: activeFace.gradcam.heatmap,
                caption: 'Warmer regions carry higher logit weight',
              },
              {
                title: 'Overlay Visualization',
                src: activeFace.gradcam.overlay,
                caption: `Focus pattern for "${activeFace.predicted_expression}"`,
              },
            ].map((panel) => (
              <div key={panel.title} className="rounded-xl border border-slate-200 p-3 bg-slate-50/60">
                <p className="text-xs font-bold text-slate-800 mb-2">{panel.title}</p>
                <img
                  src={panel.src}
                  alt={panel.title}
                  className="w-full aspect-square object-cover rounded-lg border border-slate-200 bg-white"
                />
                <p className="text-[11px] text-slate-500 mt-2">{panel.caption}</p>
              </div>
            ))}
          </div>

          <div className="rounded-xl bg-sky-50/80 border border-sky-200 p-3.5 text-xs text-sky-900 leading-relaxed">
            <strong>Explainability note:</strong> {activeFace.gradcam.explanation_note}
          </div>
        </section>
      )}

      <div className="rounded-2xl border border-slate-200 bg-white/80 p-4 text-xs text-slate-500">
        {lastResult.disclaimer}
      </div>
    </div>
  );
}
