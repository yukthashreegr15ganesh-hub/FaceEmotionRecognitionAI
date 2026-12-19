import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Cpu,
  Database,
  Eye,
  Layers,
  ScanFace,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { ExpressionClassInfo, ModelInfoResponse } from '../types/api';
import { formatPercent, getEmotionStyle } from '../utils/emotionTheme';

interface HomeDashboardProps {
  modelInfo: ModelInfoResponse | null;
  classes: ExpressionClassInfo[];
  loading: boolean;
  error: string | null;
}

export function HomeDashboard({ modelInfo, classes, loading, error }: HomeDashboardProps) {
  const testMetrics = modelInfo?.test_metrics;
  const dataset = modelInfo?.dataset_summary;
  const params = modelInfo?.parameters?.trainable_parameters;

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <section className="card-surface overflow-hidden relative p-6 sm:p-10 bg-gradient-to-br from-white via-sky-50/60 to-teal-50/60">
        <div className="max-w-3xl space-y-5">
          <div className="inline-flex items-center gap-2 rounded-full bg-sky-50 border border-sky-200 px-3.5 py-1 text-xs font-semibold text-sky-700">
            <Sparkles className="h-3.5 w-3.5" />
            Custom PyTorch CNN • FER2013 • Grad-CAM Explainability
          </div>
          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-slate-900 leading-tight">
            Face Emotion <span className="gradient-text">Recognition AI</span>
          </h1>
          <p className="text-slate-600 text-base sm:text-lg leading-relaxed max-w-2xl">
            An end-to-end, open-source computer vision project that detects faces, classifies
            seven facial expression categories using a custom 4-stage PyTorch Convolutional Neural
            Network, and visualizes model attention with Grad-CAM heatmaps.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/classify"
              className="inline-flex items-center gap-2 rounded-xl gradient-primary px-5 py-3 text-sm font-semibold text-white shadow-sm hover:opacity-95 transition"
            >
              <ScanFace className="h-4 w-4" />
              Try Expression Classifier
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/about"
              className="inline-flex items-center gap-2 rounded-xl bg-white border border-slate-200 px-5 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 transition"
            >
              <Cpu className="h-4 w-4 text-teal-600" />
              Inspect Model & Metrics
            </Link>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
          Could not reach the backend API ({error}). Start FastAPI at{' '}
          <code className="font-mono text-xs bg-amber-100 px-1.5 py-0.5 rounded">
            http://127.0.0.1:8000
          </code>{' '}
          to view live model metrics and run predictions.
        </div>
      )}

      {/* Performance & Model KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card-surface p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Test Accuracy
            </span>
            <ShieldCheck className="h-5 w-5 text-sky-600" />
          </div>
          <div className="mt-3 text-3xl font-extrabold text-slate-900">
            {loading ? '...' : formatPercent(testMetrics?.test_accuracy, 2)}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            {testMetrics
              ? `Held-out split (${testMetrics.test_samples.toLocaleString()} unique images)`
              : 'Awaiting live API metrics'}
          </p>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Macro F1-Score
            </span>
            <Layers className="h-5 w-5 text-teal-600" />
          </div>
          <div className="mt-3 text-3xl font-extrabold text-slate-900">
            {loading ? '...' : formatPercent(testMetrics?.macro_f1, 2)}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Weighted F1: {formatPercent(testMetrics?.weighted_f1, 2)}
          </p>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Trainable Params
            </span>
            <Cpu className="h-5 w-5 text-sky-600" />
          </div>
          <div className="mt-3 text-3xl font-extrabold text-slate-900">
            {loading ? '...' : params ? `${(params / 1_000_000).toFixed(2)}M` : '—'}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Input: 1 × 48 × 48 grayscale • 4 CNN blocks
          </p>
        </div>

        <div className="card-surface p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Clean Dataset
            </span>
            <Database className="h-5 w-5 text-teal-600" />
          </div>
          <div className="mt-3 text-3xl font-extrabold text-slate-900">
            {loading
              ? '...'
              : dataset?.clean_total_samples
                ? dataset.clean_total_samples.toLocaleString()
                : '—'}
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Deduplicated FER2013 (cross-split leak-free)
          </p>
        </div>
      </section>

      {/* Seven Expression Categories */}
      <section className="space-y-4">
        <div className="flex items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-slate-900">Seven Expression Categories</h2>
            <p className="text-sm text-slate-500 mt-0.5">
              Canonical FER2013 visual expression labels learned from 48×48 grayscale faces.
            </p>
          </div>
          <Link
            to="/guide"
            className="text-sm font-semibold text-sky-700 hover:text-sky-800 inline-flex items-center gap-1 shrink-0"
          >
            Full Guide <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {classes.map((cls) => {
            const style = getEmotionStyle(cls.label);
            const clsMetric = testMetrics?.per_class?.[cls.label];
            return (
              <div
                key={cls.label}
                className={`card-surface p-5 bg-gradient-to-br ${style.softBg} hover:shadow-md transition`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-2xl" role="img" aria-label={cls.label}>
                    {style.emoji}
                  </span>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${style.badge}`}
                  >
                    Class {cls.index}
                  </span>
                </div>
                <h3 className="mt-3 text-base font-bold text-slate-900">{cls.label}</h3>
                <p className="mt-1 text-xs text-slate-600 line-clamp-2">{cls.description}</p>
                {clsMetric && (
                  <div className="mt-3 pt-3 border-t border-slate-200/70 flex items-center justify-between text-xs">
                    <span className="text-slate-500">Test F1</span>
                    <span className="font-semibold text-slate-800">
                      {formatPercent(clsMetric.f1_score, 1)}
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Feature Highlights */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="card-surface p-6">
          <div className="h-10 w-10 rounded-xl bg-sky-50 text-sky-600 flex items-center justify-center">
            <ScanFace className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-base font-bold text-slate-900">Multi-Face Detection</h3>
          <p className="mt-1.5 text-sm text-slate-600">
            OpenCV Haar Cascades automatically locate one or more frontal faces, crop with padding,
            and return individual predictions per face.
          </p>
        </div>

        <div className="card-surface p-6">
          <div className="h-10 w-10 rounded-xl bg-teal-50 text-teal-600 flex items-center justify-center">
            <Eye className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-base font-bold text-slate-900">Grad-CAM Transparency</h3>
          <p className="mt-1.5 text-sm text-slate-600">
            Inspect the final 6×6 convolutional activation heatmap overlaid onto each 48×48 face
            crop to understand which facial regions shaped the score.
          </p>
        </div>

        <div className="card-surface p-6">
          <div className="h-10 w-10 rounded-xl bg-slate-100 text-slate-700 flex items-center justify-center">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-base font-bold text-slate-900">Privacy & Ethics First</h3>
          <p className="mt-1.5 text-sm text-slate-600">
            Runs locally without paid APIs or cloud image retention. Never identifies people or
            claims to read true emotions, personality, or mental health.
          </p>
        </div>
      </section>
    </div>
  );
}
