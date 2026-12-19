import { AlertTriangle, Cpu, Database, Layers, LineChart } from 'lucide-react';
import type { ModelInfoResponse } from '../types/api';
import { formatPercent } from '../utils/emotionTheme';

interface AboutModelPageProps {
  modelInfo: ModelInfoResponse | null;
  loading: boolean;
}

export function AboutModelPage({ modelInfo, loading }: AboutModelPageProps) {
  const testMetrics = modelInfo?.test_metrics;
  const dataset = modelInfo?.dataset_summary;
  const cfg = modelInfo?.training_config || {};

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
          About the Model
        </h1>
        <p className="text-slate-600 mt-1 text-sm sm:text-base">
          Transparent overview of the custom PyTorch CNN architecture, dataset preparation,
          genuine held-out test metrics, evaluation figures, and limitations.
        </p>
      </div>

      {/* Summary Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card-surface p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
            <Cpu className="h-4 w-4 text-sky-600" /> Architecture
          </div>
          <div className="mt-2 text-lg font-bold text-slate-900">
            {loading ? '...' : modelInfo?.model_name || 'EmotionCNN-v1'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {modelInfo?.parameters?.trainable_parameters
              ? `${modelInfo.parameters.trainable_parameters.toLocaleString()} params`
              : 'Custom 4-block CNN'}
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
            <LineChart className="h-4 w-4 text-teal-600" /> Test Accuracy
          </div>
          <div className="mt-2 text-2xl font-extrabold text-slate-900">
            {formatPercent(testMetrics?.test_accuracy, 2)}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Best Val Acc: {formatPercent(modelInfo?.best_validation?.val_accuracy, 2)}
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
            <Layers className="h-4 w-4 text-sky-600" /> Macro / Weighted F1
          </div>
          <div className="mt-2 text-2xl font-extrabold text-slate-900">
            {formatPercent(testMetrics?.macro_f1, 2)}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Weighted F1: {formatPercent(testMetrics?.weighted_f1, 2)}
          </div>
        </div>

        <div className="card-surface p-5">
          <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
            <Database className="h-4 w-4 text-teal-600" /> Dataset Split
          </div>
          <div className="mt-2 text-lg font-bold text-slate-900">
            {dataset?.clean_total_samples?.toLocaleString() || '—'} imgs
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {dataset?.train_samples?.toLocaleString() || '—'} /{' '}
            {dataset?.val_samples?.toLocaleString() || '—'} /{' '}
            {dataset?.test_samples?.toLocaleString() || '—'}
          </div>
        </div>
      </section>

      {/* Architecture Table */}
      <section className="card-surface p-6 space-y-4">
        <h2 className="text-lg font-bold text-slate-900">CNN Architecture Breakdown</h2>
        <div className="overflow-x-auto">
          <table className="min-w-full text-sm text-left">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase tracking-wider text-slate-500">
                <th className="py-2.5 pr-4">Stage</th>
                <th className="py-2.5 pr-4">Output Shape</th>
                <th className="py-2.5">Layer Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(modelInfo?.architecture_summary || []).map((layer) => (
                <tr key={layer.stage}>
                  <td className="py-3 pr-4 font-semibold text-slate-900 whitespace-nowrap">
                    {layer.stage}
                  </td>
                  <td className="py-3 pr-4 font-mono text-xs text-sky-700 whitespace-nowrap">
                    {layer.output_shape}
                  </td>
                  <td className="py-3 text-slate-600">{layer.details}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {Object.keys(cfg).length > 0 && (
          <div className="pt-3 border-t border-slate-100 flex flex-wrap gap-3 text-xs text-slate-600">
            <span>
              <strong>Optimizer:</strong> {String(cfg.optimizer || 'AdamW')}
            </span>
            <span>
              <strong>Scheduler:</strong> {String(cfg.scheduler || 'CosineAnnealingLR')}
            </span>
            <span>
              <strong>Batch Size:</strong> {String(cfg.batch_size || '—')}
            </span>
            <span>
              <strong>Best Epoch:</strong> {String(cfg.best_epoch || '—')} /{' '}
              {String(cfg.epochs_run || '—')}
            </span>
            <span>
              <strong>Label Smoothing:</strong> {String(cfg.label_smoothing ?? '—')}
            </span>
            {modelInfo?.artifact?.size_mb && (
              <span>
                <strong>Checkpoint Size:</strong> {modelInfo.artifact.size_mb} MB
              </span>
            )}
          </div>
        )}
      </section>

      {/* Per-class Test Metrics */}
      {testMetrics?.per_class && (
        <section className="card-surface p-6 space-y-4">
          <h2 className="text-lg font-bold text-slate-900">Per-Class Held-Out Test Metrics</h2>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm text-left">
              <thead>
                <tr className="border-b border-slate-200 text-xs uppercase tracking-wider text-slate-500">
                  <th className="py-2.5 pr-4">Class</th>
                  <th className="py-2.5 pr-4">Precision</th>
                  <th className="py-2.5 pr-4">Recall</th>
                  <th className="py-2.5 pr-4">F1-Score</th>
                  <th className="py-2.5">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(testMetrics.per_class).map(([name, m]) => (
                  <tr key={name}>
                    <td className="py-2.5 pr-4 font-semibold text-slate-900">{name}</td>
                    <td className="py-2.5 pr-4 font-mono text-slate-700">
                      {formatPercent(m.precision, 2)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-700">
                      {formatPercent(m.recall, 2)}
                    </td>
                    <td className="py-2.5 pr-4 font-mono font-semibold text-teal-700">
                      {formatPercent(m.f1_score, 2)}
                    </td>
                    <td className="py-2.5 font-mono text-slate-500">{m.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Evaluation Figures */}
      <section className="space-y-4">
        <h2 className="text-lg font-bold text-slate-900">Evaluation & Dataset Figures</h2>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
          {[
            { src: '/figures/training_curves.png', title: 'Training & Validation Curves' },
            { src: '/figures/confusion_matrix_normalized.png', title: 'Normalized Confusion Matrix' },
            { src: '/figures/per_class_metrics.png', title: 'Per-Class Precision / Recall / F1' },
            { src: '/figures/class_distribution.png', title: 'FER2013 Class Distribution' },
          ].map((fig) => (
            <div key={fig.src} className="card-surface p-4 space-y-2">
              <h3 className="text-sm font-bold text-slate-800">{fig.title}</h3>
              <img
                src={fig.src}
                alt={fig.title}
                className="w-full rounded-xl border border-slate-100 bg-white"
              />
            </div>
          ))}
        </div>
      </section>

      {/* Limitations */}
      <section className="card-surface p-6 bg-amber-50/50 border-amber-200/80 space-y-3">
        <div className="flex items-center gap-2 text-amber-800 font-bold">
          <AlertTriangle className="h-5 w-5" />
          Key Model & Dataset Limitations
        </div>
        <ul className="list-disc list-inside text-sm text-amber-900/90 space-y-1.5">
          <li>
            <strong>Severe Class Imbalance:</strong> FER2013 contains roughly 20× fewer{' '}
            <em>Disgust</em> training samples than <em>Happy</em> samples, lowering Disgust recall
            despite tempered class weighting.
          </li>
          <li>
            <strong>Low Spatial Resolution & Noise:</strong> Original images are 48×48 grayscale,
            with known web-scraping artifacts, watermarks, occasional cartoons, and ambiguous human
            annotations (~65–68% human agreement reported in literature).
          </li>
          <li>
            <strong>Face Detector Sensitivity:</strong> OpenCV Haar Cascades work best on frontal,
            well-lit faces and may miss steep profile angles, heavy occlusions, or very dark images.
          </li>
          <li>
            <strong>Not Mind Reading:</strong> Facial expression predictions reflect surface pixel
            patterns and must never be used to infer internal emotions, truthfulness, suitability for
            hiring, or mental health.
          </li>
        </ul>
      </section>
    </div>
  );
}
