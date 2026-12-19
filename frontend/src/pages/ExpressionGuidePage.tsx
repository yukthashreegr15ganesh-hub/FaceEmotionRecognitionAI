import { AlertCircle, CheckCircle2 } from 'lucide-react';
import type { ExpressionClassInfo, ModelInfoResponse } from '../types/api';
import { formatPercent, getEmotionStyle } from '../utils/emotionTheme';

interface ExpressionGuidePageProps {
  classes: ExpressionClassInfo[];
  modelInfo: ModelInfoResponse | null;
}

export function ExpressionGuidePage({ classes, modelInfo }: ExpressionGuidePageProps) {
  const perClass = modelInfo?.test_metrics?.per_class;

  return (
    <div className="space-y-6">
      <div className="max-w-3xl">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
          Expression Guide
        </h1>
        <p className="text-slate-600 mt-1 text-sm sm:text-base">
          An educational overview of the seven FER2013 facial expression categories, typical visual
          cues observed in 48×48 grayscale imagery, and known overlap ambiguities.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {classes.map((cls) => {
          const style = getEmotionStyle(cls.label);
          const metric = perClass?.[cls.label];
          return (
            <article
              key={cls.label}
              className={`card-surface p-6 bg-gradient-to-br ${style.softBg} flex flex-col justify-between space-y-4`}
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-3">
                    <span className="text-3xl">{style.emoji}</span>
                    <div>
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Class Index {cls.index}
                      </span>
                      <h2 className="text-xl font-bold text-slate-900">{cls.label}</h2>
                    </div>
                  </div>
                  {metric && (
                    <div className="text-right">
                      <div className="text-[11px] text-slate-500">Test Support</div>
                      <div className="text-sm font-bold text-slate-800">
                        {metric.support.toLocaleString()} imgs
                      </div>
                    </div>
                  )}
                </div>

                <p className="text-sm text-slate-600 leading-relaxed">{cls.description}</p>

                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wide text-slate-500 mb-2">
                    Common Visual Cues
                  </h3>
                  <ul className="space-y-1.5">
                    {cls.visual_cues.map((cue) => (
                      <li key={cue} className="flex items-center gap-2 text-xs text-slate-700">
                        <CheckCircle2 className="h-3.5 w-3.5 text-teal-600 shrink-0" />
                        <span>{cue}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div className="space-y-3 pt-3 border-t border-slate-200/70">
                {metric && (
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="rounded-lg bg-white/90 border border-slate-200/80 py-1.5">
                      <div className="text-[10px] text-slate-500 uppercase">Precision</div>
                      <div className="text-xs font-bold text-slate-800">
                        {formatPercent(metric.precision, 1)}
                      </div>
                    </div>
                    <div className="rounded-lg bg-white/90 border border-slate-200/80 py-1.5">
                      <div className="text-[10px] text-slate-500 uppercase">Recall</div>
                      <div className="text-xs font-bold text-slate-800">
                        {formatPercent(metric.recall, 1)}
                      </div>
                    </div>
                    <div className="rounded-lg bg-white/90 border border-slate-200/80 py-1.5">
                      <div className="text-[10px] text-slate-500 uppercase">F1-Score</div>
                      <div className="text-xs font-bold text-slate-800">
                        {formatPercent(metric.f1_score, 1)}
                      </div>
                    </div>
                  </div>
                )}

                <div className="flex items-start gap-2 text-xs text-slate-500">
                  <AlertCircle className="h-3.5 w-3.5 text-amber-600 shrink-0 mt-0.5" />
                  <span>{cls.disclaimer}</span>
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
