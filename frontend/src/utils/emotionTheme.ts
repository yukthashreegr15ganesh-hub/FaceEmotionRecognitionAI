export interface EmotionStyle {
  badge: string;
  bar: string;
  ring: string;
  softBg: string;
  emoji: string;
  text: string;
}

export const EMOTION_STYLES: Record<string, EmotionStyle> = {
  Angry: {
    badge: 'bg-rose-50 text-rose-700 border-rose-200',
    bar: 'bg-rose-500',
    ring: 'ring-rose-200',
    softBg: 'from-rose-50 to-white',
    emoji: '😠',
    text: 'text-rose-700',
  },
  Disgust: {
    badge: 'bg-lime-50 text-lime-700 border-lime-200',
    bar: 'bg-lime-600',
    ring: 'ring-lime-200',
    softBg: 'from-lime-50 to-white',
    emoji: '🤢',
    text: 'text-lime-700',
  },
  Fear: {
    badge: 'bg-violet-50 text-violet-700 border-violet-200',
    bar: 'bg-violet-500',
    ring: 'ring-violet-200',
    softBg: 'from-violet-50 to-white',
    emoji: '😨',
    text: 'text-violet-700',
  },
  Happy: {
    badge: 'bg-amber-50 text-amber-700 border-amber-200',
    bar: 'bg-amber-500',
    ring: 'ring-amber-200',
    softBg: 'from-amber-50 to-white',
    emoji: '😊',
    text: 'text-amber-700',
  },
  Sad: {
    badge: 'bg-sky-50 text-sky-700 border-sky-200',
    bar: 'bg-sky-600',
    ring: 'ring-sky-200',
    softBg: 'from-sky-50 to-white',
    emoji: '😢',
    text: 'text-sky-700',
  },
  Surprise: {
    badge: 'bg-teal-50 text-teal-700 border-teal-200',
    bar: 'bg-teal-500',
    ring: 'ring-teal-200',
    softBg: 'from-teal-50 to-white',
    emoji: '😮',
    text: 'text-teal-700',
  },
  Neutral: {
    badge: 'bg-slate-100 text-slate-700 border-slate-200',
    bar: 'bg-slate-500',
    ring: 'ring-slate-200',
    softBg: 'from-slate-50 to-white',
    emoji: '😐',
    text: 'text-slate-700',
  },
};

export function getEmotionStyle(label: string): EmotionStyle {
  return EMOTION_STYLES[label] || EMOTION_STYLES.Neutral;
}

export function formatPercent(value: number | undefined | null, digits: number = 1): string {
  if (value === undefined || value === null || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(digits)}%`;
}
