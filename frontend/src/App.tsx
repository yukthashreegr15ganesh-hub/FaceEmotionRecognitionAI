import { useEffect, useState } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { fetchClasses, fetchHealth, fetchModelInfo } from './api/client';
import { Layout } from './components/Layout';
import { PredictionProvider } from './context/PredictionContext';
import { AboutModelPage } from './pages/AboutModelPage';
import { ClassifierPage } from './pages/ClassifierPage';
import { ExpressionGuidePage } from './pages/ExpressionGuidePage';
import { HomeDashboard } from './pages/HomeDashboard';
import { ProjectInfoPage } from './pages/ProjectInfoPage';
import { ResultsPage } from './pages/ResultsPage';
import type { ExpressionClassInfo, HealthResponse, ModelInfoResponse } from './types/api';

const FALLBACK_CLASSES: ExpressionClassInfo[] = [
  { index: 0, label: 'Angry', description: 'Furrowed brows, tense eyes, and tightened lips.', visual_cues: ['Lowered inner eyebrows', 'Tense eyelids', 'Tightened mouth'], disclaimer: 'Visual cue category only.' },
  { index: 1, label: 'Disgust', description: 'Wrinkled nose bridge and raised upper lip.', visual_cues: ['Wrinkled nose', 'Raised upper lip', 'Narrowed lower eyelids'], disclaimer: 'Minority class in FER2013.' },
  { index: 2, label: 'Fear', description: 'Raised brows, widened eyes, and stretched mouth.', visual_cues: ['Raised pulled-together brows', 'Widened eyes', 'Tense open lips'], disclaimer: 'Often confused with Surprise.' },
  { index: 3, label: 'Happy', description: 'Upturned mouth corners and raised cheeks.', visual_cues: ['Smile corners', 'Elevated cheeks', 'Crinkled eye corners'], disclaimer: 'Largest class in FER2013.' },
  { index: 4, label: 'Sad', description: 'Drooping mouth corners and raised inner brows.', visual_cues: ['Raised inner brows', 'Downturned mouth', 'Lowered gaze'], disclaimer: 'May overlap with Neutral.' },
  { index: 5, label: 'Surprise', description: 'Arched eyebrows, widened eyes, and open jaw.', visual_cues: ['Arched eyebrows', 'Widened eyes', 'Oval open mouth'], disclaimer: 'Shares cues with Fear.' },
  { index: 6, label: 'Neutral', description: 'Relaxed resting facial posture with minimal tension.', visual_cues: ['Level eyebrows', 'Natural eyelids', 'Relaxed lips'], disclaimer: 'Visual baseline only.' },
];

export function AppContent() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [classes, setClasses] = useState<ExpressionClassInfo[]>(FALLBACK_CLASSES);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function loadInitial() {
      setLoading(true);
      try {
        const [h, m, c] = await Promise.all([
          fetchHealth(),
          fetchModelInfo(),
          fetchClasses(),
        ]);
        if (!active) return;
        setHealth(h);
        setModelInfo(m);
        setClasses(c.classes);
        setError(null);
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Unable to connect to backend API.');
      } finally {
        if (active) setLoading(false);
      }
    }
    loadInitial();
    return () => {
      active = false;
    };
  }, []);

  return (
    <Layout health={health} healthLoading={loading}>
      <Routes>
        <Route
          path="/"
          element={
            <HomeDashboard
              modelInfo={modelInfo}
              classes={classes}
              loading={loading}
              error={error}
            />
          }
        />
        <Route path="/classify" element={<ClassifierPage />} />
        <Route path="/results" element={<ResultsPage />} />
        <Route
          path="/guide"
          element={<ExpressionGuidePage classes={classes} modelInfo={modelInfo} />}
        />
        <Route path="/about" element={<AboutModelPage modelInfo={modelInfo} loading={loading} />} />
        <Route path="/contact" element={<ProjectInfoPage />} />
      </Routes>
    </Layout>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <PredictionProvider>
        <AppContent />
      </PredictionProvider>
    </BrowserRouter>
  );
}
