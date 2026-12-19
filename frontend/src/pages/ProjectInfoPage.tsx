import { Code2, Database, Github, ShieldAlert } from 'lucide-react';

const TECH_STACK = [
  { group: 'Deep Learning & ML', items: ['PyTorch (Custom 4-Block CNN)', 'Grad-CAM Explainability', 'scikit-learn', 'NumPy & Pandas', 'Matplotlib & Seaborn'] },
  { group: 'Computer Vision & API', items: ['FastAPI + Uvicorn', 'OpenCV Haar Cascades', 'Pillow (Image Validation)', 'Pydantic v2', 'Swagger / OpenAPI Docs'] },
  { group: 'Frontend Dashboard', items: ['React 18 + Vite', 'TypeScript (Strict)', 'Tailwind CSS', 'React Router', 'Lucide Icons & Vitest'] },
];

export function ProjectInfoPage() {
  return (
    <div className="space-y-6">
      <div className="max-w-3xl">
        <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
          Project Information
        </h1>
        <p className="text-slate-600 mt-1 text-sm sm:text-base">
          Project #37 — Face Emotion Recognition AI, built as an open-source, practical deep
          learning portfolio application.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="card-surface p-6 space-y-3">
          <h2 className="text-lg font-bold text-slate-900">Project Overview</h2>
          <p className="text-sm text-slate-600 leading-relaxed">
            This project demonstrates a complete end-to-end ML engineering workflow: dataset
            integrity verification and duplicate-leakage removal, PyTorch CNN design and training
            with early stopping and class imbalance mitigation, quantitative test-set evaluation,
            Grad-CAM visual explanations, a validated FastAPI inference server with multi-face
            detection, and a responsive React + TypeScript dashboard.
          </p>
          <div className="pt-3 border-t border-slate-100 flex items-center gap-2 text-sm text-slate-700">
            <Github className="h-4 w-4 text-slate-800" />
            <span>GitHub User:</span>
            <span className="font-mono font-semibold text-sky-700">
              yukthashreegr15ganesh-hub
            </span>
          </div>
        </section>

        <section className="card-surface p-6 space-y-3">
          <div className="flex items-center gap-2">
            <Database className="h-5 w-5 text-teal-600" />
            <h2 className="text-lg font-bold text-slate-900">Dataset Acknowledgement</h2>
          </div>
          <p className="text-sm text-slate-600 leading-relaxed">
            Uses the canonical <strong>FER2013</strong> dataset from the{' '}
            <em>ICML 2013 Challenges in Representation Learning: Facial Expression Recognition
            Challenge</em> (Goodfellow et al., 2013), acquired from the public Hugging Face mirror{' '}
            <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded font-mono">
              AutumnQiu/fer2013
            </code>{' '}
            for educational and research use.
          </p>
          <p className="text-xs text-slate-500">
            No paid APIs, commercial datasets, or billing-required cloud services are used anywhere
            in this project.
          </p>
        </section>
      </div>

      <section className="card-surface p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Code2 className="h-5 w-5 text-sky-600" />
          <h2 className="text-lg font-bold text-slate-900">Technology Stack</h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {TECH_STACK.map((col) => (
            <div key={col.group} className="rounded-xl bg-slate-50 border border-slate-200/80 p-4">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2.5">
                {col.group}
              </h3>
              <ul className="space-y-1.5 text-sm text-slate-700 font-medium">
                {col.items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      <section className="card-surface p-6 border-teal-200 bg-gradient-to-br from-teal-50/60 to-sky-50/60 space-y-3">
        <div className="flex items-center gap-2 text-teal-800 font-bold">
          <ShieldAlert className="h-5 w-5" />
          Responsible-Use Disclaimer
        </div>
        <p className="text-sm text-slate-700 leading-relaxed">
          Facial expression classification models detect statistical correlations between facial
          pixel geometry and crowd-sourced category labels. They <strong>do not</strong> measure a
          person&apos;s authentic emotions, mood, personality, trustworthiness, intentions, or mental
          health. Cultural context, lighting, neurodivergence, and natural resting expressions
          heavily influence appearance. This software is strictly intended for educational
          exploration, portfolio demonstration, and transparent computer vision research.
        </p>
      </section>
    </div>
  );
}
