import { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Home,
  Info,
  Menu,
  ScanFace,
  ShieldAlert,
  X,
} from 'lucide-react';
import type { HealthResponse } from '../types/api';

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: Home },
  { to: '/classify', label: 'Classifier', icon: ScanFace },
  { to: '/results', label: 'Results', icon: BarChart3 },
  { to: '/guide', label: 'Expression Guide', icon: BookOpen },
  { to: '/about', label: 'About Model', icon: Cpu },
  { to: '/contact', label: 'Project Info', icon: Info },
];

interface LayoutProps {
  health: HealthResponse | null;
  healthLoading: boolean;
  children: React.ReactNode;
}

export function Layout({ health, healthLoading, children }: LayoutProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const statusPill = healthLoading ? (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
      <span className="h-2 w-2 rounded-full bg-slate-400 animate-pulse" />
      Checking API...
    </span>
  ) : health?.model_loaded ? (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 border border-emerald-200 px-3 py-1 text-xs font-medium text-emerald-700">
      <span className="h-2 w-2 rounded-full bg-emerald-500" />
      Model Ready ({health.device.toUpperCase()})
    </span>
  ) : (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 border border-amber-200 px-3 py-1 text-xs font-medium text-amber-700">
      <Activity className="h-3.5 w-3.5" />
      API Offline
    </span>
  );

  return (
    <div className="min-h-screen flex flex-col">
      <header className="sticky top-0 z-40 bg-white/85 backdrop-blur-md border-b border-slate-200/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <NavLink to="/" className="flex items-center gap-2.5 shrink-0">
            <div className="h-9 w-9 rounded-xl gradient-primary flex items-center justify-center shadow-sm">
              <ScanFace className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-900 leading-none">
                FaceEmotion<span className="text-teal-600">AI</span>
              </div>
              <div className="text-[11px] text-slate-500 leading-tight">
                FER2013 • PyTorch CNN
              </div>
            </div>
          </NavLink>

          <nav className="hidden lg:flex items-center gap-1" aria-label="Main navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                className={({ isActive }) =>
                  `inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-sm font-medium transition-all ${
                    isActive
                      ? 'bg-sky-50 text-sky-700 border border-sky-200/80 shadow-xs'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            <div className="hidden sm:block">{statusPill}</div>
            <button
              type="button"
              onClick={() => setMobileOpen((prev) => !prev)}
              className="lg:hidden inline-flex items-center justify-center h-9 w-9 rounded-xl border border-slate-200 text-slate-700 hover:bg-slate-100"
              aria-label="Toggle navigation menu"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div className="lg:hidden border-t border-slate-200 bg-white px-4 py-3 space-y-1">
            <div className="pb-2 sm:hidden">{statusPill}</div>
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-sm font-medium ${
                    isActive
                      ? 'bg-sky-50 text-sky-700'
                      : 'text-slate-700 hover:bg-slate-100'
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </div>
        )}
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {children}
      </main>

      <footer className="border-t border-slate-200/80 bg-white/70 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-start gap-2 max-w-2xl">
            <ShieldAlert className="h-4 w-4 text-teal-600 shrink-0 mt-0.5" />
            <p>
              <strong>Responsible-use notice:</strong> Visual expression predictions are derived solely from FER2013
              pixel patterns and do not represent true feelings, personality, intentions, or mental health. No face
              identification is performed.
            </p>
          </div>
          <div className="shrink-0 text-slate-400">
            Project #37 • CSE-AIML Portfolio
          </div>
        </div>
      </footer>
    </div>
  );
}
