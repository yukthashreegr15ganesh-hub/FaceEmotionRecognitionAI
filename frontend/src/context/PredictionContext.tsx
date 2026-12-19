import React, { createContext, useContext, useState } from 'react';
import type { PredictResponse } from '../types/api';

interface PredictionContextValue {
  lastResult: PredictResponse | null;
  lastPreviewUrl: string | null;
  setPrediction: (result: PredictResponse, previewUrl: string | null) => void;
  clearPrediction: () => void;
}

const PredictionContext = createContext<PredictionContextValue | undefined>(undefined);

export function PredictionProvider({ children }: { children: React.ReactNode }) {
  const [lastResult, setLastResult] = useState<PredictResponse | null>(null);
  const [lastPreviewUrl, setLastPreviewUrl] = useState<string | null>(null);

  const setPrediction = (result: PredictResponse, previewUrl: string | null) => {
    setLastResult(result);
    setLastPreviewUrl(previewUrl);
  };

  const clearPrediction = () => {
    setLastResult(null);
    setLastPreviewUrl(null);
  };

  return (
    <PredictionContext.Provider value={{ lastResult, lastPreviewUrl, setPrediction, clearPrediction }}>
      {children}
    </PredictionContext.Provider>
  );
}

export function usePrediction() {
  const ctx = useContext(PredictionContext);
  if (!ctx) throw new Error('usePrediction must be used inside PredictionProvider');
  return ctx;
}
