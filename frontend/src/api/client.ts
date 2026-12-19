import type {
  ClassesResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictResponse,
} from '../types/api';

const RAW_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
export const API_BASE_URL = RAW_BASE.replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === 'string') return data.detail;
    return `Request failed with status ${res.status}`;
  } catch {
    return `Request failed with status ${res.status}`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) throw new ApiError(await parseError(res), res.status);
  return res.json();
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/model-info`);
  if (!res.ok) throw new ApiError(await parseError(res), res.status);
  return res.json();
}

export async function fetchClasses(): Promise<ClassesResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/classes`);
  if (!res.ok) throw new ApiError(await parseError(res), res.status);
  return res.json();
}

export async function predictExpression(
  file: File,
  includeGradcam: boolean = true,
): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(
    `${API_BASE_URL}/api/v1/predict?include_gradcam=${includeGradcam ? 'true' : 'false'}`,
    {
      method: 'POST',
      body: formData,
    },
  );
  if (!res.ok) {
    throw new ApiError(await parseError(res), res.status);
  }
  return res.json();
}
