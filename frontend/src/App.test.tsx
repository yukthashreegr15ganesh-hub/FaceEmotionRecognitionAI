import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const mockHealth = {
  status: 'ok',
  model_loaded: true,
  device: 'cuda',
  cuda_available: true,
  version: '1.0.0',
};

const mockClasses = {
  num_classes: 7,
  classes: [
    { index: 0, label: 'Angry', description: 'Furrowed brows', visual_cues: ['Brow tension'], disclaimer: 'Visual cue only.' },
    { index: 1, label: 'Disgust', description: 'Wrinkled nose', visual_cues: ['Nose wrinkle'], disclaimer: 'Minority class.' },
    { index: 2, label: 'Fear', description: 'Widened eyes', visual_cues: ['Raised brows'], disclaimer: 'Overlap with Surprise.' },
    { index: 3, label: 'Happy', description: 'Upturned lips', visual_cues: ['Smile'], disclaimer: 'Largest class.' },
    { index: 4, label: 'Sad', description: 'Downturned mouth', visual_cues: ['Lowered gaze'], disclaimer: 'Overlap with Neutral.' },
    { index: 5, label: 'Surprise', description: 'Open jaw', visual_cues: ['Arched brows'], disclaimer: 'Overlap with Fear.' },
    { index: 6, label: 'Neutral', description: 'Relaxed face', visual_cues: ['Level brows'], disclaimer: 'Baseline.' },
  ],
};

const mockModelInfo = {
  model_name: 'EmotionCNN-v1',
  framework: 'PyTorch 2.5.1',
  classes: ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'],
  input_shape: [1, 48, 48],
  parameters: { total_parameters: 4819527, trainable_parameters: 4819527 },
  architecture_summary: [
    { stage: 'Input', output_shape: '1 × 48 × 48', details: 'Grayscale' },
  ],
  normalization: { mean: 0.5052, std: 0.2547 },
  training_config: { optimizer: 'AdamW', scheduler: 'CosineAnnealingLR', batch_size: 64, best_epoch: 10, epochs_run: 20 },
  best_validation: { epoch: 10, val_accuracy: 0.65, val_loss: 0.95 },
  test_metrics: {
    test_samples: 3572,
    test_accuracy: 0.642,
    macro_precision: 0.61,
    macro_recall: 0.58,
    macro_f1: 0.59,
    weighted_precision: 0.64,
    weighted_recall: 0.642,
    weighted_f1: 0.64,
    per_class: {
      Happy: { precision: 0.85, recall: 0.82, f1_score: 0.83, support: 878 },
    },
    confusion_matrix: [],
  },
  dataset_summary: {
    name: 'FER2013',
    clean_total_samples: 34034,
    train_samples: 26942,
    val_samples: 3520,
    test_samples: 3572,
  },
  artifact: { checkpoint_path: 'backend/models/best_emotion_cnn.pth', size_mb: 18.4 },
  device: 'cuda',
  responsible_use_notice: 'Visual predictions only.',
};

const mockPredict = {
  status: 'success',
  filename: 'face.png',
  image_width: 200,
  image_height: 200,
  num_faces_detected: 1,
  faces: [
    {
      face_id: 1,
      bbox: { x: 20, y: 20, width: 120, height: 120 },
      predicted_expression: 'Happy',
      confidence: 0.88,
      top_three: [
        { label: 'Happy', confidence: 0.88 },
        { label: 'Neutral', confidence: 0.08 },
        { label: 'Surprise', confidence: 0.02 },
      ],
      all_probabilities: {
        Happy: 0.88,
        Neutral: 0.08,
        Surprise: 0.02,
        Angry: 0.01,
        Sad: 0.005,
        Fear: 0.003,
        Disgust: 0.002,
      },
      gradcam: {
        original_crop: 'data:image/png;base64,iVBORw0KGgo=',
        heatmap: 'data:image/png;base64,iVBORw0KGgo=',
        overlay: 'data:image/png;base64,iVBORw0KGgo=',
        explanation_note: 'Attention patterns only.',
      },
    },
  ],
  quality_warnings: [],
  annotated_image: 'data:image/png;base64,iVBORw0KGgo=',
  processing_time_ms: 42.5,
  disclaimer: 'Visual predictions do not reflect true internal feelings.',
};

describe('Face Emotion Recognition AI App', () => {
  beforeEach(() => {
    window.history.pushState({}, '', '/');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/health')) {
          return new Response(JSON.stringify(mockHealth), { status: 200 });
        }
        if (url.includes('/api/v1/model-info')) {
          return new Response(JSON.stringify(mockModelInfo), { status: 200 });
        }
        if (url.includes('/api/v1/classes')) {
          return new Response(JSON.stringify(mockClasses), { status: 200 });
        }
        if (url.includes('/api/v1/predict')) {
          return new Response(JSON.stringify(mockPredict), { status: 200 });
        }
        return new Response('Not Found', { status: 404 });
      }),
    );
  });

  it('renders Home Dashboard with live model metrics and 7 classes', async () => {
    render(<App />);
    expect(screen.getByRole('heading', { name: /Face Emotion Recognition AI/i })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText('64.20%')).toBeInTheDocument();
      expect(screen.getByText('Model Ready (CUDA)')).toBeInTheDocument();
    });
    expect(screen.getByText('Happy')).toBeInTheDocument();
    expect(screen.getByText('Disgust')).toBeInTheDocument();
  });

  it('navigates across Guide, About Model, and Project Info pages', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('link', { name: /Expression Guide/i }));
    expect(screen.getByRole('heading', { name: /Expression Guide/i })).toBeInTheDocument();

    await user.click(screen.getByRole('link', { name: /About Model/i }));
    expect(screen.getByRole('heading', { name: /About the Model/i })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText(/CNN Architecture Breakdown/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole('link', { name: /Project Info/i }));
    expect(screen.getByText(/yukthashreegr15ganesh-hub/i)).toBeInTheDocument();
  });

  it('uploads an image, calls predict API, and displays Results with Grad-CAM', async () => {
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole('link', { name: /^Classifier$/i }));
    const file = new File(['dummy'], 'face.png', { type: 'image/png' });
    const input = screen.getByTestId('image-upload-input');
    await user.upload(input, file);

    const analyzeBtn = screen.getByRole('button', { name: /Analyze Expression/i });
    await waitFor(() => expect(analyzeBtn).toBeEnabled());
    await user.click(analyzeBtn);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Prediction Results/i })).toBeInTheDocument();
      expect(screen.getAllByText(/88\.0%/i).length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/Grad-CAM Visual Explanation/i)).toBeInTheDocument();
    });
  });

  it('rejects unsupported file types with an inline error alert', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('link', { name: /^Classifier$/i }));

    const badFile = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    const input = screen.getByTestId('image-upload-input') as HTMLInputElement;
    // Bypass accept attribute filtering for unit test
    Object.defineProperty(input, 'files', { value: [badFile] });
    input.dispatchEvent(new Event('change', { bubbles: true }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/Unsupported file type/i);
    });
  });
});
