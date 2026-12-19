export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string;
  cuda_available: boolean;
  version: string;
}

export interface ExpressionClassInfo {
  index: number;
  label: string;
  description: string;
  visual_cues: string[];
  disclaimer: string;
}

export interface ClassesResponse {
  num_classes: number;
  classes: ExpressionClassInfo[];
}

export interface ArchitectureLayer {
  stage: string;
  output_shape: string;
  details: string;
}

export interface PerClassMetric {
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface TestMetrics {
  test_samples: number;
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_precision: number;
  weighted_recall: number;
  weighted_f1: number;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix: number[][];
}

export interface ModelInfoResponse {
  model_name: string;
  framework: string;
  classes: string[];
  input_shape: number[];
  parameters: {
    total_parameters: number;
    trainable_parameters: number;
  };
  architecture_summary: ArchitectureLayer[];
  normalization: {
    mean: number;
    std: number;
  };
  training_config: Record<string, unknown>;
  best_validation: {
    epoch?: number;
    val_accuracy?: number;
    val_loss?: number;
  };
  test_metrics: TestMetrics | null;
  dataset_summary: {
    name?: string;
    source_mirror?: string;
    clean_total_samples?: number;
    train_samples?: number;
    val_samples?: number;
    test_samples?: number;
  } | null;
  artifact?: {
    checkpoint_path?: string;
    size_mb?: number;
  } | null;
  device: string;
  responsible_use_notice: string;
}

export interface TopPrediction {
  label: string;
  confidence: number;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface GradCAMOutputs {
  original_crop: string;
  heatmap: string;
  overlay: string;
  explanation_note: string;
}

export interface FacePrediction {
  face_id: number;
  bbox: BoundingBox;
  predicted_expression: string;
  confidence: number;
  top_three: TopPrediction[];
  all_probabilities: Record<string, number>;
  gradcam: GradCAMOutputs | null;
}

export interface PredictResponse {
  status: string;
  filename: string;
  image_width: number;
  image_height: number;
  num_faces_detected: number;
  faces: FacePrediction[];
  quality_warnings: string[];
  annotated_image: string | null;
  processing_time_ms: number;
  disclaimer: string;
}
