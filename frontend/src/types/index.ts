export interface Run {
  id: string;
  name: string;
  description: string;
  tags: string[];
  status: "running" | "finished" | "failed" | "killed";
  created_at: string;
  finished_at: string | null;
  config: Record<string, unknown>;
  latest_metrics: Record<string, number>;
}

export interface MetricSeries {
  key: string;
  steps: number[];
  values: number[];
  wall_times: number[];
}

export type MetricMap = Record<string, MetricSeries>;

export interface Artifact {
  id: number;
  run_id: string;
  name: string;
  category: "checkpoint" | "image_grid" | "csv" | "energy_surface" | string;
  path: string;
  size_bytes: number;
  step: number | null;
  created_at: string;
  meta: Record<string, unknown>;
}

export interface Dataset {
  id: string;
  name: string;
  root_path: string;
  num_samples: number;
  num_classes: number | null;
  image_shape: number[] | null;
  stats: Record<string, unknown>;
  registered_at: string;
  meta: Record<string, unknown>;
}

export interface DatasetSample {
  url: string;
  label: number | null;
  filename: string;
}

export interface SSEMetricEvent {
  type: "metric";
  key: string;
  step: number;
  value: number;
  wall_time: number;
  epoch?: number | null;
}

export interface SSEStatusEvent {
  type: "status";
  status: Run["status"];
  finished_at?: string;
}

export type SSEEvent = SSEMetricEvent | SSEStatusEvent;
