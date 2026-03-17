import client from "./client";
import type { MetricMap, MetricSeries } from "../types";

export const getMetrics = (runId: string) =>
  client.get<MetricMap>(`/runs/${runId}/metrics`).then((r) => r.data);

export const getMetricSeries = (runId: string, key: string) =>
  client.get<MetricSeries>(`/runs/${runId}/metrics/${key}`).then((r) => r.data);

export const compareMetrics = (runIds: string[], keys: string[]) =>
  client
    .post<Record<string, MetricMap>>("/compare/metrics", { run_ids: runIds, keys })
    .then((r) => r.data);
