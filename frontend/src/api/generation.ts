import client from "./client";
import type { GenerationJob } from "../types";

export interface GenerationJobCreate {
  checkpoint_artifact_id: number;
  sampler_cfg: Record<string, unknown>;
  n_samples: number;
}

export const submitGenerationJob = (runId: string, body: GenerationJobCreate) =>
  client.post<GenerationJob>(`/runs/${runId}/generation`, body).then((r) => r.data);

export const getGenerationJobs = (runId: string) =>
  client.get<GenerationJob[]>(`/runs/${runId}/generation`).then((r) => r.data);

export const getGenerationJob = (runId: string, jobId: string) =>
  client.get<GenerationJob>(`/runs/${runId}/generation/${jobId}`).then((r) => r.data);
