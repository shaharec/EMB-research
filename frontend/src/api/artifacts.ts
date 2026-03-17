import client from "./client";
import type { Artifact } from "../types";

export const getArtifacts = (runId: string, category?: string) =>
  client
    .get<Artifact[]>(`/runs/${runId}/artifacts`, { params: { category } })
    .then((r) => r.data);
