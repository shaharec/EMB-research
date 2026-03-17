import client from "./client";
import type { Run } from "../types";

export const getRuns = (params?: { status?: string; tag?: string }) =>
  client.get<Run[]>("/runs", { params }).then((r) => r.data);

export const getRun = (id: string) =>
  client.get<Run>(`/runs/${id}`).then((r) => r.data);

export const deleteRun = (id: string) =>
  client.delete(`/runs/${id}`);
