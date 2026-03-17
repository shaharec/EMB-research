import client from "./client";
import type { Dataset, DatasetSample } from "../types";

export const getDatasets = () =>
  client.get<Dataset[]>("/datasets").then((r) => r.data);

export const getDataset = (id: string) =>
  client.get<Dataset>(`/datasets/${id}`).then((r) => r.data);

export const getDatasetSamples = (id: string, page = 0, limit = 32) =>
  client
    .get<DatasetSample[]>(`/datasets/${id}/samples`, { params: { page, limit } })
    .then((r) => r.data);

export const triggerScan = (id: string) =>
  client.post<Dataset>(`/datasets/${id}/scan`).then((r) => r.data);
