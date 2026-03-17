import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getDatasetSamples, triggerScan } from "../api/datasets";
import type { Dataset } from "../types";

interface Props {
  dataset: Dataset;
}

export default function DatasetBrowser({ dataset }: Props) {
  const [page, setPage] = useState(0);
  const limit = 32;

  const { data: samples, isLoading } = useQuery({
    queryKey: ["dataset-samples", dataset.id, page],
    queryFn: () => getDatasetSamples(dataset.id, page, limit),
  });

  return (
    <div>
      <div style={{ display: "flex", gap: 16, marginBottom: 16, flexWrap: "wrap" }}>
        <Stat label="Samples" value={dataset.num_samples.toLocaleString()} />
        {dataset.num_classes != null && <Stat label="Classes" value={String(dataset.num_classes)} />}
        {dataset.image_shape && <Stat label="Shape" value={dataset.image_shape.join(" × ")} />}
        <button
          onClick={() => triggerScan(dataset.id)}
          style={{ marginLeft: "auto", background: "#2d3748", border: "none", color: "#94a3b8", borderRadius: 6, padding: "6px 14px", cursor: "pointer", fontSize: 13 }}
        >
          Re-scan
        </button>
      </div>

      {isLoading ? (
        <div style={{ color: "#64748b", textAlign: "center", padding: 32 }}>Loading samples...</div>
      ) : (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(80px, 1fr))", gap: 4 }}>
            {(samples ?? []).map((s) => (
              <div key={s.filename} style={{ position: "relative" }}>
                <img
                  src={s.url}
                  alt={s.filename}
                  style={{ width: "100%", aspectRatio: "1", objectFit: "cover", display: "block", borderRadius: 4 }}
                  loading="lazy"
                />
                {s.label != null && (
                  <span style={{
                    position: "absolute", bottom: 2, right: 4,
                    background: "rgba(0,0,0,0.6)", color: "#e2e8f0",
                    fontSize: 10, padding: "1px 4px", borderRadius: 3,
                  }}>
                    {s.label}
                  </span>
                )}
              </div>
            ))}
          </div>

          <div style={{ display: "flex", gap: 8, marginTop: 12, alignItems: "center" }}>
            <button
              disabled={page === 0}
              onClick={() => setPage((p) => p - 1)}
              style={{ background: "#2d3748", border: "none", color: "#94a3b8", padding: "6px 14px", borderRadius: 6, cursor: page === 0 ? "not-allowed" : "pointer", opacity: page === 0 ? 0.4 : 1 }}
            >
              Prev
            </button>
            <span style={{ color: "#64748b", fontSize: 13 }}>Page {page + 1}</span>
            <button
              disabled={(samples ?? []).length < limit}
              onClick={() => setPage((p) => p + 1)}
              style={{ background: "#2d3748", border: "none", color: "#94a3b8", padding: "6px 14px", borderRadius: 6, cursor: (samples ?? []).length < limit ? "not-allowed" : "pointer", opacity: (samples ?? []).length < limit ? 0.4 : 1 }}
            >
              Next
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ background: "#1a1f2e", borderRadius: 8, padding: "10px 16px" }}>
      <p style={{ fontSize: 11, color: "#64748b", marginBottom: 2 }}>{label}</p>
      <p style={{ fontSize: 18, fontWeight: 600, color: "#e2e8f0" }}>{value}</p>
    </div>
  );
}
