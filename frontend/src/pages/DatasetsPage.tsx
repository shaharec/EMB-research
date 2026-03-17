import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getDatasets } from "../api/datasets";
import DatasetBrowser from "../components/DatasetBrowser";
import type { Dataset } from "../types";

export default function DatasetsPage() {
  const [selected, setSelected] = useState<Dataset | null>(null);

  const { data: datasets = [], isLoading } = useQuery({
    queryKey: ["datasets"],
    queryFn: getDatasets,
  });

  return (
    <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 24 }}>Datasets</h1>

      {isLoading ? (
        <div style={{ color: "#64748b" }}>Loading...</div>
      ) : datasets.length === 0 ? (
        <div style={{ color: "#64748b" }}>
          No datasets registered. Register one via
          <code style={{ background: "#1a1f2e", padding: "2px 6px", borderRadius: 4, marginLeft: 4 }}>
            POST /api/datasets
          </code>
        </div>
      ) : (
        <div style={{ display: "flex", gap: 24 }}>
          {/* Sidebar */}
          <div style={{ width: 200, flexShrink: 0 }}>
            {datasets.map((d) => (
              <button
                key={d.id}
                onClick={() => setSelected(d)}
                style={{
                  display: "block", width: "100%", textAlign: "left",
                  background: selected?.id === d.id ? "#6366f1" : "#1a1f2e",
                  border: "none", borderRadius: 6, color: "#e2e8f0",
                  padding: "10px 14px", cursor: "pointer", fontSize: 13, marginBottom: 4,
                }}
              >
                <span style={{ fontWeight: 500 }}>{d.name}</span>
                <br />
                <span style={{ fontSize: 11, color: selected?.id === d.id ? "#c7d2fe" : "#64748b" }}>
                  {d.num_samples.toLocaleString()} samples
                </span>
              </button>
            ))}
          </div>

          {/* Content */}
          <div style={{ flex: 1 }}>
            {selected ? (
              <DatasetBrowser dataset={selected} />
            ) : (
              <div style={{ color: "#64748b", padding: "32px 0" }}>Select a dataset</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
