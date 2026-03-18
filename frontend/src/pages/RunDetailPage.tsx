import { useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { getRun } from "../api/runs";
import { getMetrics } from "../api/metrics";
import { getArtifacts } from "../api/artifacts";
import MetricChart from "../components/MetricChart";
import LiveFeed from "../components/LiveFeed";
import ArtifactGallery from "../components/ArtifactGallery";
import GenerationPanel from "../components/GenerationPanel";

const COLORS = ["#6366f1", "#22d3ee", "#f59e0b", "#10b981", "#ef4444", "#a78bfa"];
const TABS = ["Live", "Metrics", "Artifacts", "Generate", "Config"] as const;
type Tab = (typeof TABS)[number];

export default function RunDetailPage() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const [tab, setTab] = useState<Tab>("Live");

  const { data: run } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => getRun(runId!),
    refetchInterval: (query) =>
      (query.state.data as typeof run)?.status === "running" ? 15_000 : false,
  });

  const { data: metrics = {} } = useQuery({
    queryKey: ["metrics", runId],
    queryFn: () => getMetrics(runId!),
    enabled: tab === "Metrics",
  });

  const { data: artifacts = [] } = useQuery({
    queryKey: ["artifacts", runId],
    queryFn: () => getArtifacts(runId!),
    enabled: tab === "Artifacts" || tab === "Generate",
  });

  if (!run) return <div style={{ padding: 32, color: "#64748b" }}>Loading...</div>;

  return (
    <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
      <button
        onClick={() => navigate("/runs")}
        style={{ background: "none", border: "none", color: "#6366f1", cursor: "pointer", fontSize: 13, marginBottom: 16 }}
      >
        ← Back to runs
      </button>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 24 }}>
        <div>
          <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4 }}>{run.name}</h1>
          <p style={{ color: "#64748b", fontSize: 13 }}>
            {run.tags.map((t) => (
              <span key={t} style={{ background: "#2d3748", borderRadius: 4, padding: "2px 6px", marginRight: 4, fontSize: 11 }}>{t}</span>
            ))}
          </p>
        </div>
        <span style={{ background: "#1a1f2e", padding: "6px 14px", borderRadius: 20, fontSize: 13, color: "#94a3b8" }}>
          {run.status}
        </span>
      </div>

      {/* Tabs */}
      <div style={{ display: "flex", gap: 4, marginBottom: 24, borderBottom: "1px solid #1a1f2e" }}>
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            style={{
              background: "none", border: "none", cursor: "pointer", fontSize: 14,
              color: tab === t ? "#818cf8" : "#64748b",
              borderBottom: tab === t ? "2px solid #818cf8" : "2px solid transparent",
              padding: "8px 16px", transition: "color 0.1s",
            }}
          >
            {t}
          </button>
        ))}
      </div>

      {tab === "Live" && <LiveFeed runId={run.id} initialStatus={run.status} />}

      {tab === "Metrics" && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(380px, 1fr))", gap: 16 }}>
          {Object.entries(metrics).map(([key, series], i) => (
            <MetricChart key={key} series={series} color={COLORS[i % COLORS.length]} />
          ))}
        </div>
      )}

      {tab === "Artifacts" && <ArtifactGallery artifacts={artifacts} />}

      {tab === "Generate" && (
        <GenerationPanel
          run={run}
          checkpoints={artifacts.filter((a) => a.category === "checkpoint")}
        />
      )}

      {tab === "Config" && (
        <pre style={{ background: "#1a1f2e", padding: 20, borderRadius: 8, fontSize: 13, color: "#94a3b8", overflowX: "auto" }}>
          {JSON.stringify(run.config, null, 2)}
        </pre>
      )}
    </div>
  );
}
