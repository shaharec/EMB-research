import { useState, useCallback } from "react";
import { useSSE } from "../hooks/useSSE";
import MetricChart from "./MetricChart";
import type { MetricSeries, SSEEvent, Run } from "../types";

interface Props {
  runId: string;
  initialStatus: Run["status"];
}

const COLORS = ["#6366f1", "#22d3ee", "#f59e0b", "#10b981", "#ef4444", "#a78bfa"];

export default function LiveFeed({ runId, initialStatus }: Props) {
  const [status, setStatus] = useState(initialStatus);
  const [seriesMap, setSeriesMap] = useState<Record<string, MetricSeries>>({});

  const handleEvent = useCallback((event: SSEEvent) => {
    if (event.type === "metric") {
      setSeriesMap((prev) => {
        const existing = prev[event.key] ?? { key: event.key, steps: [], values: [], wall_times: [] };
        return {
          ...prev,
          [event.key]: {
            ...existing,
            steps: [...existing.steps, event.step],
            values: [...existing.values, event.value],
            wall_times: [...existing.wall_times, event.wall_time],
          },
        };
      });
    } else if (event.type === "status") {
      setStatus(event.status);
    }
  }, []);

  useSSE(status === "running" ? runId : null, handleEvent);

  const keys = Object.keys(seriesMap);

  if (keys.length === 0) {
    return (
      <div style={{ color: "#64748b", padding: "24px 0", textAlign: "center" }}>
        {status === "running" ? "Waiting for metrics..." : "No live data"}
      </div>
    );
  }

  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
        <span style={{
          display: "inline-block", width: 8, height: 8, borderRadius: "50%",
          background: status === "running" ? "#22c55e" : "#64748b",
          animation: status === "running" ? "pulse 1.5s infinite" : undefined,
        }} />
        <span style={{ fontSize: 13, color: "#94a3b8" }}>
          {status === "running" ? "Live" : status}
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))", gap: 16 }}>
        {keys.map((key, i) => (
          <MetricChart key={key} series={seriesMap[key]} color={COLORS[i % COLORS.length]} />
        ))}
      </div>
    </div>
  );
}
