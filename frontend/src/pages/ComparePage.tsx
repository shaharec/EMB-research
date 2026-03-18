import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useCompareStore } from "../store/compareStore";
import { compareMetrics } from "../api/metrics";
import { getRuns } from "../api/runs";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import type { MetricSeries } from "../types";

const COLORS = ["#6366f1", "#22d3ee", "#f59e0b", "#10b981", "#ef4444", "#a78bfa"];

export default function ComparePage() {
  const { selectedIds } = useCompareStore();
  const [selectedKey, setSelectedKey] = useState<string | null>(null);

  const { data: runs = [] } = useQuery({
    queryKey: ["runs"],
    queryFn: () => getRuns(),
  });

  const runNames = Object.fromEntries(runs.map((r) => [r.id, r.name]));

  // First fetch all metrics for selected runs to discover keys
  const { data: allMetrics } = useQuery({
    queryKey: ["compare-all", selectedIds],
    queryFn: () =>
      compareMetrics(selectedIds, [
        "train/loss", "train/cd_loss", "train/energy_gap",
        "eval/fid", "eval/is_mean", "eval/energy_gap",
        "train/ddpm_loss", "train/dsm_loss",
      ]),
    enabled: selectedIds.length >= 2,
  });

  const availableKeys = allMetrics
    ? Array.from(new Set(Object.values(allMetrics).flatMap((m) => Object.keys(m))))
    : [];

  const activeKey = selectedKey ?? availableKeys[0] ?? null;

  function buildChartData(key: string) {
    if (!allMetrics) return [];
    const allSteps = Array.from(
      new Set(
        selectedIds.flatMap((id) => allMetrics[id]?.[key]?.steps ?? [])
      )
    ).sort((a, b) => a - b);

    return allSteps.map((step) => {
      const point: Record<string, number> = { step };
      for (const id of selectedIds) {
        const series = allMetrics[id]?.[key];
        if (!series) continue;
        const idx = series.steps.indexOf(step);
        if (idx !== -1) point[id] = series.values[idx];
      }
      return point;
    });
  }

  if (selectedIds.length < 2) {
    return (
      <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
        <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 16 }}>Compare Runs</h1>
        <p style={{ color: "#64748b" }}>Select at least 2 runs from the Experiments page to compare.</p>
      </div>
    );
  }

  return (
    <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 24 }}>Compare Runs</h1>

      {/* Key selector */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 24 }}>
        {availableKeys.map((k) => (
          <button
            key={k}
            onClick={() => setSelectedKey(k)}
            style={{
              background: activeKey === k ? "#6366f1" : "#1a1f2e",
              border: "none", borderRadius: 6, color: "#e2e8f0",
              padding: "6px 14px", cursor: "pointer", fontSize: 13,
            }}
          >
            {k}
          </button>
        ))}
      </div>

      {/* Legend */}
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 16 }}>
        {selectedIds.map((id, i) => (
          <span key={id} style={{ fontSize: 13, color: "#94a3b8" }}>
            <span style={{ display: "inline-block", width: 12, height: 12, borderRadius: 2, background: COLORS[i], marginRight: 6 }} />
            {runNames[id] ?? id.slice(0, 8)}
          </span>
        ))}
      </div>

      {activeKey && (
        <div style={{ background: "#1a1f2e", borderRadius: 8, padding: "12px 8px" }}>
          <p style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4, paddingLeft: 8 }}>{activeKey}</p>
          <ResponsiveContainer width="100%" height={400}>
            <LineChart data={buildChartData(activeKey)}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2d3748" />
              <XAxis dataKey="step" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: "#64748b", fontSize: 11 }} />
              <YAxis tick={{ fill: "#64748b", fontSize: 11 }} width={60} />
              <Tooltip
                contentStyle={{ background: "#1e293b", border: "1px solid #334155", color: "#e2e8f0" }}
                labelStyle={{ color: "#94a3b8" }}
                formatter={(v: number, name: string) => [v.toFixed(4), runNames[name] ?? name.slice(0, 8)]}
              />
              <Legend formatter={(id) => runNames[id] ?? id.slice(0, 8)} />
              {selectedIds.map((id, i) => (
                <Line key={id} type="monotone" dataKey={id} dot={false}
                  stroke={COLORS[i % COLORS.length]} strokeWidth={2} connectNulls />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
