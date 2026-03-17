import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from "recharts";
import type { MetricSeries } from "../types";

interface Props {
  series: MetricSeries;
  color?: string;
  height?: number;
  smoothing?: number; // EMA window, 0 = off
}

function ema(values: number[], alpha: number): number[] {
  const out: number[] = [];
  for (const v of values) {
    out.push(out.length === 0 ? v : alpha * v + (1 - alpha) * out[out.length - 1]);
  }
  return out;
}

export default function MetricChart({ series, color = "#6366f1", height = 260, smoothing = 0 }: Props) {
  const values = smoothing > 0 ? ema(series.values, smoothing) : series.values;
  const data = series.steps.map((step, i) => ({ step, value: values[i] }));

  return (
    <div style={{ background: "#1a1f2e", borderRadius: 8, padding: "12px 8px" }}>
      <p style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4, paddingLeft: 8 }}>{series.key}</p>
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 4, right: 16, left: 0, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#2d3748" />
          <XAxis dataKey="step" tick={{ fill: "#64748b", fontSize: 11 }} />
          <YAxis tick={{ fill: "#64748b", fontSize: 11 }} width={60} />
          <Tooltip
            contentStyle={{ background: "#1e293b", border: "1px solid #334155", color: "#e2e8f0" }}
            labelStyle={{ color: "#94a3b8" }}
          />
          <Line type="monotone" dataKey="value" dot={false} stroke={color} strokeWidth={2} name={series.key} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
