import type { Run } from "../types";
import { useCompareStore } from "../store/compareStore";
import { useNavigate } from "react-router-dom";
import { formatDistanceToNow } from "date-fns";

const STATUS_COLOR: Record<string, string> = {
  running: "#22c55e",
  finished: "#6366f1",
  failed: "#ef4444",
  killed: "#f59e0b",
};

interface Props {
  runs: Run[];
  onDelete?: (id: string) => void;
}

export default function RunTable({ runs, onDelete }: Props) {
  const navigate = useNavigate();
  const { selectedIds, toggle } = useCompareStore();

  // Collect all metric keys across runs for column headers
  const metricKeys = Array.from(
    new Set(runs.flatMap((r) => Object.keys(r.latest_metrics)))
  ).slice(0, 6);

  const styles = {
    table: { width: "100%", borderCollapse: "collapse" as const, fontSize: 13 },
    th: { padding: "8px 12px", background: "#1a1f2e", color: "#64748b", textAlign: "left" as const, fontWeight: 500, borderBottom: "1px solid #2d3748" },
    td: { padding: "8px 12px", borderBottom: "1px solid #1a1f2e", verticalAlign: "middle" as const },
    row: { cursor: "pointer", transition: "background 0.1s" },
  };

  return (
    <div style={{ overflowX: "auto" }}>
      <table style={styles.table}>
        <thead>
          <tr>
            <th style={styles.th}>Compare</th>
            <th style={styles.th}>Name</th>
            <th style={styles.th}>Status</th>
            <th style={styles.th}>Created</th>
            <th style={styles.th}>Tags</th>
            {metricKeys.map((k) => (
              <th key={k} style={styles.th}>{k}</th>
            ))}
            {onDelete && <th style={styles.th}></th>}
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr
              key={run.id}
              style={{ ...styles.row, background: selectedIds.includes(run.id) ? "#1e2d4a" : undefined }}
              onMouseEnter={(e) => (e.currentTarget.style.background = "#1e2535")}
              onMouseLeave={(e) => (e.currentTarget.style.background = selectedIds.includes(run.id) ? "#1e2d4a" : "")}
            >
              <td style={styles.td} onClick={(e) => { e.stopPropagation(); toggle(run.id); }}>
                <input type="checkbox" checked={selectedIds.includes(run.id)} onChange={() => {}} />
              </td>
              <td
                style={{ ...styles.td, color: "#818cf8", fontWeight: 500 }}
                onClick={() => navigate(`/runs/${run.id}`)}
              >
                {run.name}
              </td>
              <td style={styles.td}>
                <span style={{
                  display: "inline-block", width: 8, height: 8, borderRadius: "50%",
                  background: STATUS_COLOR[run.status] ?? "#64748b", marginRight: 6,
                }} />
                {run.status}
              </td>
              <td style={{ ...styles.td, color: "#64748b" }}>
                {formatDistanceToNow(new Date(run.created_at), { addSuffix: true })}
              </td>
              <td style={styles.td}>
                {run.tags.map((t) => (
                  <span key={t} style={{ background: "#2d3748", borderRadius: 4, padding: "2px 6px", marginRight: 4, fontSize: 11 }}>
                    {t}
                  </span>
                ))}
              </td>
              {metricKeys.map((k) => (
                <td key={k} style={{ ...styles.td, color: "#94a3b8" }}>
                  {run.latest_metrics[k] != null ? run.latest_metrics[k].toFixed(4) : "—"}
                </td>
              ))}
              {onDelete && (
                <td style={styles.td}>
                  <button
                    onClick={(e) => { e.stopPropagation(); onDelete(run.id); }}
                    style={{ background: "none", border: "none", color: "#ef4444", cursor: "pointer", fontSize: 13 }}
                  >
                    Delete
                  </button>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
