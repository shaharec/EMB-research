import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { getRuns, deleteRun } from "../api/runs";
import RunTable from "../components/RunTable";
import { useCompareStore } from "../store/compareStore";

const STATUS_OPTIONS = ["all", "running", "finished", "failed", "killed"];

export default function RunsPage() {
  const [statusFilter, setStatusFilter] = useState("all");
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { selectedIds, clear } = useCompareStore();

  const { data: runs = [], isLoading } = useQuery({
    queryKey: ["runs", statusFilter],
    queryFn: () => getRuns(statusFilter !== "all" ? { status: statusFilter } : undefined),
    refetchInterval: 30_000,
  });

  const deleteMutation = useMutation({
    mutationFn: deleteRun,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["runs"] }),
  });

  const s: React.CSSProperties = { background: "#0f1117", minHeight: "100vh", padding: 32 };

  return (
    <div style={s}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 24 }}>
        <h1 style={{ fontSize: 22, fontWeight: 700 }}>Experiments</h1>
        <div style={{ display: "flex", gap: 8 }}>
          {STATUS_OPTIONS.map((opt) => (
            <button
              key={opt}
              onClick={() => setStatusFilter(opt)}
              style={{
                background: statusFilter === opt ? "#6366f1" : "#1a1f2e",
                border: "none", borderRadius: 6, color: "#e2e8f0",
                padding: "6px 14px", cursor: "pointer", fontSize: 13,
              }}
            >
              {opt}
            </button>
          ))}
        </div>
      </div>

      {selectedIds.length >= 2 && (
        <div style={{ background: "#1e2d4a", borderRadius: 8, padding: "10px 16px", marginBottom: 16, display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ color: "#94a3b8", fontSize: 13 }}>{selectedIds.length} runs selected</span>
          <button
            onClick={() => navigate("/compare")}
            style={{ background: "#6366f1", border: "none", borderRadius: 6, color: "#fff", padding: "6px 14px", cursor: "pointer", fontSize: 13 }}
          >
            Compare
          </button>
          <button
            onClick={clear}
            style={{ background: "none", border: "none", color: "#64748b", cursor: "pointer", fontSize: 13 }}
          >
            Clear
          </button>
        </div>
      )}

      {isLoading ? (
        <div style={{ color: "#64748b", textAlign: "center", padding: 48 }}>Loading runs...</div>
      ) : runs.length === 0 ? (
        <div style={{ color: "#64748b", textAlign: "center", padding: 48 }}>No runs yet. Start training to see results here.</div>
      ) : (
        <RunTable runs={runs} onDelete={(id) => deleteMutation.mutate(id)} />
      )}
    </div>
  );
}
