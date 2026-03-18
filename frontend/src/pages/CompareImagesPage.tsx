import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { getRuns } from "../api/runs";
import { getArtifacts } from "../api/artifacts";
import type { Run, Artifact } from "../types";

interface Slot {
  runId: string;
  runName: string;
  artifact: Artifact;
}

const IMAGE_CATEGORIES = new Set(["image_grid", "generated_image_grid"]);

function ArtifactPicker({
  onAdd,
  existing,
}: {
  onAdd: (slot: Slot) => void;
  existing: Slot[];
}) {
  const [selectedRunId, setSelectedRunId] = useState("");

  const { data: runs = [] } = useQuery({
    queryKey: ["runs"],
    queryFn: () => getRuns(),
  });

  const { data: artifacts = [] } = useQuery({
    queryKey: ["artifacts", selectedRunId],
    queryFn: () => getArtifacts(selectedRunId),
    enabled: !!selectedRunId,
  });

  const imageArts = artifacts.filter((a) => IMAGE_CATEGORIES.has(a.category));
  const selectedRun = runs.find((r) => r.id === selectedRunId);

  const sel: React.CSSProperties = {
    background: "#1a1f2e", border: "1px solid #2d3748", borderRadius: 6,
    color: "#e2e8f0", padding: "6px 10px", fontSize: 13,
  };

  return (
    <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "flex-end", marginBottom: 24 }}>
      <div>
        <label style={{ display: "block", fontSize: 12, color: "#64748b", marginBottom: 4 }}>Run</label>
        <select value={selectedRunId} onChange={(e) => setSelectedRunId(e.target.value)} style={{ ...sel, minWidth: 180 }}>
          <option value="">— select run —</option>
          {runs.map((r) => (
            <option key={r.id} value={r.id}>{r.name}</option>
          ))}
        </select>
      </div>

      {selectedRunId && (
        <div>
          <label style={{ display: "block", fontSize: 12, color: "#64748b", marginBottom: 4 }}>Image artifact</label>
          {imageArts.length === 0 ? (
            <span style={{ fontSize: 13, color: "#64748b" }}>No image artifacts</span>
          ) : (
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {imageArts.map((a) => {
                const alreadyAdded = existing.some(
                  (s) => s.runId === selectedRunId && s.artifact.id === a.id
                );
                return (
                  <button
                    key={a.id}
                    disabled={alreadyAdded || existing.length >= 6}
                    onClick={() =>
                      onAdd({ runId: selectedRunId, runName: selectedRun!.name, artifact: a })
                    }
                    style={{
                      background: alreadyAdded ? "#2d3748" : "#6366f1",
                      border: "none", borderRadius: 6, color: alreadyAdded ? "#64748b" : "#fff",
                      padding: "6px 12px", cursor: alreadyAdded || existing.length >= 6 ? "not-allowed" : "pointer",
                      fontSize: 12, opacity: existing.length >= 6 && !alreadyAdded ? 0.4 : 1,
                    }}
                  >
                    {a.name}{a.step != null ? ` (step ${a.step})` : ""}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function CompareImagesPage() {
  const [slots, setSlots] = useState<Slot[]>([]);

  const addSlot = (slot: Slot) => {
    if (slots.length < 6) setSlots((s) => [...s, slot]);
  };

  const removeSlot = (idx: number) =>
    setSlots((s) => s.filter((_, i) => i !== idx));

  const colCount = Math.min(slots.length, 3);
  const gridTemplate = colCount > 0 ? `repeat(${colCount}, 1fr)` : "1fr";

  return (
    <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 8 }}>Compare Images</h1>
      <p style={{ color: "#64748b", fontSize: 13, marginBottom: 24 }}>
        Add up to 6 image artifacts from any run to compare side by side.
      </p>

      <ArtifactPicker onAdd={addSlot} existing={slots} />

      {slots.length === 0 ? (
        <div style={{ color: "#64748b", textAlign: "center", padding: "64px 0", border: "1px dashed #1a1f2e", borderRadius: 12 }}>
          Add artifacts above to compare them here.
        </div>
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: gridTemplate, gap: 16 }}>
          {slots.map((slot, idx) => (
            <div key={`${slot.runId}-${slot.artifact.id}`} style={{ background: "#1a1f2e", borderRadius: 10, overflow: "hidden" }}>
              {/* Header */}
              <div style={{ padding: "10px 14px", borderBottom: "1px solid #2d3748", display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                <div>
                  <p style={{ fontSize: 13, fontWeight: 600, color: "#818cf8", margin: 0 }}>{slot.runName}</p>
                  <p style={{ fontSize: 11, color: "#64748b", margin: "2px 0 0" }}>
                    {slot.artifact.name}{slot.artifact.step != null ? ` · step ${slot.artifact.step}` : ""}
                  </p>
                  <p style={{ fontSize: 11, color: "#4b5563", margin: "1px 0 0", textTransform: "capitalize" }}>
                    {slot.artifact.category.replace(/_/g, " ")}
                  </p>
                </div>
                <button
                  onClick={() => removeSlot(idx)}
                  style={{ background: "none", border: "none", color: "#64748b", cursor: "pointer", fontSize: 16, lineHeight: 1, padding: 0 }}
                >
                  ×
                </button>
              </div>
              {/* Image */}
              <img
                src={`/files/${slot.artifact.path}`}
                alt={slot.artifact.name}
                style={{ width: "100%", display: "block" }}
              />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
