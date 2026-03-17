import { lazy, Suspense } from "react";
import { useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { getArtifacts } from "../api/artifacts";

const EnergyPlot = lazy(() => import("../components/EnergyPlot"));

export default function EnergyPage() {
  const { runId } = useParams<{ runId: string }>();

  const { data: artifacts = [] } = useQuery({
    queryKey: ["artifacts", runId, "energy_surface"],
    queryFn: () => getArtifacts(runId!, "energy_surface"),
  });

  return (
    <div style={{ background: "#0f1117", minHeight: "100vh", padding: 32 }}>
      <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 24 }}>Energy Landscape</h1>

      {artifacts.length === 0 ? (
        <div style={{ color: "#64748b" }}>
          No energy surface artifacts found. Log them during training with
          <code style={{ background: "#1a1f2e", padding: "2px 6px", borderRadius: 4, marginLeft: 4 }}>
            logger.log_energy_surface(...)
          </code>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          {artifacts.map((a) => (
            <Suspense key={a.id} fallback={<div style={{ color: "#64748b" }}>Loading plot...</div>}>
              <EnergyPlot
                artifactUrl={`/files/${a.path}`}
                title={`${a.name}${a.step != null ? ` · step ${a.step}` : ""}`}
              />
            </Suspense>
          ))}
        </div>
      )}
    </div>
  );
}
