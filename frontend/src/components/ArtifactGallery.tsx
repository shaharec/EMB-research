import type { Artifact } from "../types";

interface Props {
  artifacts: Artifact[];
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export default function ArtifactGallery({ artifacts }: Props) {
  const images = artifacts.filter((a) => a.category === "image_grid");
  const checkpoints = artifacts.filter((a) => a.category === "checkpoint");
  const csvs = artifacts.filter((a) => a.category === "csv");
  const surfaces = artifacts.filter((a) => a.category === "energy_surface");

  return (
    <div>
      {images.length > 0 && (
        <section style={{ marginBottom: 24 }}>
          <h3 style={{ color: "#94a3b8", fontSize: 13, marginBottom: 12, textTransform: "uppercase", letterSpacing: 1 }}>Image Grids</h3>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
            {images.map((a) => (
              <div key={a.id} style={{ background: "#1a1f2e", borderRadius: 8, overflow: "hidden", maxWidth: 300 }}>
                <img
                  src={`/files/${a.path}`}
                  alt={a.name}
                  style={{ width: "100%", display: "block" }}
                />
                <p style={{ padding: "6px 10px", fontSize: 11, color: "#64748b" }}>
                  {a.name} {a.step != null ? `· step ${a.step}` : ""}
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {checkpoints.length > 0 && (
        <section style={{ marginBottom: 24 }}>
          <h3 style={{ color: "#94a3b8", fontSize: 13, marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>Checkpoints</h3>
          <table style={{ width: "100%", fontSize: 13, borderCollapse: "collapse" }}>
            <thead>
              <tr>
                {["Name", "Step", "Size", "Saved"].map((h) => (
                  <th key={h} style={{ textAlign: "left", padding: "6px 12px", background: "#1a1f2e", color: "#64748b", borderBottom: "1px solid #2d3748" }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {checkpoints.map((a) => (
                <tr key={a.id}>
                  <td style={{ padding: "6px 12px", color: "#818cf8" }}>
                    <a href={`/files/${a.path}`} download style={{ color: "inherit" }}>{a.name}</a>
                  </td>
                  <td style={{ padding: "6px 12px", color: "#94a3b8" }}>{a.step ?? "—"}</td>
                  <td style={{ padding: "6px 12px", color: "#94a3b8" }}>{formatBytes(a.size_bytes)}</td>
                  <td style={{ padding: "6px 12px", color: "#64748b" }}>{new Date(a.created_at).toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {surfaces.length > 0 && (
        <section>
          <h3 style={{ color: "#94a3b8", fontSize: 13, marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>Energy Surfaces</h3>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {surfaces.map((a) => (
              <a key={a.id} href={`/files/${a.path}`} download
                style={{ background: "#1a1f2e", padding: "8px 14px", borderRadius: 6, color: "#818cf8", fontSize: 13, textDecoration: "none" }}>
                {a.name} {a.step != null ? `(step ${a.step})` : ""}
              </a>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
