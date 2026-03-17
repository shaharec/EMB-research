import { lazy, Suspense, useEffect, useState } from "react";

// Lazy-load Plotly to avoid bloating the initial bundle
const Plot = lazy(() => import("react-plotly.js"));

interface NpzData {
  x: number[][];
  y: number[][];
  energy: number[][];
}

async function loadNpz(_url: string): Promise<NpzData | null> {
  // Full .npz parsing requires a browser-side library (e.g. npyjs).
  // Returning null for now — the UI will show a download link instead.
  return null;
}

interface Props {
  artifactUrl: string;
  title?: string;
}

export default function EnergyPlot({ artifactUrl, title = "Energy Landscape" }: Props) {
  return (
    <div style={{ background: "#1a1f2e", borderRadius: 8, padding: 16 }}>
      <p style={{ color: "#94a3b8", fontSize: 13, marginBottom: 8 }}>{title}</p>
      <Suspense fallback={<div style={{ color: "#64748b", padding: 40, textAlign: "center" }}>Loading 3D viewer...</div>}>
        <EnergyPlotInner artifactUrl={artifactUrl} title={title} />
      </Suspense>
    </div>
  );
}

function EnergyPlotInner({ artifactUrl, title }: Props) {
  const [data, setData] = useState<NpzData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadNpz(artifactUrl).then((d) => {
      if (d) setData(d);
      else setError("Could not parse energy surface. Download the .npz file directly.");
    });
  }, [artifactUrl]);

  if (error) {
    return (
      <div style={{ color: "#f59e0b", padding: "16px 0" }}>
        {error} <a href={artifactUrl} download style={{ color: "#818cf8" }}>Download</a>
      </div>
    );
  }

  if (!data) {
    return <div style={{ color: "#64748b", padding: 40, textAlign: "center" }}>Loading surface data...</div>;
  }

  return (
    <Plot
      data={[{
        type: "surface" as const,
        x: data.x,
        y: data.y,
        z: data.energy,
        colorscale: "Viridis",
        showscale: true,
      }]}
      layout={{
        title: { text: title, font: { color: "#e2e8f0" } },
        paper_bgcolor: "#1a1f2e",
        plot_bgcolor: "#1a1f2e",
        scene: {
          xaxis: { title: "PC1", gridcolor: "#2d3748" },
          yaxis: { title: "PC2", gridcolor: "#2d3748" },
          zaxis: { title: "E(x)", gridcolor: "#2d3748" },
        },
        font: { color: "#94a3b8" },
        margin: { t: 40, l: 0, r: 0, b: 0 },
      }}
      style={{ width: "100%", height: 500 }}
      config={{ responsive: true }}
    />
  );
}
