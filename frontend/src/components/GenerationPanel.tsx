import { useState, useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { submitGenerationJob, getGenerationJobs, getGenerationJob } from "../api/generation";
import type { Run, Artifact, GenerationJob } from "../types";

interface Props {
  run: Run;
  checkpoints: Artifact[];
}

const SAMPLER_DEFAULTS: Record<string, Record<string, number | string>> = {
  langevin: { n_steps: 60, step_size: 10.0, noise_std: 0.005 },
  diffusion: { ddim_steps: 50, eta: 0.0 },
  hmc:       { n_steps: 10, step_size: 0.1, n_leapfrog: 5 },
};

const STATUS_COLOR: Record<string, string> = {
  queued:   "#64748b",
  running:  "#f59e0b",
  finished: "#22c55e",
  failed:   "#ef4444",
};

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <label style={{ display: "block", fontSize: 12, color: "#64748b", marginBottom: 4 }}>{label}</label>
      {children}
    </div>
  );
}

const inputStyle: React.CSSProperties = {
  background: "#1a1f2e", border: "1px solid #2d3748", borderRadius: 6,
  color: "#e2e8f0", padding: "6px 10px", fontSize: 13, width: "100%",
};

export default function GenerationPanel({ run, checkpoints }: Props) {
  const queryClient = useQueryClient();

  const [checkpointId, setCheckpointId] = useState<number | "">("");
  const [sampler, setSampler] = useState("langevin");
  const [params, setParams] = useState<Record<string, number | string>>(SAMPLER_DEFAULTS.langevin);
  const [nSamples, setNSamples] = useState(64);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  // Default to latest checkpoint
  useEffect(() => {
    if (checkpoints.length > 0 && checkpointId === "") {
      setCheckpointId(checkpoints[checkpoints.length - 1].id);
    }
  }, [checkpoints]);

  // Switch params when sampler changes
  const handleSamplerChange = (name: string) => {
    setSampler(name);
    setParams(SAMPLER_DEFAULTS[name] ?? {});
  };

  // Poll active job
  const { data: activeJob } = useQuery({
    queryKey: ["generation-job", run.id, activeJobId],
    queryFn: () => getGenerationJob(run.id, activeJobId!),
    enabled: !!activeJobId,
    refetchInterval: (q) => {
      const status = (q.state.data as GenerationJob | undefined)?.status;
      return status === "queued" || status === "running" ? 2000 : false;
    },
    onSuccess: (job: GenerationJob) => {
      if (job.status === "finished" || job.status === "failed") {
        queryClient.invalidateQueries({ queryKey: ["generation-jobs", run.id] });
        queryClient.invalidateQueries({ queryKey: ["artifacts", run.id] });
      }
    },
  });

  const { data: jobs = [] } = useQuery({
    queryKey: ["generation-jobs", run.id],
    queryFn: () => getGenerationJobs(run.id),
  });

  const submitMutation = useMutation({
    mutationFn: () =>
      submitGenerationJob(run.id, {
        checkpoint_artifact_id: checkpointId as number,
        sampler_cfg: { name: sampler, ...params },
        n_samples: nSamples,
      }),
    onSuccess: (job) => {
      setActiveJobId(job.id);
      queryClient.invalidateQueries({ queryKey: ["generation-jobs", run.id] });
    },
  });

  const isRunning =
    activeJob?.status === "queued" || activeJob?.status === "running";

  return (
    <div style={{ display: "flex", gap: 32, flexWrap: "wrap" }}>
      {/* ── Config form ── */}
      <div style={{ minWidth: 280, flex: "0 0 280px" }}>
        <h3 style={{ fontSize: 15, fontWeight: 600, marginBottom: 16, color: "#e2e8f0" }}>
          Generate Images
        </h3>

        {checkpoints.length === 0 ? (
          <p style={{ color: "#ef4444", fontSize: 13 }}>
            No checkpoints found for this run. Train first and save a checkpoint.
          </p>
        ) : (
          <>
            <Field label="Checkpoint">
              <select value={checkpointId} onChange={(e) => setCheckpointId(Number(e.target.value))} style={inputStyle}>
                {checkpoints.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}{c.step != null ? ` (step ${c.step})` : ""}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="Sampler">
              <div style={{ display: "flex", gap: 8 }}>
                {Object.keys(SAMPLER_DEFAULTS).map((s) => (
                  <button
                    key={s}
                    onClick={() => handleSamplerChange(s)}
                    style={{
                      flex: 1, padding: "6px 0", borderRadius: 6, border: "none", cursor: "pointer",
                      background: sampler === s ? "#6366f1" : "#1a1f2e",
                      color: sampler === s ? "#fff" : "#94a3b8", fontSize: 13,
                    }}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </Field>

            {Object.entries(params).map(([key, val]) => (
              <Field key={key} label={key.replace(/_/g, " ")}>
                <input
                  type="number"
                  value={val}
                  step={key.includes("std") || key === "eta" || key === "step_size" ? 0.001 : 1}
                  onChange={(e) =>
                    setParams((p) => ({ ...p, [key]: parseFloat(e.target.value) || 0 }))
                  }
                  style={inputStyle}
                />
              </Field>
            ))}

            <Field label="Number of samples">
              <input
                type="number"
                value={nSamples}
                min={1}
                max={512}
                step={8}
                onChange={(e) => setNSamples(Math.max(1, Math.min(512, parseInt(e.target.value) || 1)))}
                style={inputStyle}
              />
            </Field>

            <button
              onClick={() => submitMutation.mutate()}
              disabled={isRunning || checkpointId === ""}
              style={{
                width: "100%", padding: "10px 0", borderRadius: 6, border: "none",
                background: isRunning || checkpointId === "" ? "#2d3748" : "#6366f1",
                color: isRunning || checkpointId === "" ? "#64748b" : "#fff",
                cursor: isRunning || checkpointId === "" ? "not-allowed" : "pointer",
                fontSize: 14, fontWeight: 500, marginTop: 4,
              }}
            >
              {isRunning ? "Generating…" : "Generate"}
            </button>

            {/* Active job progress */}
            {activeJob && (isRunning || activeJob.status === "finished" || activeJob.status === "failed") && (
              <div style={{ marginTop: 16, background: "#1a1f2e", borderRadius: 8, padding: 12 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
                  <span style={{ width: 8, height: 8, borderRadius: "50%", background: STATUS_COLOR[activeJob.status], display: "inline-block" }} />
                  <span style={{ fontSize: 13, color: "#94a3b8" }}>{activeJob.status}</span>
                </div>
                {isRunning && (
                  <div style={{ height: 4, background: "#2d3748", borderRadius: 2, overflow: "hidden" }}>
                    <div style={{ height: "100%", background: "#6366f1", width: "100%", animation: "indeterminate 1.5s infinite linear", transformOrigin: "left" }} />
                  </div>
                )}
                {activeJob.status === "finished" && (
                  <p style={{ fontSize: 12, color: "#22c55e", margin: 0 }}>
                    Done — see Artifacts tab for the generated grid.
                  </p>
                )}
                {activeJob.status === "failed" && (
                  <p style={{ fontSize: 12, color: "#ef4444", margin: 0, wordBreak: "break-all" }}>
                    {activeJob.error ?? "Unknown error"}
                  </p>
                )}
              </div>
            )}
          </>
        )}
      </div>

      {/* ── Job history ── */}
      <div style={{ flex: 1, minWidth: 260 }}>
        <h3 style={{ fontSize: 15, fontWeight: 600, marginBottom: 16, color: "#e2e8f0" }}>
          Job History
        </h3>
        {jobs.length === 0 ? (
          <p style={{ color: "#64748b", fontSize: 13 }}>No jobs yet.</p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {jobs.map((job) => (
              <div
                key={job.id}
                style={{ background: "#1a1f2e", borderRadius: 8, padding: "10px 14px", cursor: "pointer",
                  border: job.id === activeJobId ? "1px solid #6366f1" : "1px solid transparent" }}
                onClick={() => setActiveJobId(job.id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: 12, color: STATUS_COLOR[job.status], fontWeight: 500 }}>
                    {job.status}
                  </span>
                  <span style={{ fontSize: 11, color: "#64748b" }}>
                    {new Date(job.created_at).toLocaleTimeString()}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "#64748b", marginTop: 4 }}>
                  {String((job.sampler_cfg as Record<string, unknown>).name ?? "langevin")} · {job.n_samples} samples
                </div>
                {job.status === "finished" && job.artifact_id != null && (
                  <a
                    href={`/api/runs/${run.id}/artifacts`}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={{ fontSize: 12, color: "#6366f1", display: "block", marginTop: 4 }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    View in Artifacts ↗
                  </a>
                )}
                {job.status === "failed" && (
                  <p style={{ fontSize: 11, color: "#ef4444", margin: "4px 0 0", wordBreak: "break-all" }}>
                    {job.error?.split("\n").pop() ?? "error"}
                  </p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      <style>{`
        @keyframes indeterminate {
          0%   { transform: translateX(-100%) scaleX(0.5); }
          100% { transform: translateX(200%) scaleX(0.5); }
        }
      `}</style>
    </div>
  );
}
