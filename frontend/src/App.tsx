import { BrowserRouter, Routes, Route, Navigate, NavLink } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import RunsPage from "./pages/RunsPage";
import RunDetailPage from "./pages/RunDetailPage";
import ComparePage from "./pages/ComparePage";
import DatasetsPage from "./pages/DatasetsPage";
import EnergyPage from "./pages/EnergyPage";
import CompareImagesPage from "./pages/CompareImagesPage";

const queryClient = new QueryClient({
  defaultOptions: { queries: { staleTime: 10_000 } },
});

const NAV_LINKS = [
  { to: "/runs", label: "Experiments" },
  { to: "/compare", label: "Compare" },
  { to: "/compare-images", label: "Image Compare" },
  { to: "/datasets", label: "Datasets" },
];

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <div style={{ display: "flex", minHeight: "100vh" }}>
          {/* Sidebar */}
          <nav style={{
            width: 200, background: "#0b0e17", borderRight: "1px solid #1a1f2e",
            padding: "24px 0", position: "fixed", top: 0, left: 0, height: "100vh",
            display: "flex", flexDirection: "column",
          }}>
            <div style={{ padding: "0 20px 24px", borderBottom: "1px solid #1a1f2e", marginBottom: 8 }}>
              <span style={{ fontWeight: 700, fontSize: 16, letterSpacing: -0.5 }}>EBM</span>
              <span style={{ fontWeight: 300, fontSize: 16, color: "#64748b" }}> Tracker</span>
            </div>
            {NAV_LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                style={({ isActive }) => ({
                  display: "block", padding: "10px 20px", textDecoration: "none", fontSize: 14,
                  color: isActive ? "#818cf8" : "#94a3b8",
                  background: isActive ? "#1a1f2e" : "transparent",
                  borderLeft: isActive ? "3px solid #6366f1" : "3px solid transparent",
                  transition: "all 0.1s",
                })}
              >
                {link.label}
              </NavLink>
            ))}
          </nav>

          {/* Main content */}
          <main style={{ marginLeft: 200, flex: 1 }}>
            <Routes>
              <Route path="/" element={<Navigate to="/runs" replace />} />
              <Route path="/runs" element={<RunsPage />} />
              <Route path="/runs/:runId" element={<RunDetailPage />} />
              <Route path="/compare" element={<ComparePage />} />
              <Route path="/datasets" element={<DatasetsPage />} />
              <Route path="/compare-images" element={<CompareImagesPage />} />
              <Route path="/energy/:runId" element={<EnergyPage />} />
            </Routes>
          </main>
        </div>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
