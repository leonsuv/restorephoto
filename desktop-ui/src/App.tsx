import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Columns2,
  Download,
  Eye,
  FolderOpen,
  Image as ImageIcon,
  Layers,
  Play,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import { api, getApiBase, resolveMediaUrl } from "./api";
import { ModelManagerModal } from "./components/ModelManagerModal";
import { SplitCanvas } from "./components/SplitCanvas";
import type {
  DownloadState,
  JobSettings,
  ModelsResponse,
  RestorationJob,
  SceneSpec,
  SystemInfo,
  ViewMode,
} from "./types";

const DEFAULT_SETTINGS: JobSettings = {
  backend: "flux3",
  quant: "q6",
  variants: 1,
  upscale: null,
  keep_border: false,
  use_pup: true,
  seed: 42,
  max_retries: 3,
};

export const App: React.FC = () => {
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [download, setDownload] = useState<DownloadState | null>(null);
  const [jobs, setJobs] = useState<RestorationJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedVariantIdx, setSelectedVariantIdx] = useState<number>(0);
  const [previewRes, setPreviewRes] = useState<"1x" | "2x">("1x");
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [zoom, setZoom] = useState<number | "fit">("fit");
  const [settings, setSettings] = useState<JobSettings>(DEFAULT_SETTINGS);
  const [modelModalOpen, setModelModalOpen] = useState<boolean>(false);
  const [zonesOpen, setZonesOpen] = useState<boolean>(false);
  const [editedSpec, setEditedSpec] = useState<SceneSpec | null>(null);
  const [folderInput, setFolderInput] = useState<string>("");
  const [draggingOverQueue, setDraggingOverQueue] = useState<boolean>(false);
  const [toast, setToast] = useState<string>("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? "" : cur));
    }, 4200);
  };

  // Initial fetch + SSE live stream
  useEffect(() => {
    api.getSystem().then(setSystem).catch(() => {});
    api
      .getModels()
      .then((m) => {
        setModelsData(m);
        if (m.download) setDownload(m.download);
        const qualPack = m.packs.find((p) => p.id === "quality");
        const fastPack = m.packs.find((p) => p.id === "fast");
        if (qualPack && !qualPack.ready && (!fastPack || !fastPack.ready)) {
          setModelModalOpen(true);
        }
      })
      .catch(() => {});

    api
      .getJobs()
      .then((res) => {
        setJobs(res.jobs);
        if (res.jobs.length > 0) {
          setSelectedJobId((prev) => prev || res.jobs[0].id);
        }
      })
      .catch(() => {});

    const es = new EventSource(`${getApiBase()}/api/events`);
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "init") {
          setJobs(msg.data.jobs || []);
          setModelsData(msg.data.models || null);
          setDownload(msg.data.download || null);
          if ((msg.data.jobs || []).length > 0) {
            setSelectedJobId((prev) => prev || msg.data.jobs[0].id);
          }
        } else if (msg.type === "jobs") {
          setJobs(msg.data || []);
        } else if (msg.type === "models") {
          setModelsData(msg.data);
        } else if (msg.type === "download") {
          setDownload(msg.data);
        }
      } catch {
        // ignore malformed keepalives
      }
    };
    return () => es.close();
  }, []);

  const selectedJob = useMemo(
    () => jobs.find((j) => j.id === selectedJobId) || jobs[0] || null,
    [jobs, selectedJobId]
  );

  // Sync Zone Color Editor draft when selected job's scene_spec changes
  useEffect(() => {
    setSelectedVariantIdx(0);
    setPreviewRes("1x");
    if (selectedJob?.scene_spec) {
      setEditedSpec(JSON.parse(JSON.stringify(selectedJob.scene_spec)));
    } else {
      setEditedSpec(null);
    }
  }, [selectedJob?.id, selectedJob?.status]);

  const activePackId = settings.backend === "flux3" ? "quality" : "fast";
  const activePack = modelsData?.packs.find((p) => p.id === activePackId);
  const activePackReady = Boolean(activePack?.ready);

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) return;
    try {
      const res = await api.uploadFiles(files, settings, false);
      setJobs(res.jobs);
      if (res.created.length > 0) {
        setSelectedJobId(res.created[0].id);
        showToast(`${res.created.length} Foto(s) hinzugefügt`);
      }
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleAddPath = async () => {
    const trimmed = folderInput.trim();
    if (!trimmed) return;
    try {
      const res = await api.addLocalPaths([trimmed], settings, false);
      setJobs(res.jobs);
      if (res.created_ids.length > 0) {
        setSelectedJobId(res.created_ids[0]);
      }
      setFolderInput("");
      showToast(`${res.created_ids.length} Foto(s) aus Pfad geladen`);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleStartJob = async (jobIds: string[] | null) => {
    if (!activePackReady) {
      setModelModalOpen(true);
      showToast("Bitte zuerst die benötigten KI-Modelle herunterladen.");
      return;
    }
    try {
      const res = await api.startJobs(jobIds, settings);
      setJobs(res.jobs);
    } catch (err) {
      const e = err as Error & { code?: string };
      if (e.code === "MODELS_MISSING" || e.code === "RUNTIMES_MISSING") {
        setModelModalOpen(true);
      }
      showToast(e.message);
    }
  };

  const handleRecolorWithZones = async () => {
    if (!selectedJob || !editedSpec) return;
    if (!activePackReady) {
      setModelModalOpen(true);
      return;
    }
    try {
      const res = await api.recolorJob(selectedJob.id, editedSpec, settings);
      setJobs(res.jobs);
      showToast("Neu-Kolorierung mit angepassten Zonen gestartet …");
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleExport = async () => {
    if (!selectedJob) return;
    try {
      const res = await api.exportJob(
        selectedJob.id,
        selectedVariantIdx,
        previewRes,
        true
      );
      showToast(`Gespeichert unter: ${res.exported_path}`);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const activeVariant =
    selectedJob?.variants[
      Math.min(
        selectedVariantIdx,
        Math.max(0, (selectedJob?.variants.length || 1) - 1)
      )
    ] || null;

  const idleCount = jobs.filter(
    (j) => !j.is_sample && ["idle", "error", "cancelled"].includes(j.status)
  ).length;

  return (
    <div className="studio-shell">
      {/* Top Studio Bar */}
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-logo">
            <Sparkles size={16} />
          </div>
          <span className="brand-title">RestorePhoto Studio</span>
          {system && (
            <span className="hw-chip">
              {system.gpu_name} · {system.gpu_backend} · {system.ram_total_gb} GB
            </span>
          )}
        </div>

        {/* Center View Mode Switcher */}
        <div className="segmented">
          <button
            className={`seg-btn ${viewMode === "split" ? "active" : ""}`}
            disabled={!activeVariant}
            onClick={() => setViewMode("split")}
          >
            <Columns2 size={13} /> Split-Vergleich
          </button>
          <button
            className={`seg-btn ${viewMode === "side" ? "active" : ""}`}
            disabled={!activeVariant}
            onClick={() => setViewMode("side")}
          >
            <Layers size={13} /> Nebeneinander
          </button>
          <button
            className={`seg-btn ${viewMode === "after" ? "active" : ""}`}
            onClick={() => setViewMode("after")}
          >
            <Eye size={13} /> {activeVariant ? "Nur Ergebnis" : "Vorschau"}
          </button>
          <button
            className={`seg-btn ${viewMode === "luminance" ? "active" : ""}`}
            disabled={!selectedJob?.mastered_gray_url}
            onClick={() => setViewMode("luminance")}
          >
            <ImageIcon size={13} /> Bereinigtes L*
          </button>
          <button
            className={`seg-btn ${viewMode === "diagnostic" ? "active" : ""}`}
            disabled={!activeVariant?.diagnostic_url}
            onClick={() => setViewMode("diagnostic")}
          >
            <ShieldCheck size={13} /> 300% Diagnose
          </button>
        </div>

        {/* Right Zoom & Model Manager */}
        <div className="topbar-right">
          <div className="zoom-bar tabular">
            {(["fit", 1, 2, 3] as const).map((z) => (
              <button
                key={String(z)}
                className={`zoom-btn ${zoom === z ? "active" : ""}`}
                onClick={() => setZoom(z)}
              >
                {z === "fit" ? "Einpassen" : `${z * 100}%`}
              </button>
            ))}
          </div>

          <button
            className={`model-pill ${
              !activePackReady && !download?.active ? "warn" : ""
            }`}
            onClick={() => setModelModalOpen(true)}
          >
            <span
              className={`status-dot ${
                download?.active
                  ? "active"
                  : activePackReady
                  ? "ok"
                  : "warn"
              }`}
            />
            {download?.active
              ? `Lädt Modelle … ${download.percent.toFixed(0)}%`
              : activePackReady
              ? "Modelle bereit ✓"
              : `Modelle laden (${activePack?.missing_keys.length || ""} fehlen)`}
          </button>
        </div>
      </header>

      {/* Main 3-Pane Studio */}
      <div className="studio-body">
        {/* LEFT: Photo Queue & Upload */}
        <aside className="sidebar-left">
          <div className="dropzone-wrap">
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="image/*"
              style={{ display: "none" }}
              onChange={(e) => {
                const fl = Array.from(e.target.files || []);
                handleUploadFiles(fl);
                e.target.value = "";
              }}
            />
            <div
              className={`dropzone-card ${draggingOverQueue ? "dragging" : ""}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDraggingOverQueue(true);
              }}
              onDragLeave={() => setDraggingOverQueue(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDraggingOverQueue(false);
                handleUploadFiles(Array.from(e.dataTransfer.files || []));
              }}
            >
              <Upload size={20} color="#60a5fa" />
              <div className="dropzone-title">Fotos hinzufügen</div>
              <div className="dropzone-sub">
                Drag & Drop oder klicken (JPG, PNG, TIFF)
              </div>
            </div>

            <div className="folder-row">
              <input
                className="input-sm"
                placeholder="Datei- oder Ordnerpfad …"
                value={folderInput}
                onChange={(e) => setFolderInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleAddPath();
                }}
              />
              <button
                className="btn-ghost-sm"
                title="Lokalen Ordner oder Bildpfad laden"
                onClick={handleAddPath}
              >
                <FolderOpen size={13} /> Laden
              </button>
            </div>
          </div>

          <div className="queue-header">
            <span>Fotos ({jobs.length})</span>
            {idleCount > 1 && (
              <button
                className="btn-ghost-sm"
                onClick={() => handleStartJob(null)}
              >
                Alle ({idleCount}) starten
              </button>
            )}
          </div>

          <div className="queue-list">
            {jobs.map((j) => {
              const thumbUrl = resolveMediaUrl(
                j.variants[0]?.output_1x_url || j.input_url
              );
              return (
                <div
                  key={j.id}
                  className={`queue-item ${
                    selectedJob?.id === j.id ? "selected" : ""
                  }`}
                  onClick={() => setSelectedJobId(j.id)}
                >
                  {thumbUrl ? (
                    <img
                      className="queue-thumb"
                      src={thumbUrl}
                      alt={j.filename}
                    />
                  ) : (
                    <div className="queue-thumb" />
                  )}
                  <div className="queue-meta">
                    <div className="queue-name" title={j.filename}>
                      {j.filename}
                    </div>
                    <div className="queue-sub tabular">
                      {j.status === "completed" && (
                        <span className="badge ok">Fertig ✓</span>
                      )}
                      {j.status === "running" && (
                        <span className="badge run">
                          {j.progress.toFixed(0)}%
                        </span>
                      )}
                      {j.status === "queued" && (
                        <span className="badge run">Wartet</span>
                      )}
                      {j.status === "idle" && (
                        <span className="badge idle">Bereit</span>
                      )}
                      {j.status === "cancelled" && (
                        <span className="badge idle">Stopp</span>
                      )}
                      {j.status === "error" && (
                        <span className="badge err">Fehler</span>
                      )}
                      {j.width > 0 && (
                        <span>
                          {j.width}×{j.height}
                        </span>
                      )}
                    </div>
                    {(j.status === "running" || j.status === "queued") && (
                      <div className="mini-progress">
                        <div
                          className="mini-progress-bar"
                          style={{ width: `${j.progress}%` }}
                        />
                      </div>
                    )}
                  </div>
                  <button
                    className="queue-del"
                    title="Aus Liste entfernen"
                    onClick={(e) => {
                      e.stopPropagation();
                      api.deleteJob(j.id).then((r) => setJobs(r.jobs));
                    }}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })}
          </div>
        </aside>

        {/* CENTER: Split-View Studio Viewport */}
        <SplitCanvas
          job={selectedJob}
          viewMode={viewMode}
          zoom={zoom}
          onZoomChange={setZoom}
          selectedVariantIdx={selectedVariantIdx}
          onSelectVariant={setSelectedVariantIdx}
          previewRes={previewRes}
          onPreviewResChange={setPreviewRes}
          onDropFiles={handleUploadFiles}
        />

        {/* RIGHT: Easy Controls, Quality Metrics & Zone Color Editor */}
        <aside className="sidebar-right">
          <div className="inspector-scroll">
            {/* Engine Preset Selector */}
            <div>
              <div className="section-label">1 · Qualitäts-Modus</div>

              <div
                className={`preset-card ${
                  settings.backend === "flux3" ? "active" : ""
                }`}
                onClick={() =>
                  setSettings((s) => ({ ...s, backend: "flux3", quant: "q6" }))
                }
              >
                <div className="preset-top">
                  <span className="preset-name">
                    Maximale Treue (FLUX.3 Q6)
                  </span>
                  <span className="badge ok">Empfohlen</span>
                </div>
                <div className="preset-desc">
                  16 Steps + 9B Prompt-Upsampler. Natürlichste Hautfarben,
                  kühler Schnee/Himmel & komplette Hintergrund-Trennung.
                </div>
              </div>

              <div
                className={`preset-card ${
                  settings.backend === "fibo2" ? "active" : ""
                }`}
                onClick={() => setSettings((s) => ({ ...s, backend: "fibo2" }))}
              >
                <div className="preset-top">
                  <span className="preset-name">
                    Schnell-Modus (Fibo 2.0 Turbo)
                  </span>
                  <span className="badge idle">4 Steps</span>
                </div>
                <div className="preset-desc">
                  ~2× schnellere Vorschau-Kolorierung mit kräftigerer Sättigung.
                </div>
              </div>
            </div>

            {/* Clean Restoration Options */}
            <div>
              <div className="section-label">2 · Optionen</div>
              <div className="control-group">
                <div className="control-row">
                  <div>
                    <div className="control-title">Farbvarianten</div>
                    <div className="control-hint">
                      Alternativen für Kleidung / Fahrzeuglack
                    </div>
                  </div>
                  <div className="segmented">
                    {[1, 2, 3].map((n) => (
                      <button
                        key={n}
                        className={`seg-btn ${
                          settings.variants === n ? "active" : ""
                        }`}
                        onClick={() =>
                          setSettings((s) => ({ ...s, variants: n }))
                        }
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="control-row">
                  <div>
                    <div className="control-title">2× Schärfe-Upscaling</div>
                    <div className="control-hint">
                      Nur auf Helligkeit + 25 % Original-Filmkorn
                    </div>
                  </div>
                  <button
                    className={`switch ${
                      settings.upscale === "2x" ? "on" : ""
                    }`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        upscale: s.upscale === "2x" ? null : "2x",
                      }))
                    }
                  />
                </div>

                <div className="control-row">
                  <div>
                    <div className="control-title">Scan-/Papierrand behalten</div>
                    <div className="control-hint">
                      Aus = weiße Ränder automatisch abschneiden
                    </div>
                  </div>
                  <button
                    className={`switch ${settings.keep_border ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({
                        ...s,
                        keep_border: !s.keep_border,
                      }))
                    }
                  />
                </div>
              </div>
            </div>

            {/* Live Progress Card while running */}
            {selectedJob &&
              (selectedJob.status === "running" ||
                selectedJob.status === "queued") && (
                <div className="running-card">
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontWeight: 600,
                      fontSize: 12.5,
                    }}
                  >
                    <span>Restaurierung läuft …</span>
                    <span className="tabular">
                      {selectedJob.progress.toFixed(0)}%
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${selectedJob.progress}%` }}
                    />
                  </div>
                  <div
                    style={{ fontSize: 11.5, color: "var(--text-secondary)" }}
                  >
                    {selectedJob.message}
                  </div>
                  <button
                    className="btn-danger"
                    onClick={() =>
                      api.cancelJob(selectedJob.id).then((r) => setJobs(r.jobs))
                    }
                  >
                    <Square size={13} /> Aktuellen Lauf abbrechen
                  </button>
                </div>
              )}

            {/* Error Notice */}
            {selectedJob?.status === "error" && (
              <div
                className="running-card"
                style={{
                  borderColor: "rgba(239,68,68,0.45)",
                  background: "var(--danger-soft)",
                }}
              >
                <div style={{ fontWeight: 600, color: "#fca5a5" }}>
                  Fehler bei der Verarbeitung
                </div>
                <div style={{ fontSize: 11.5, color: "#fecaca" }}>
                  {selectedJob.error || selectedJob.message}
                </div>
              </div>
            )}

            {/* Quality Verification Readout */}
            {activeVariant && (
              <div>
                <div className="section-label">
                  Qualitäts-Nachweis (OKLab L*-Lock)
                </div>
                <div className="metrics-card tabular">
                  <div className="metric-row">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Original-Struktur (SSIM L*)
                    </span>
                    <span className="metric-val" style={{ color: "#34d399" }}>
                      {(
                        activeVariant.fusion_metrics.ssim_luminance_ok * 100
                      ).toFixed(3)}
                      %
                    </span>
                  </div>
                  <div className="metric-row">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Kanten-Drift (p95 Flow)
                    </span>
                    <span className="metric-val">
                      {activeVariant.fusion_metrics.flow_p95_raw_px.toFixed(2)}{" "}
                      px
                    </span>
                  </div>
                  <div className="metric-row">
                    <span style={{ color: "var(--text-secondary)" }}>
                      Hintergrund-Abdeckung
                    </span>
                    <span className="metric-val">
                      {(
                        activeVariant.critic_verdict.bg_colored_ratio * 100
                      ).toFixed(0)}
                      %
                    </span>
                  </div>
                  {selectedJob?.prep && (
                    <div className="metric-row">
                      <span style={{ color: "var(--text-secondary)" }}>
                        De-JPEG Bereinigung
                      </span>
                      <span className="metric-val">
                        {selectedJob.prep.jpeg_blockiness.toFixed(3)}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Interactive Zone Color Override Editor */}
            {editedSpec && editedSpec.zones.length > 0 && (
              <div>
                <button
                  className="accordion-btn"
                  onClick={() => setZonesOpen((o) => !o)}
                >
                  <span
                    style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                  >
                    <Sliders size={13} color="#60a5fa" />
                    Zonen-Farben gezielt anpassen ({editedSpec.zones.length})
                  </span>
                  {zonesOpen ? (
                    <ChevronUp size={15} />
                  ) : (
                    <ChevronDown size={15} />
                  )}
                </button>

                {zonesOpen && (
                  <div className="zone-list">
                    <div
                      style={{
                        fontSize: 11,
                        color: "var(--text-muted)",
                        padding: "2px 2px",
                      }}
                    >
                      Passe beliebige Objektfarben an (auf Englisch, z. B.{" "}
                      <em>deep cherry-red painted metal</em>) und starte die
                      Farbfusion neu – Gesichter & Kanten bleiben 100 %
                      identisch.
                    </div>
                    {editedSpec.zones.map((z, idx) => (
                      <div key={idx} className="zone-editor-card">
                        <div className="zone-title">
                          {z.zone}{" "}
                          <span
                            style={{
                              fontWeight: 400,
                              color: "var(--text-muted)",
                            }}
                          >
                            ({z.location})
                          </span>
                        </div>
                        <input
                          className="zone-input"
                          value={z.color_description}
                          onChange={(e) => {
                            const val = e.target.value;
                            setEditedSpec((prev) => {
                              if (!prev) return prev;
                              const nextZones = [...prev.zones];
                              nextZones[idx] = {
                                ...nextZones[idx],
                                color_description: val,
                              };
                              // Keep primary variant hero_override in sync if same zone name
                              const nextVariants = prev.variants.map((vp, vi) =>
                                vi === 0
                                  ? {
                                      ...vp,
                                      hero_overrides: vp.hero_overrides.map(
                                        (ho) =>
                                          ho.zone.toLowerCase() ===
                                          z.zone.toLowerCase()
                                            ? { ...ho, color_description: val }
                                            : ho
                                      ),
                                    }
                                  : vp
                              );
                              return {
                                ...prev,
                                zones: nextZones,
                                variants: nextVariants,
                              };
                            });
                          }}
                        />
                      </div>
                    ))}
                    <button
                      className="btn-secondary"
                      disabled={selectedJob?.status === "running"}
                      onClick={handleRecolorWithZones}
                    >
                      <RefreshCw size={13} /> Mit angepassten Zonen neu
                      kolorieren
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Sticky Bottom Action & Export Footer */}
          <div className="inspector-actions">
            {!activePackReady && (
              <button
                className="btn-secondary"
                style={{
                  borderColor: "rgba(245, 158, 11, 0.5)",
                  color: "#fcd34d",
                }}
                onClick={() => setModelModalOpen(true)}
              >
                <Download size={14} /> Fehlende KI-Modelle jetzt laden (1 Klick)
              </button>
            )}

            <button
              className="btn-primary"
              disabled={
                !selectedJob ||
                selectedJob.status === "running" ||
                selectedJob.status === "queued"
              }
              onClick={() =>
                selectedJob && handleStartJob([selectedJob.id])
              }
            >
              <Play size={15} />
              {selectedJob?.status === "completed"
                ? "Erneut restaurieren"
                : "Foto jetzt restaurieren"}
            </button>

            {activeVariant && selectedJob && (
              <div className="export-grid">
                <button className="btn-secondary" onClick={handleExport}>
                  <Download size={13} /> In Bilder speichern
                </button>
                <button
                  className="btn-secondary"
                  onClick={() =>
                    api
                      .reveal({
                        target: "job_output",
                        job_id: selectedJob.id,
                        variant_index: selectedVariantIdx,
                        resolution: previewRes,
                      })
                      .catch((e) => showToast((e as Error).message))
                  }
                >
                  <FolderOpen size={13} /> Im Finder zeigen
                </button>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Model Download Helper Modal */}
      <ModelManagerModal
        open={modelModalOpen}
        onClose={() => setModelModalOpen(false)}
        system={system}
        modelsData={modelsData}
        download={download}
        onDownloadPack={(packId) =>
          api
            .startDownload({ pack: packId })
            .then(setDownload)
            .catch((e) => showToast((e as Error).message))
        }
        onDownloadKey={(key) =>
          api
            .startDownload({ keys: [key] })
            .then(setDownload)
            .catch((e) => showToast((e as Error).message))
        }
        onCancelDownload={() =>
          api.cancelDownload().then(setDownload).catch(() => {})
        }
        onDeleteModel={(key) =>
          api
            .deleteModel(key)
            .then((res) => {
              setModelsData(res);
              showToast("Modell gelöscht – Speicherplatz freigegeben.");
            })
            .catch((e) => showToast((e as Error).message))
        }
        onRevealModelsDir={() =>
          api.reveal({ target: "models" }).catch(() => {})
        }
      />

      {toast && <div className="toast-banner">{toast}</div>}
    </div>
  );
};
