import React from "react";
import {
  CheckCircle2,
  Download,
  FolderOpen,
  HardDrive,
  Trash2,
  X,
  AlertTriangle,
  Cpu,
} from "lucide-react";
import type { DownloadState, ModelsResponse, SystemInfo } from "../types";

interface ModelManagerModalProps {
  open: boolean;
  onClose: () => void;
  system: SystemInfo | null;
  modelsData: ModelsResponse | null;
  download: DownloadState | null;
  onDownloadPack: (packId: string) => void;
  onDownloadKey: (key: string) => void;
  onCancelDownload: () => void;
  onDeleteModel: (key: string) => void;
  onRevealModelsDir: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const gb = bytes / 1e9;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1e6).toFixed(0)} MB`;
}

function formatEta(sec: number | null): string {
  if (sec === null || sec <= 0) return "Berechne …";
  if (sec < 60) return `~${Math.ceil(sec)} s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `~${m}m ${s}s`;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({
  open,
  onClose,
  system,
  modelsData,
  download,
  onDownloadPack,
  onDownloadKey,
  onCancelDownload,
  onDeleteModel,
  onRevealModelsDir,
}) => {
  if (!open) return null;

  const isDownloading = Boolean(download?.active);
  const freeGb = modelsData?.free_disk_gb ?? system?.disk_free_gb ?? 0;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <div style={{ fontSize: 16, fontWeight: 650 }}>
              KI-Modell-Manager & Download-Assistent
            </div>
            <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              Alle Modelle laufen 100 % lokal und offline ohne Cloud-Kosten oder
              Wasserzeichen.
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <button className="btn-ghost-sm" onClick={onRevealModelsDir}>
              <FolderOpen size={14} />
              Modell-Ordner öffnen
            </button>
            <button className="btn-ghost-sm" onClick={onClose}>
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="modal-body">
          {/* System & Runtime Health */}
          <div className="sys-grid">
            <div className="sys-box">
              <div className="sys-box-label">Hardware-Beschleunigung</div>
              <div
                className="sys-box-val"
                style={{ display: "flex", alignItems: "center", gap: 6 }}
              >
                <Cpu size={14} color="#60a5fa" />
                {system
                  ? `${system.gpu_name} (${system.gpu_backend})`
                  : "Erkenne …"}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                {system ? `${system.ram_total_gb} GB RAM · ${system.os_name}` : ""}
              </div>
            </div>

            <div className="sys-box">
              <div className="sys-box-label">Lokale C++-Runtimes</div>
              <div className="sys-box-val" style={{ display: "flex", gap: 8 }}>
                <span
                  className={`badge ${system?.sd_cli_ready ? "ok" : "err"}`}
                >
                  sd-cli {system?.sd_cli_ready ? "Bereit ✓" : "Fehlt"}
                </span>
                <span
                  className={`badge ${system?.llama_cli_ready ? "ok" : "err"}`}
                >
                  llama-mtmd {system?.llama_cli_ready ? "Bereit ✓" : "Fehlt"}
                </span>
              </div>
              <div
                style={{
                  fontSize: 11,
                  color: "var(--text-muted)",
                  marginTop: 2,
                }}
              >
                Prozess-isoliert (&lt; 5,7 GB Peak-RAM)
              </div>
            </div>

            <div className="sys-box">
              <div className="sys-box-label">Freier SSD-Speicherplatz</div>
              <div
                className="sys-box-val tabular"
                style={{ display: "flex", alignItems: "center", gap: 6 }}
              >
                <HardDrive size={14} color="#34d399" />
                {freeGb.toFixed(1)} GB verfügbar
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                Downloads unterstützen Pause / Fortsetzen
              </div>
            </div>
          </div>

          {/* Active Download Progress Banner */}
          {download && (download.active || download.status === "error") && (
            <div className="dl-banner">
              {download.status === "error" ? (
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                    color: "#fca5a5",
                  }}
                >
                  <AlertTriangle size={16} />
                  <span>Download-Fehler: {download.error}</span>
                </div>
              ) : (
                <>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                    }}
                  >
                    <div style={{ fontWeight: 600 }}>
                      Lade Modell ({download.file_index}/{download.file_total}):{" "}
                      <span style={{ color: "#93c5fd" }}>
                        {download.current_name}
                      </span>
                    </div>
                    <button className="btn-danger" onClick={onCancelDownload}>
                      Abbrechen
                    </button>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${download.percent}%` }}
                    />
                  </div>
                  <div
                    className="tabular"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 11.5,
                      color: "var(--text-secondary)",
                    }}
                  >
                    <span>
                      {formatBytes(download.downloaded_bytes)} /{" "}
                      {formatBytes(download.total_bytes)} ({download.percent}%)
                    </span>
                    <span>
                      {download.speed_mbps.toFixed(1)} MB/s · Restzeit{" "}
                      {formatEta(download.eta_seconds)}
                    </span>
                  </div>
                </>
              )}
            </div>
          )}

          {/* 1-Click Curated Model Packs */}
          <div>
            <div className="section-label">1-Klick Komplett-Pakete</div>
            <div className="pack-grid">
              {(modelsData?.packs || []).map((pack) => (
                <div
                  key={pack.id}
                  className={`pack-card ${
                    pack.id === "quality" ? "recommended" : ""
                  }`}
                >
                  <div>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        gap: 8,
                      }}
                    >
                      <span style={{ fontWeight: 650, fontSize: 13.5 }}>
                        {pack.title}
                      </span>
                      <span className={`badge ${pack.ready ? "ok" : "run"}`}>
                        {pack.ready ? "Komplett ✓" : pack.badge}
                      </span>
                    </div>
                    <div
                      style={{
                        fontSize: 12,
                        color: "var(--text-secondary)",
                        marginTop: 5,
                      }}
                    >
                      {pack.subtitle}
                    </div>
                  </div>

                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                    }}
                  >
                    <span
                      className="tabular"
                      style={{ fontSize: 11.5, color: "var(--text-muted)" }}
                    >
                      {pack.ready
                        ? `Alle ${pack.keys.length} Komponenten bereit`
                        : `Fehlend: ${pack.missing_gb.toFixed(2)} GB (${
                            pack.missing_keys.length
                          } Dateien)`}
                    </span>
                    {pack.ready ? (
                      <span
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 5,
                          color: "#34d399",
                          fontWeight: 600,
                          fontSize: 12,
                        }}
                      >
                        <CheckCircle2 size={15} /> Einsatzbereit
                      </span>
                    ) : (
                      <button
                        className="btn-secondary"
                        disabled={isDownloading}
                        onClick={() => onDownloadPack(pack.id)}
                      >
                        <Download size={14} /> Paket laden
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Individual Model List */}
          <div>
            <div className="section-label">Einzelne Modell-Dateien</div>
            <div className="model-table">
              {(modelsData?.models || []).map((m) => (
                <div key={m.key} className="model-row">
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {m.display_name || m.filename}
                      </span>
                      <span
                        className="tabular"
                        style={{ fontSize: 11, color: "var(--text-muted)" }}
                      >
                        {m.size_gb.toFixed(2)} GB
                      </span>
                      <span
                        className={`badge ${m.installed ? "ok" : "idle"}`}
                      >
                        {m.installed ? "Installiert ✓" : "Nicht geladen"}
                      </span>
                    </div>
                    <div
                      style={{
                        fontSize: 11.5,
                        color: "var(--text-secondary)",
                        marginTop: 2,
                      }}
                    >
                      {m.description}
                    </div>
                  </div>

                  <div>
                    {m.installed ? (
                      <button
                        className="btn-ghost-sm"
                        title="Modell löschen, um Speicherplatz freizugeben"
                        disabled={isDownloading}
                        onClick={() => onDeleteModel(m.key)}
                      >
                        <Trash2 size={13} /> Löschen
                      </button>
                    ) : (
                      <button
                        className="btn-secondary"
                        disabled={isDownloading}
                        onClick={() => onDownloadKey(m.key)}
                      >
                        <Download size={13} /> Laden
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
