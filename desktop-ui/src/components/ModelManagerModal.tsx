import React from "react";
import { Download, FolderOpen, Trash2, X } from "lucide-react";
import { useI18n } from "../lib/i18n";
import type { DownloadState, ModelItem, ModelPack, ModelsResponse, SystemInfo } from "../types";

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

const PACK_I18N_KEYS: Record<string, { title: string; subtitle: string }> = {
  quality: {
    title: "Quality Pack (Recommended)",
    subtitle: "FLUX.3 Image Klein Q6_K + 9B Prompt Upsampler + Scene AI + 2× Upscaler",
  },
  fast: {
    title: "Fast Pack (Fibo 2.0 Turbo)",
    subtitle: "4-Step Turbo Colorization + Scene AI + 2× Upscaler (~2× faster)",
  },
};

const MODEL_I18N_KEYS: Record<string, { name: string; desc: string }> = {
  qwen3vl_4b: {
    name: "Qwen3-VL 4B Scene & Critic AI",
    desc: "Analyzes era, lighting, and all image zones; serves as text encoder and 300%-zoom auditor.",
  },
  qwen3vl_4b_mmproj: {
    name: "Qwen3-VL 4B Vision Projector",
    desc: "Enables the Scene AI and Critic Loop to visually inspect photographs.",
  },
  flux2_vae: {
    name: "FLUX Autoencoder (VAE)",
    desc: "High-precision image encoder/decoder for reference latents and chrominance synthesis.",
  },
  realesrgan_x2: {
    name: "RealESRGAN 2× Sharpness Upscaler",
    desc: "Deterministic 2× super-resolution strictly on the luminance channel (preserving 25% film grain).",
  },
  flux3_klein_q6: {
    name: "FLUX.3 Image Klein (Q6_K · Recommended)",
    desc: "Primary color model (16 steps): highest detail & tonal fidelity at only ~5.6 GB RAM.",
  },
  flux3_pup: {
    name: "FLUX.3 Prompt Upsampler (9B)",
    desc: "Official Black Forest Labs prompt upsampler for full background and material colorization.",
  },
  flux3_pup_mmproj: {
    name: "FLUX.3 Upsampler Vision Projector",
    desc: "Visual understanding module for the FLUX.3 Prompt Upsampler.",
  },
  flux3_pup_prompts: {
    name: "FLUX.3 System Templates",
    desc: "Official system prompt templates for reference image editing.",
  },
  flux3_klein_q4: {
    name: "FLUX.3 Image Klein (Q4_K_M · Compact)",
    desc: "Compact 4-bit variant of FLUX.3 for systems with limited disk space.",
  },
  fibo2_edit_turbo: {
    name: "Fibo 2.0 Edit Turbo (4-Step Fast Mode)",
    desc: "Optional high-speed model (~2× shorter runtime in 4 steps).",
  },
};

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  const gb = bytes / 1e9;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1e6).toFixed(0)} MB`;
}

function formatEta(sec: number | null): string {
  if (sec === null || sec <= 0) return "…";
  if (sec < 60) return `${Math.ceil(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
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
  const { t } = useI18n();

  if (!open) return null;

  const isDownloading = Boolean(download?.active);
  const freeGb = modelsData?.free_disk_gb ?? system?.disk_free_gb ?? 0;

  const getPackText = (pack: ModelPack) => {
    const mapped = PACK_I18N_KEYS[pack.id];
    return {
      title: mapped ? t(mapped.title) : t(pack.title),
      subtitle: mapped ? t(mapped.subtitle) : t(pack.subtitle),
    };
  };

  const getModelText = (m: ModelItem) => {
    const mapped = MODEL_I18N_KEYS[m.key];
    return {
      name: mapped ? t(mapped.name) : t(m.display_name || m.filename),
      desc: mapped ? t(mapped.desc) : t(m.description),
    };
  };

  const currentDownloadTitle =
    download?.current_key && MODEL_I18N_KEYS[download.current_key]
      ? t(MODEL_I18N_KEYS[download.current_key].name)
      : download?.current_name || "";

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="modal-top">
          <span className="modal-title">{t("Local AI Models & Runtime")}</span>
          <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <button className="tool-btn" onClick={onRevealModelsDir}>
              <FolderOpen size={12} /> {t("Folder")}
            </button>
            <button className="tool-btn" onClick={onClose}>
              <X size={13} />
            </button>
          </div>
        </div>

        <div className="modal-content">
          {/* Hardware & Runtime Grid */}
          <div className="hw-strip">
            <div className="hw-cell">
              <span className="hw-k">{t("GPU / Backend")}</span>
              <span className="hw-v">
                {system
                  ? `${system.gpu_name.replace("NVIDIA GeForce ", "")} (${
                      system.gpu_backend
                    })`
                  : "…"}
              </span>
              <span className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                {system ? `${system.ram_total_gb} GB RAM · ${system.os_name}` : ""}
              </span>
            </div>

            <div className="hw-cell">
              <span className="hw-k">{t("C++ Inference Runtimes")}</span>
              <span className="hw-v mono" style={{ fontSize: 11.5 }}>
                sd-cli: {system?.sd_cli_ready ? "OK" : t("MISSING")} · llama:{" "}
                {system?.llama_cli_ready ? "OK" : t("MISSING")}
              </span>
              <span style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                {t("Isolated subprocesses")}
              </span>
            </div>

            <div className="hw-cell">
              <span className="hw-k">{t("Free Disk Space")}</span>
              <span className="hw-v mono">{freeGb.toFixed(1)} GB</span>
              <span style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                {t("100% Offline Operation")}
              </span>
            </div>
          </div>

          {/* Active Download Progress */}
          {download && (download.active || download.status === "error") && (
            <div className="pack-box">
              {download.status === "error" ? (
                <div style={{ color: "#fca5a5", fontSize: 12 }}>
                  {t("Download error: {0}", download.error)}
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
                    <span style={{ fontWeight: 500 }}>
                      ({download.file_index}/{download.file_total}){" "}
                      {currentDownloadTitle}
                    </span>
                    <button className="btn-stop" onClick={onCancelDownload}>
                      {t("Cancel")}
                    </button>
                  </div>
                  <div className="strip-track">
                    <div
                      className="strip-fill"
                      style={{ width: `${download.percent}%` }}
                    />
                  </div>
                  <div
                    className="mono"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 11,
                      color: "var(--text-mid)",
                    }}
                  >
                    <span>
                      {formatBytes(download.downloaded_bytes)} /{" "}
                      {formatBytes(download.total_bytes)}
                    </span>
                    <span>
                      {download.speed_mbps.toFixed(1)} MB/s · ETA{" "}
                      {formatEta(download.eta_seconds)}
                    </span>
                  </div>
                </>
              )}
            </div>
          )}

          {/* Model Packs */}
          <div>
            <div className="insp-label" style={{ marginBottom: 7 }}>
              {t("Model Packs")}
            </div>
            <div className="packs-row">
              {(modelsData?.packs || []).map((pack) => {
                const pt = getPackText(pack);
                return (
                  <div key={pack.id} className="pack-box">
                    <div>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                        }}
                      >
                        <span style={{ fontWeight: 600, fontSize: 12.5 }}>
                          {pt.title}
                        </span>
                        <span
                          className="mono"
                          style={{
                            fontSize: 10.5,
                            color: pack.ready
                              ? "var(--signal-ok)"
                              : "var(--text-lo)",
                          }}
                        >
                          {pack.ready
                            ? t("READY")
                            : `${pack.total_gb.toFixed(1)} GB`}
                        </span>
                      </div>
                      <div
                        style={{
                          fontSize: 11.5,
                          color: "var(--text-mid)",
                          marginTop: 4,
                        }}
                      >
                        {pt.subtitle}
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
                        className="mono"
                        style={{ fontSize: 10.5, color: "var(--text-lo)" }}
                      >
                        {pack.ready
                          ? t("{0}/{1} files installed", pack.keys.length, pack.keys.length)
                          : t("{0} GB remaining", pack.missing_gb.toFixed(2))}
                      </span>
                      {!pack.ready && (
                        <button
                          className="btn-outline"
                          disabled={isDownloading}
                          onClick={() => onDownloadPack(pack.id)}
                        >
                          <Download size={12} /> {t("Download")}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Individual Model Files */}
          <div>
            <div className="insp-label" style={{ marginBottom: 7 }}>
              {t("Installed Weights")}
            </div>
            <div className="models-list">
              {(modelsData?.models || []).map((m) => {
                const mt = getModelText(m);
                return (
                  <div key={m.key} className="model-line">
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 8,
                        }}
                      >
                        <span
                          className={`led ${m.installed ? "ok" : "warn"}`}
                        />
                        <span style={{ fontWeight: 500, fontSize: 12 }}>
                          {mt.name}
                        </span>
                        <span
                          className="mono"
                          style={{ fontSize: 10.5, color: "var(--text-lo)" }}
                        >
                          {m.size_gb.toFixed(2)} GB
                        </span>
                      </div>
                      <div
                        style={{
                          fontSize: 11,
                          color: "var(--text-lo)",
                          marginTop: 2,
                          paddingLeft: 14,
                        }}
                      >
                        {mt.desc}
                      </div>
                    </div>

                    <div>
                      {m.installed ? (
                        <button
                          className="tool-btn"
                          disabled={isDownloading}
                          onClick={() => onDeleteModel(m.key)}
                        >
                          <Trash2 size={11} />
                        </button>
                      ) : (
                        <button
                          className="btn-outline"
                          disabled={isDownloading}
                          onClick={() => onDownloadKey(m.key)}
                        >
                          <Download size={11} /> {t("Download")}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
