import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, GripVertical, Loader2, X } from "lucide-react";
import { resolveMediaUrl } from "../api";
import { useI18n } from "../lib/i18n";
import type {
  CompareSource,
  OutputVersion,
  RestorationJob,
  ViewMode,
} from "../types";

interface SplitCanvasProps {
  job: RestorationJob | null;
  outputs: OutputVersion[];
  selectedOutput: OutputVersion | null;
  onSelectOutput: (outputId: string) => void;
  compareSource: CompareSource;
  onChangeCompareSource: (src: CompareSource) => void;
  onDeleteOutput: (outputId: string) => void;
  onAdoptSettings: (out: OutputVersion) => void;
  viewMode: ViewMode;
  onChangeViewMode: (m: ViewMode) => void;
  zoom: number | "fit";
  onZoomChange: (z: number | "fit") => void;
  previewRes: "1x" | "2x";
  liveEtaText?: string;
  onDropFiles: (files: File[]) => void;
}

function shortEngineName(backend: string, quant?: string): string {
  if (backend === "fibo2") return "Fibo 2.0";
  return `FLUX.3 ${(quant || "q6").toUpperCase()}`;
}

export const SplitCanvas: React.FC<SplitCanvasProps> = ({
  job,
  outputs,
  selectedOutput,
  onSelectOutput,
  compareSource,
  onChangeCompareSource,
  onDeleteOutput,
  onAdoptSettings,
  viewMode,
  onChangeViewMode,
  zoom,
  onZoomChange,
  previewRes,
  liveEtaText,
  onDropFiles,
}) => {
  const { t } = useI18n();
  const [stageEl, setStageEl] = useState<HTMLDivElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const [splitPct, setSplitPct] = useState<number>(50);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({
    w: 920,
    h: 580,
  });
  const [draggingDivider, setDraggingDivider] = useState(false);
  const [panning, setPanning] = useState(false);
  const [holdingOriginalPeek, setHoldingOriginalPeek] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  const panStart = useRef<{ x: number; y: number; ox: number; oy: number }>({
    x: 0,
    y: 0,
    ox: 0,
    oy: 0,
  });

  const cleanTakeTitle = (out: OutputVersion): string => {
    const custom = out.settings?.run_label?.trim();
    if (custom) return custom;
    if (out.is_custom_zones) return t("Zone Edit");
    return shortEngineName(out.backend, out.settings?.quant);
  };

  useEffect(() => {
    if (!stageEl) return;
    const rect = stageEl.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      setStageSize({ w: rect.width, h: rect.height });
    }
    const obs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0 && entry.contentRect.height > 0) {
          setStageSize({
            w: entry.contentRect.width,
            h: entry.contentRect.height,
          });
        }
      }
    });
    obs.observe(stageEl);
    return () => obs.disconnect();
  }, [stageEl]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [menuOpen]);

  // Hold Spacebar to peek pure B&W Original
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        setHoldingOriginalPeek(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") setHoldingOriginalPeek(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, []);

  useEffect(() => {
    setPan({ x: 0, y: 0 });
    setMenuOpen(false);
  }, [job?.id, zoom]);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (draggingDivider && frameRef.current) {
        const rect = frameRef.current.getBoundingClientRect();
        if (rect.width > 0) {
          const pct = ((e.clientX - rect.left) / rect.width) * 100;
          setSplitPct(Math.max(0, Math.min(100, pct)));
        }
      } else if (panning) {
        setPan({
          x: panStart.current.ox + (e.clientX - panStart.current.x),
          y: panStart.current.oy + (e.clientY - panStart.current.y),
        });
      }
    };
    const onUp = () => {
      setDraggingDivider(false);
      setPanning(false);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [draggingDivider, panning]);

  const computeFitScale = (iw: number, ih: number): number => {
    if (!iw || !ih) return 1;
    const availW = Math.max(240, stageSize.w - 40);
    const availH = Math.max(180, stageSize.h - 40);
    return Math.min(availW / iw, availH / ih, 1.5);
  };

  const handleWheel = (e: React.WheelEvent) => {
    if (!job) return;
    e.preventDefault();
    const iw = selectedOutput?.width || job.width || 1200;
    const ih = selectedOutput?.height || job.height || 800;
    const currentNumeric = zoom === "fit" ? computeFitScale(iw, ih) : zoom;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const next = Math.max(0.25, Math.min(4.0, currentNumeric * factor));
    onZoomChange(Number(next.toFixed(2)));
  };

  if (!job) {
    return (
      <div className="center-pane">
        <div
          key="empty-stage"
          ref={setStageEl}
          className="loupe-stage"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const files = Array.from(e.dataTransfer.files || []);
            if (files.length > 0) onDropFiles(files);
          }}
        >
          <div className="empty-loupe">
            <div className="empty-loupe-title">{t("No photo selected")}</div>
            <p style={{ marginTop: 4, fontSize: 11.5 }}>
              {t("Drop a photo here or select one from the Source catalog on the left.")}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const alignedInputUrl = resolveMediaUrl(
    selectedOutput?.aligned_input_url || job.input_url || job.raw_input_url
  );
  const lumUrl = resolveMediaUrl(job.mastered_gray_url || alignedInputUrl);

  const compareOutput =
    compareSource !== "original" && compareSource !== "luminance"
      ? outputs.find((o) => o.output_id === compareSource) || null
      : null;

  let leftUrl = alignedInputUrl;
  let leftName = t("Original B&W");
  if (compareSource === "luminance" && job.mastered_gray_url) {
    leftUrl = lumUrl;
    leftName = t("Cleaned L*");
  } else if (compareOutput) {
    leftUrl = resolveMediaUrl(
      previewRes === "2x" && compareOutput.output_2x_url
        ? compareOutput.output_2x_url
        : compareOutput.output_1x_url
    );
    leftName = `V${compareOutput.version_num} · ${cleanTakeTitle(compareOutput)}`;
  }

  const rightUrl = selectedOutput
    ? resolveMediaUrl(
        previewRes === "2x" && selectedOutput.output_2x_url
          ? selectedOutput.output_2x_url
          : selectedOutput.output_1x_url
      )
    : "";

  const diagUrl = selectedOutput
    ? resolveMediaUrl(selectedOutput.diagnostic_url)
    : "";

  const imgW = selectedOutput?.width || job.width || 1200;
  const imgH = selectedOutput?.height || job.height || 800;
  const fitScale = computeFitScale(imgW, imgH);
  const effectiveScale = zoom === "fit" ? fitScale : zoom;
  const dispW = Math.round(imgW * effectiveScale);
  const dispH = Math.round(imgH * effectiveScale);

  const hasRestored = Boolean(rightUrl && selectedOutput);
  const effectiveMode: ViewMode = !hasRestored ? "after" : viewMode;
  const isGenerating = job.status === "running" || job.status === "queued";
  const nextVerNum = job.next_version_num || outputs.length + 1;
  const activeRunCfg = job.active_run_settings || job.settings;
  const outSettings = selectedOutput?.settings;
  const cgVal = outSettings?.chroma_gain ?? 1.1;

  const isCompareMode =
    hasRestored && (effectiveMode === "split" || effectiveMode === "side");

  return (
    <div className="center-pane">
      {/* Dedicated Non-Overlapping Sub-Header Bar */}
      <div key="loupe-subbar" className="loupe-subbar no-pan">
        {isCompareMode ? (
          <div className="hud-cluster" ref={menuRef}>
            <span className="hud-key key-a">A</span>
            <button
              className="hud-trigger"
              onClick={() => setMenuOpen((o) => !o)}
              title={t("Select reference for left comparison side")}
            >
              <span>
                {holdingOriginalPeek ? t("Original B&W (Peek)") : leftName}
              </span>
              <ChevronDown size={12} style={{ opacity: 0.65 }} />
            </button>
            {compareSource !== "original" && (
              <button
                className="hud-action"
                title={t("Reset left side (A) to Original B&W")}
                onClick={() => onChangeCompareSource("original")}
              >
                <X size={11} />
              </button>
            )}

            {menuOpen && (
              <div className="hud-menu">
                <button
                  className={`hud-menu-item ${
                    compareSource === "original" ? "selected" : ""
                  }`}
                  onClick={() => {
                    onChangeCompareSource("original");
                    setMenuOpen(false);
                  }}
                >
                  <span>{t("Original B&W")}</span>
                  <span className="hud-menu-spec">{t("SOURCE")}</span>
                </button>
                {job.mastered_gray_url && (
                  <button
                    className={`hud-menu-item ${
                      compareSource === "luminance" ? "selected" : ""
                    }`}
                    onClick={() => {
                      onChangeCompareSource("luminance");
                      setMenuOpen(false);
                    }}
                  >
                    <span>{t("Cleaned L*")}</span>
                    <span className="hud-menu-spec">{t("DE-JPEG")}</span>
                  </button>
                )}
                {outputs.length > 1 && <div className="hud-menu-sep" />}
                {outputs.map((o) => {
                  const isSelf = o.output_id === selectedOutput?.output_id;
                  return (
                    <button
                      key={o.output_id}
                      disabled={isSelf}
                      className={`hud-menu-item ${
                        compareSource === o.output_id ? "selected" : ""
                      }`}
                      onClick={() => {
                        onChangeCompareSource(o.output_id);
                        setMenuOpen(false);
                      }}
                    >
                      <span>
                        V{o.version_num} · {cleanTakeTitle(o)}
                      </span>
                      <span className="hud-menu-spec">
                        {(o.settings?.chroma_gain ?? 1.1).toFixed(2)}× · #
                        {o.seed_used}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div className="mono" style={{ fontSize: 11, color: "var(--text-lo)" }}>
            {effectiveMode === "luminance"
              ? t("CHANNEL · CLEANED OKLAB LUMINANCE L* (STAGE 1 DE-JPEG)")
              : effectiveMode === "diagnostic"
              ? t("AUDIT · 300% QUALITY & EDGE DIAGNOSTICS")
              : hasRestored
              ? t("SINGLE VIEW · ACTIVE TAKE")
              : t("SOURCE · ORIGINAL BLACK & WHITE")}
          </div>
        )}

        {selectedOutput && effectiveMode !== "luminance" && (
          <div className="hud-cluster">
            {isCompareMode && <span className="hud-key key-b">B</span>}
            <div className="hud-readout">
              <span style={{ fontWeight: 500 }}>
                V{selectedOutput.version_num} ·{" "}
                {cleanTakeTitle(selectedOutput)}
              </span>
              <span className="hud-sep">·</span>
              <span className="mono" style={{ color: "var(--text-mid)" }}>
                {shortEngineName(selectedOutput.backend, outSettings?.quant)}
              </span>
              <span className="hud-sep">·</span>
              <span className="mono" style={{ color: "var(--text-mid)" }}>
                {cgVal.toFixed(2)}×
              </span>
              <span className="hud-sep">·</span>
              <span className="mono" style={{ color: "var(--text-lo)" }}>
                #{selectedOutput.seed_used}
              </span>
            </div>
            <button
              className="hud-action"
              title={t("Load this take's parameters into the Inspector")}
              onClick={() => onAdoptSettings(selectedOutput)}
            >
              {t("Apply")}
            </button>
          </div>
        )}
      </div>

      {/* Darkroom Loupe Stage */}
      <div
        key="loupe-stage"
        ref={setStageEl}
        className="loupe-stage"
        onWheel={handleWheel}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const files = Array.from(e.dataTransfer.files || []);
          if (files.length > 0) onDropFiles(files);
        }}
        onMouseDown={(e) => {
          if ((e.target as HTMLElement).closest(".no-pan")) return;
          setPanning(true);
          panStart.current = {
            x: e.clientX,
            y: e.clientY,
            ox: pan.x,
            oy: pan.y,
          };
        }}
        style={{ cursor: panning ? "grabbing" : "grab" }}
      >
        {/* 2-Up Side-by-Side Comparison */}
        {hasRestored && effectiveMode === "side" && !holdingOriginalPeek ? (
          <div className="twoup-grid">
            <div className="twoup-cell">
              <div
                className="twoup-frame"
                style={{
                  maxHeight: `${Math.max(160, stageSize.h - 36)}px`,
                }}
              >
                <span className="take-slot-tag tag-a">A</span>
                <img
                  src={leftUrl}
                  alt={leftName}
                  style={{
                    maxHeight: `${Math.max(160, stageSize.h - 36)}px`,
                  }}
                />
              </div>
            </div>
            <div className="twoup-cell">
              <div
                className="twoup-frame"
                style={{
                  maxHeight: `${Math.max(160, stageSize.h - 36)}px`,
                }}
              >
                <span className="take-slot-tag tag-b">B</span>
                <img
                  src={rightUrl}
                  alt={t("Take B")}
                  style={{
                    maxHeight: `${Math.max(160, stageSize.h - 36)}px`,
                  }}
                />
              </div>
            </div>
          </div>
        ) : effectiveMode === "diagnostic" && diagUrl && !holdingOriginalPeek ? (
          <div
            className="image-frame"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${
                zoom === "fit" ? 1 : zoom
              })`,
            }}
          >
            <img
              src={diagUrl}
              alt={t("300% Audit")}
              style={{
                maxWidth: `${Math.max(240, stageSize.w - 36)}px`,
                maxHeight: `${Math.max(180, stageSize.h - 36)}px`,
                width: "auto",
                height: "auto",
                objectFit: "contain",
                display: "block",
              }}
            />
          </div>
        ) : (
          <div
            ref={frameRef}
            className="image-frame"
            style={{
              width: dispW,
              height: dispH,
              transform: `translate(${pan.x}px, ${pan.y}px)`,
            }}
          >
            <img
              className="frame-img"
              src={
                holdingOriginalPeek
                  ? alignedInputUrl
                  : effectiveMode === "luminance"
                  ? lumUrl
                  : hasRestored
                  ? rightUrl
                  : alignedInputUrl
              }
              alt={t("Preview")}
            />

            {hasRestored &&
              effectiveMode === "split" &&
              !holdingOriginalPeek && (
                <>
                  <img
                    className="frame-img-overlay"
                    src={leftUrl}
                    alt={leftName}
                    style={{
                      clipPath: `inset(0 ${(100 - splitPct).toFixed(3)}% 0 0)`,
                    }}
                  />
                  <div
                    className="optical-split-line no-pan"
                    style={{ left: `${splitPct}%` }}
                    onMouseDown={(e) => {
                      e.stopPropagation();
                      setDraggingDivider(true);
                    }}
                  >
                    <div className="optical-split-grip">
                      <GripVertical size={12} />
                    </div>
                  </div>
                </>
              )}
          </div>
        )}
      </div>

      {/* Bottom Filmstrip Tray: Per-Input Takes / Output Collection */}
      <div className="filmstrip-tray no-pan">
        <div className="filmstrip-bar">
          <div className="filmstrip-bar-left">
            <span>{t("Takes ({0})", outputs.length)}</span>
            <span className="filmstrip-filename">{job.filename}</span>
          </div>
          <div className="mono" style={{ fontSize: 10 }}>
            {t("Click = B · [A] = Compare left · Spacebar = B&W")}
          </div>
        </div>

        <div className="filmstrip-scroll">
          {/* Tile 0: Original Source B&W */}
          <div
            className={`take-tile is-orig ${
              hasRestored && compareSource === "original" ? "is-a" : ""
            }`}
            onClick={() => {
              onChangeCompareSource("original");
              if (hasRestored) onChangeViewMode("split");
            }}
            title={t("Pin Original B&W to left split side (A)")}
          >
            <div className="take-preview">
              {alignedInputUrl && (
                <img src={alignedInputUrl} alt={t("Original B&W")} />
              )}
              {hasRestored && compareSource === "original" && (
                <span className="take-slot-tag tag-a">A</span>
              )}
            </div>
            <div className="take-caption">
              <span className="take-caption-name">{t("Original")}</span>
              <span className="take-caption-spec">{t("B&W")}</span>
            </div>
          </div>

          {/* All Generated Takes V1, V2, V3 ... */}
          {outputs.map((out) => {
            const isB = selectedOutput?.output_id === out.output_id;
            const isA = compareSource === out.output_id && !isB;
            const thumb = resolveMediaUrl(out.output_1x_url);
            const cg = out.settings?.chroma_gain ?? 1.1;

            return (
              <div
                key={out.output_id}
                className={`take-tile ${isB ? "is-b" : ""} ${
                  isA ? "is-a" : ""
                }`}
                onClick={() => onSelectOutput(out.output_id)}
              >
                <div className="take-preview">
                  {thumb && <img src={thumb} alt={out.label} />}
                  {isB && <span className="take-slot-tag tag-b">B</span>}
                  {isA && <span className="take-slot-tag tag-a">A</span>}

                  <div className="take-hover-tools">
                    {!isB && (
                      <button
                        className={`take-tool ${isA ? "pinned" : ""}`}
                        title={t("Set as Reference A (left split side)")}
                        onClick={(e) => {
                          e.stopPropagation();
                          onChangeCompareSource(
                            isA ? "original" : out.output_id
                          );
                          onChangeViewMode("split");
                        }}
                      >
                        A
                      </button>
                    )}
                    <button
                      className="take-tool del"
                      title={t("Delete take")}
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteOutput(out.output_id);
                      }}
                    >
                      <X size={10} />
                    </button>
                  </div>
                </div>

                <div className="take-caption">
                  <span
                    className="take-caption-name"
                    title={`${out.label} (Seed #${out.seed_used})`}
                  >
                    V{out.version_num} · {cleanTakeTitle(out)}
                  </span>
                  <span className="take-caption-spec">{cg.toFixed(2)}×</span>
                </div>
              </div>
            );
          })}

          {/* Active Rendering Tile */}
          {isGenerating && (
            <div className="take-tile is-rendering">
              <div className="take-preview rendering-preview">
                <Loader2 size={14} className="spin" />
                <span>
                  {job.status === "queued"
                    ? t("Queued")
                    : `${job.progress.toFixed(0)}%`}
                  {liveEtaText ? ` · ${liveEtaText}` : ""}
                </span>
              </div>
              <div className="take-caption">
                <span className="take-caption-name">
                  V{nextVerNum} ·{" "}
                  {shortEngineName(
                    activeRunCfg?.backend || "flux3",
                    activeRunCfg?.quant
                  )}
                </span>
                <span className="take-caption-spec">
                  {(activeRunCfg?.chroma_gain ?? 1.1).toFixed(2)}×
                </span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
