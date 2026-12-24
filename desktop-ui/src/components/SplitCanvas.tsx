import React, { useEffect, useRef, useState } from "react";
import { MoveHorizontal, Upload } from "lucide-react";
import { resolveMediaUrl } from "../api";
import type { RestorationJob, ViewMode } from "../types";

interface SplitCanvasProps {
  job: RestorationJob | null;
  viewMode: ViewMode;
  zoom: number | "fit";
  onZoomChange: (z: number | "fit") => void;
  selectedVariantIdx: number;
  onSelectVariant: (idx: number) => void;
  previewRes: "1x" | "2x";
  onPreviewResChange: (res: "1x" | "2x") => void;
  onDropFiles: (files: File[]) => void;
}

export const SplitCanvas: React.FC<SplitCanvasProps> = ({
  job,
  viewMode,
  zoom,
  onZoomChange,
  selectedVariantIdx,
  onSelectVariant,
  previewRes,
  onPreviewResChange,
  onDropFiles,
}) => {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [splitPct, setSplitPct] = useState<number>(50);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({
    w: 900,
    h: 640,
  });
  const [draggingDivider, setDraggingDivider] = useState(false);
  const [panning, setPanning] = useState(false);
  const panStart = useRef<{ x: number; y: number; ox: number; oy: number }>({
    x: 0,
    y: 0,
    ox: 0,
    oy: 0,
  });
  const frameRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const obs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setStageSize({
          w: entry.contentRect.width,
          h: entry.contentRect.height,
        });
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // Reset pan when switching jobs or returning to Fit
  useEffect(() => {
    setPan({ x: 0, y: 0 });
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

  const handleWheel = (e: React.WheelEvent) => {
    if (!job) return;
    e.preventDefault();
    const currentNumeric =
      zoom === "fit" ? computeFitScale(job.width, job.height) : zoom;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const next = Math.max(0.25, Math.min(4.0, currentNumeric * factor));
    onZoomChange(Number(next.toFixed(2)));
  };

  const computeFitScale = (iw: number, ih: number): number => {
    if (!iw || !ih) return 1;
    const availW = Math.max(240, stageSize.w - 64);
    const availH = Math.max(200, stageSize.h - 96);
    return Math.min(availW / iw, availH / ih, 1.5);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length > 0) onDropFiles(files);
  };

  if (!job) {
    return (
      <div
        ref={stageRef}
        className="canvas-stage"
        onDragOver={handleDragOver}
        onDrop={handleDrop}
      >
        <div className="empty-stage">
          <Upload size={36} style={{ opacity: 0.45, marginBottom: 10 }} />
          <div style={{ fontSize: 15, fontWeight: 600, color: "#e5e9f0" }}>
            Historisches Foto in das Studio ziehen
          </div>
          <p style={{ marginTop: 6, fontSize: 12.5 }}>
            Unterstützt JPG, PNG, TIFF & WebP. 100 % Original-Schärfe &
            Gesichtszüge durch exakten OKLab-Luminanz-Lock.
          </p>
        </div>
      </div>
    );
  }

  const activeVariant =
    job.variants[Math.min(selectedVariantIdx, Math.max(0, job.variants.length - 1))] ||
    null;

  const beforeUrl = resolveMediaUrl(job.input_url);
  const afterUrl = activeVariant
    ? resolveMediaUrl(
        previewRes === "2x" && activeVariant.output_2x_url
          ? activeVariant.output_2x_url
          : activeVariant.output_1x_url
      )
    : "";
  const lumUrl = resolveMediaUrl(job.mastered_gray_url || job.input_url);
  const diagUrl = activeVariant
    ? resolveMediaUrl(activeVariant.diagnostic_url)
    : "";

  const imgW = job.width || 1200;
  const imgH = job.height || 800;
  const fitScale = computeFitScale(imgW, imgH);
  const effectiveScale = zoom === "fit" ? fitScale : zoom;
  const dispW = Math.round(imgW * effectiveScale);
  const dispH = Math.round(imgH * effectiveScale);

  const hasRestored = Boolean(afterUrl);
  const effectiveMode: ViewMode = !hasRestored ? "after" : viewMode;

  return (
    <div
      ref={stageRef}
      className="canvas-stage"
      onWheel={handleWheel}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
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
      {/* Corner Labels */}
      {hasRestored && effectiveMode === "split" && (
        <>
          <div className="canvas-corner-tag left">Original</div>
          <div className="canvas-corner-tag right">
            Restauriert ({activeVariant?.variant_name || "OKLab L*-Lock"})
          </div>
        </>
      )}

      {/* Side-by-side mode */}
      {hasRestored && effectiveMode === "side" ? (
        <div className="side-by-side-grid">
          <div className="side-pane">
            <div className="canvas-corner-tag left">Original</div>
            <img src={beforeUrl} alt="Original" />
          </div>
          <div className="side-pane">
            <div className="canvas-corner-tag right">Restauriert</div>
            <img src={afterUrl} alt="Restauriert" />
          </div>
        </div>
      ) : effectiveMode === "diagnostic" && diagUrl ? (
        <div
          className="split-frame"
          style={{
            maxWidth: "95%",
            maxHeight: "90%",
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${
              zoom === "fit" ? 1 : zoom
            })`,
          }}
        >
          <img
            src={diagUrl}
            alt="300% Diagnosebogen"
            style={{
              maxWidth: "94vw",
              maxHeight: "84vh",
              objectFit: "contain",
              display: "block",
            }}
          />
        </div>
      ) : (
        <div
          ref={frameRef}
          className="split-frame"
          style={{
            width: dispW,
            height: dispH,
            transform: `translate(${pan.x}px, ${pan.y}px)`,
          }}
        >
          {/* Base image layer */}
          <img
            className="split-img"
            src={
              effectiveMode === "luminance"
                ? lumUrl
                : hasRestored
                ? afterUrl
                : beforeUrl
            }
            alt="Ansicht"
          />

          {/* Top clipped Original layer in Split-View mode (pixel-exact 0.0px alignment!) */}
          {hasRestored && effectiveMode === "split" && (
            <>
              <img
                className="split-img-overlay"
                src={beforeUrl}
                alt="Original"
                style={{
                  clipPath: `inset(0 ${(100 - splitPct).toFixed(3)}% 0 0)`,
                }}
              />
              <div
                className="split-divider no-pan"
                style={{ left: `${splitPct}%` }}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setDraggingDivider(true);
                }}
              >
                <div className="split-knob">
                  <MoveHorizontal size={16} />
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Floating Variant & 1x/2x Resolution Switcher */}
      {job.variants.length > 0 && (
        <div className="canvas-floating-bottom no-pan">
          {job.variants.map((v, idx) => (
            <button
              key={v.variant_slug + idx}
              className={`variant-pill ${
                idx === selectedVariantIdx ? "active" : ""
              }`}
              onClick={() => onSelectVariant(idx)}
            >
              {job.variants.length > 1
                ? `Variante ${idx + 1}: ${v.variant_name}`
                : v.variant_name}
            </button>
          ))}
          {activeVariant?.output_2x_url && (
            <>
              <div
                style={{
                  width: 1,
                  height: 16,
                  background: "rgba(255,255,255,0.16)",
                }}
              />
              <button
                className={`variant-pill ${previewRes === "1x" ? "active" : ""}`}
                onClick={() => onPreviewResChange("1x")}
              >
                1×
              </button>
              <button
                className={`variant-pill ${previewRes === "2x" ? "active" : ""}`}
                onClick={() => onPreviewResChange("2x")}
              >
                2× Schärfe
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
};
