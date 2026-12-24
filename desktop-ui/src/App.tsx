import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Dices,
  FolderOpen,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  Square,
  Upload,
  X,
} from "lucide-react";
import { api, getApiBase, resolveMediaUrl } from "./api";
import { ModelManagerModal } from "./components/ModelManagerModal";
import { SplitCanvas } from "./components/SplitCanvas";
import type {
  CompareSource,
  DownloadState,
  JobSettings,
  ModelsResponse,
  OutputVersion,
  RestorationJob,
  SceneSpec,
  StageTimingProfile,
  SystemInfo,
  ViewMode,
} from "./types";

const DEFAULT_SETTINGS: JobSettings = {
  backend: "flux3",
  quant: "q6",
  variants: 1,
  upscale: "2x",
  keep_border: false,
  use_pup: true,
  seed: 42,
  chroma_gain: 1.1,
  allow_albedo_shift: false,
  force_refresh: false,
  max_retries: 2,
  run_label: "",
};

const ALBEDO_KEYWORD_RE =
  /\b(black|afro|african|ebony|espresso|mahogany|dark[- ]brown|deep[- ]brown|dark[- ]skin|charcoal|jet[- ]black|midnight|deep[- ]navy|snow[- ]white|pure[- ]white|bright[- ]white|platinum|blonde|schwarz|dunkel)\b/i;

const CHROMA_TICKS = [
  { label: "0.85×", val: 0.85 },
  { label: "1.10×", val: 1.1 },
  { label: "1.32×", val: 1.32 },
  { label: "1.52×", val: 1.52 },
];

export function formatShortDuration(seconds: number, approxPrefix = true): string {
  const s = Math.max(1, Math.round(seconds));
  const p = approxPrefix ? "~" : "";
  if (s < 60) return `${p}${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return rem === 0 ? `${p}${m}m` : `${p}${m}m ${String(rem).padStart(2, "0")}s`;
}

function estimateSettingsSeconds(
  prof: StageTimingProfile | null | undefined,
  cfg: JobSettings,
  hasCachedScene: boolean
): number | null {
  if (!prof) return null;
  const usePup = cfg.backend === "flux3" && Boolean(cfg.use_pup);
  const up2x = cfg.upscale === "2x";
  const vars = Math.max(1, cfg.variants || 1);
  const tOnce = prof.stage1_prep + (hasCachedScene ? 0 : prof.stage2_vlm);
  const tPerVar =
    (usePup ? prof.stage2b_pup : 0) +
    (cfg.backend === "fibo2" ? prof.stage3_fibo2 : prof.stage3_flux3) +
    prof.stage4_fuse +
    prof.stage4_critic +
    (up2x ? prof.stage4b_upscale : 0);
  return Math.max(2, tOnce + vars * tPerVar + (prof.overhead ?? 1.4));
}

function computeLiveJobEta(job: RestorationJob, nowEpochSec: number): number | null {
  if (job.status !== "running" && job.status !== "queued") return null;
  if (job.eta_seconds == null) return null;
  const drift =
    job.status === "running" && job.eta_updated_at
      ? Math.max(0, nowEpochSec - job.eta_updated_at)
      : 0;
  return Math.max(1, Math.round(job.eta_seconds - drift));
}

function rollRandomSeed(exclude?: number): number {
  let s = Math.floor(100 + Math.random() * 9800);
  if (exclude !== undefined && s === exclude) {
    s = ((s + 137) % 9800) + 100;
  }
  return s;
}

/** Auto-sizing border-clean darkroom textarea (no scrollbars, no WebView2 resize handle) */
const AutoGrowTextarea: React.FC<{
  value: string;
  modified?: boolean;
  onChange: (val: string) => void;
}> = ({ value, modified, onChange }) => {
  const ref = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.max(36, el.scrollHeight + 2)}px`;
  }, [value]);

  return (
    <textarea
      ref={ref}
      rows={1}
      spellCheck={false}
      className={`field-textarea ${modified ? "modified" : ""}`}
      value={value}
      onChange={(e) => onChange(e.target.value)}
    />
  );
};

/** Minimal geometric split-frame mark (zero AI-slop sparkles) */
const SplitApertureMark: React.FC = () => (
  <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    <rect
      x="1.5"
      y="2.5"
      width="13"
      height="11"
      rx="1.5"
      stroke="currentColor"
      strokeWidth="1.4"
    />
    <path d="M8 2.5V13.5" stroke="currentColor" strokeWidth="1.4" />
    <rect x="2.2" y="3.2" width="5.3" height="9.6" fill="currentColor" fillOpacity="0.26" />
  </svg>
);

export const App: React.FC = () => {
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [timingProfile, setTimingProfile] = useState<StageTimingProfile | null>(
    null
  );
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [download, setDownload] = useState<DownloadState | null>(null);
  const [jobs, setJobs] = useState<RestorationJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [selectedOutputByJob, setSelectedOutputByJob] = useState<
    Record<string, string>
  >({});
  const [compareSourceByJob, setCompareSourceByJob] = useState<
    Record<string, CompareSource>
  >({});
  const [previewRes, setPreviewRes] = useState<"1x" | "2x">("1x");
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [zoom, setZoom] = useState<number | "fit">("fit");
  const [settings, setSettings] = useState<JobSettings>(DEFAULT_SETTINGS);
  const [autoSeed, setAutoSeed] = useState<boolean>(true);
  const [modelModalOpen, setModelModalOpen] = useState<boolean>(false);
  const [zonesOpen, setZonesOpen] = useState<boolean>(false);
  const [editedSpec, setEditedSpec] = useState<SceneSpec | null>(null);
  const [rescanningJobId, setRescanningJobId] = useState<string | null>(null);
  const [refiningZones, setRefiningZones] = useState<boolean>(false);
  const [zoneDirective, setZoneDirective] = useState<string>("");
  const [preRefineSpec, setPreRefineSpec] = useState<SceneSpec | null>(null);
  const [pathDrawerOpen, setPathDrawerOpen] = useState<boolean>(false);
  const [folderInput, setFolderInput] = useState<string>("");
  const [draggingCatalog, setDraggingCatalog] = useState<boolean>(false);
  const [toast, setToast] = useState<string>("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const prevLatestOutByJobRef = useRef<Record<string, string | null>>({});

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? "" : cur));
    }, 3800);
  };

  const applyIncomingJobs = (incoming: RestorationJob[]) => {
    setJobs(incoming);
    setSelectedOutputByJob((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const j of incoming) {
        const outs =
          j.outputs && j.outputs.length > 0 ? j.outputs : j.variants || [];
        const latestId =
          j.latest_output_id ||
          (outs.length > 0 ? outs[outs.length - 1].output_id : null);
        const prevLatest = prevLatestOutByJobRef.current[j.id];
        if (latestId && latestId !== prevLatest) {
          prevLatestOutByJobRef.current[j.id] = latestId;
          next[j.id] = latestId;
          changed = true;
        } else if (
          latestId &&
          (!next[j.id] || !outs.some((o) => o.output_id === next[j.id]))
        ) {
          next[j.id] = latestId;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  };

  useEffect(() => {
    api
      .getSystem()
      .then((sys) => {
        setSystem(sys);
        if (sys.timing_profile) setTimingProfile(sys.timing_profile);
      })
      .catch(() => {});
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
        applyIncomingJobs(res.jobs);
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
          const initJobs: RestorationJob[] = msg.data.jobs || [];
          applyIncomingJobs(initJobs);
          setModelsData(msg.data.models || null);
          setDownload(msg.data.download || null);
          if (msg.data.timing_profile) {
            setTimingProfile(msg.data.timing_profile);
          }
          if (initJobs.length > 0) {
            setSelectedJobId((prev) => prev || initJobs[0].id);
          }
        } else if (msg.type === "jobs") {
          applyIncomingJobs(msg.data || []);
        } else if (msg.type === "models") {
          setModelsData(msg.data);
        } else if (msg.type === "download") {
          setDownload(msg.data);
        } else if (msg.type === "timing") {
          setTimingProfile(msg.data);
        }
      } catch {
        // ignore keepalive
      }
    };
    return () => es.close();
  }, []);

  const selectedJob = useMemo(
    () => jobs.find((j) => j.id === selectedJobId) || jobs[0] || null,
    [jobs, selectedJobId]
  );

  const selectedJobOutputs: OutputVersion[] = useMemo(() => {
    if (!selectedJob) return [];
    if (selectedJob.outputs && selectedJob.outputs.length > 0) {
      return selectedJob.outputs;
    }
    return selectedJob.variants || [];
  }, [selectedJob]);

  const selectedOutput: OutputVersion | null = useMemo(() => {
    if (!selectedJob || selectedJobOutputs.length === 0) return null;
    const wantedId = selectedOutputByJob[selectedJob.id];
    if (wantedId) {
      const found = selectedJobOutputs.find((o) => o.output_id === wantedId);
      if (found) return found;
    }
    return selectedJobOutputs[selectedJobOutputs.length - 1];
  }, [selectedJob, selectedJobOutputs, selectedOutputByJob]);

  const compareSource: CompareSource = useMemo(() => {
    if (!selectedJob) return "original";
    const cur = compareSourceByJob[selectedJob.id] || "original";
    if (cur !== "original" && cur !== "luminance") {
      const exists = selectedJobOutputs.some((o) => o.output_id === cur);
      if (!exists || cur === selectedOutput?.output_id) {
        return "original";
      }
    }
    return cur;
  }, [selectedJob, compareSourceByJob, selectedJobOutputs, selectedOutput]);

  // Keyboard shortcuts 1-5 for pro darkroom view switching
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "1" && selectedOutput) setViewMode("split");
      else if (e.key === "2" && selectedOutput) setViewMode("side");
      else if (e.key === "3") setViewMode("after");
      else if (e.key === "4" && selectedJob?.mastered_gray_url)
        setViewMode("luminance");
      else if (e.key === "5" && selectedOutput?.diagnostic_url)
        setViewMode("diagnostic");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedOutput, selectedJob]);

  // Initialize Zone Palette cleanly from the photo's base VLM scene_spec when switching input photos
  // (browsing V1/V2/V3 in the filmstrip never silently mutates your active Zone Palette!)
  const lastSyncedJobRef = useRef<{ id: string | null; hadSpec: boolean }>({
    id: null,
    hadSpec: false,
  });

  useEffect(() => {
    const jid = selectedJob?.id || null;
    const baseSpec = selectedJob?.scene_spec || null;
    const hadSpecBefore = lastSyncedJobRef.current.hadSpec;
    const switchedJob = jid !== lastSyncedJobRef.current.id;
    if (switchedJob || (Boolean(baseSpec) && !hadSpecBefore)) {
      lastSyncedJobRef.current = { id: jid, hadSpec: Boolean(baseSpec) };
      setEditedSpec(baseSpec ? JSON.parse(JSON.stringify(baseSpec)) : null);
      if (switchedJob) {
        setPreRefineSpec(null);
        setZoneDirective("");
      }
    }
    if (selectedOutput && !selectedOutput.output_2x_url && previewRes === "2x") {
      setPreviewRes("1x");
    }
  }, [selectedJob?.id, selectedJob?.scene_spec, selectedOutput?.output_id]);

  // Track which zones or neutral-locks in editedSpec differ from the photo's base VLM analysis
  const modifiedZoneIndices = useMemo(() => {
    const s = new Set<number>();
    const baseZones = selectedJob?.scene_spec?.zones;
    if (!editedSpec || !baseZones) return s;
    editedSpec.zones.forEach((z, i) => {
      const bz = baseZones[i];
      if (!bz || z.color_description.trim() !== bz.color_description.trim()) {
        s.add(i);
      }
    });
    return s;
  }, [editedSpec, selectedJob?.scene_spec]);

  const achromaticModified = useMemo(() => {
    const baseAch = selectedJob?.scene_spec?.achromatic_zones || [];
    const curAch = editedSpec?.achromatic_zones || [];
    if (baseAch.length !== curAch.length) return true;
    return curAch.some(
      (a, i) =>
        a.zone !== baseAch[i]?.zone ||
        a.color_description.trim() !== baseAch[i]?.color_description.trim()
    );
  }, [editedSpec, selectedJob?.scene_spec]);

  const hasZoneEdits = modifiedZoneIndices.size > 0 || achromaticModified;

  // Auto-detect if any modified zone explicitly asks for dark/light albedo transformation (e.g. "afro american / black")
  const zoneRequestsAlbedo = useMemo(() => {
    if (!editedSpec || modifiedZoneIndices.size === 0) return false;
    for (const idx of modifiedZoneIndices) {
      const txt = editedSpec.zones[idx]?.color_description || "";
      if (ALBEDO_KEYWORD_RE.test(txt)) return true;
    }
    return false;
  }, [editedSpec, modifiedZoneIndices]);

  const effectiveAlbedoShift = Boolean(
    settings.allow_albedo_shift || zoneRequestsAlbedo
  );

  const activePackId = settings.backend === "flux3" ? "quality" : "fast";
  const activePack = modelsData?.packs.find((p) => p.id === activePackId);
  const activePackReady = Boolean(activePack?.ready);

  const generatorDiffs = useMemo(() => {
    if (!selectedOutput) return [];
    const base = selectedOutput.settings || DEFAULT_SETTINGS;
    const diffs: string[] = [];
    if (settings.backend !== selectedOutput.backend) {
      diffs.push(settings.backend === "fibo2" ? "Fibo 2.0" : "FLUX.3 Q6");
    }
    if (
      settings.backend === "flux3" &&
      Boolean(settings.use_pup) !== Boolean(base.use_pup ?? true)
    ) {
      diffs.push(settings.use_pup ? "+9B PUP" : "Direkt-Prompt");
    }
    const baseCg = base.chroma_gain ?? 1.1;
    if (Math.abs(settings.chroma_gain - baseCg) >= 0.04) {
      diffs.push(`${settings.chroma_gain.toFixed(2)}×`);
    }
    if (autoSeed) {
      diffs.push("Auto-Seed");
    } else if (settings.seed !== selectedOutput.seed_used) {
      diffs.push(`#${settings.seed}`);
    }
    if (Boolean(settings.keep_border) !== Boolean(base.keep_border)) {
      diffs.push(settings.keep_border ? "Mit Rand" : "Ohne Rand");
    }
    if (settings.variants > 1) {
      diffs.push(`${settings.variants}× Var`);
    }
    if (hasZoneEdits) {
      const cnt = modifiedZoneIndices.size;
      diffs.push(
        cnt > 0
          ? `${cnt} ${cnt === 1 ? "Zone" : "Zonen"} editiert`
          : "Neutral-Zonen angepasst"
      );
    }
    if (effectiveAlbedoShift) {
      diffs.push("Albedo/Tonwert frei");
    }
    return diffs;
  }, [
    selectedOutput,
    settings,
    autoSeed,
    hasZoneEdits,
    modifiedZoneIndices.size,
    effectiveAlbedoShift,
  ]);

  const duplicateExistingVersion = useMemo(() => {
    if (autoSeed || hasZoneEdits || selectedJobOutputs.length === 0) return null;
    return (
      selectedJobOutputs.find((o) => {
        const s = o.settings;
        if (!s) return false;
        return (
          o.backend === settings.backend &&
          o.seed_used === settings.seed &&
          Math.abs((s.chroma_gain ?? 1.1) - settings.chroma_gain) < 0.03 &&
          (settings.backend !== "flux3" ||
            Boolean(s.use_pup ?? true) === Boolean(settings.use_pup)) &&
          Boolean(s.keep_border) === Boolean(settings.keep_border) &&
          !o.is_custom_zones
        );
      }) || null
    );
  }, [autoSeed, selectedJobOutputs, settings]);

  const buildRunSettings = (): JobSettings => {
    const chosenSeed = autoSeed
      ? rollRandomSeed(selectedOutput?.seed_used ?? settings.seed)
      : settings.seed;
    if (autoSeed) {
      setSettings((s) => ({ ...s, seed: chosenSeed }));
    }
    return {
      ...settings,
      seed: chosenSeed,
      allow_albedo_shift: effectiveAlbedoShift,
      force_refresh: Boolean(duplicateExistingVersion) || settings.force_refresh,
    };
  };

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) return;
    try {
      const res = await api.uploadFiles(files, settings, false);
      applyIncomingJobs(res.jobs);
      if (res.created.length > 0) {
        setSelectedJobId(res.created[0].id);
        showToast(`${res.created.length} Foto(s) importiert`);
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
      applyIncomingJobs(res.jobs);
      if (res.created_ids.length > 0) {
        setSelectedJobId(res.created_ids[0]);
      }
      setFolderInput("");
      setPathDrawerOpen(false);
      showToast(`${res.created_ids.length} Foto(s) geladen`);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleGenerateVersion = async (jobIds: string[] | null) => {
    if (!activePackReady) {
      setModelModalOpen(true);
      return;
    }
    const runCfg = buildRunSettings();
    try {
      // Single unified Develop flow: if the user edited any zones for this photo, develop using editedSpec!
      if (
        selectedJob &&
        jobIds &&
        jobIds.length === 1 &&
        jobIds[0] === selectedJob.id &&
        hasZoneEdits &&
        editedSpec
      ) {
        const res = await api.recolorJob(selectedJob.id, editedSpec, runCfg);
        applyIncomingJobs(res.jobs);
      } else {
        const res = await api.startJobs(jobIds, runCfg);
        applyIncomingJobs(res.jobs);
      }
      setSettings((s) => ({ ...s, run_label: "" }));
    } catch (err) {
      const e = err as Error & { code?: string };
      if (e.code === "MODELS_MISSING" || e.code === "RUNTIMES_MISSING") {
        setModelModalOpen(true);
      }
      showToast(e.message);
    }
  };

  const handleRescanZones = async () => {
    if (!selectedJob || rescanningJobId) return;
    setRescanningJobId(selectedJob.id);
    try {
      const res = await api.rescanZones(selectedJob.id);
      applyIncomingJobs(res.jobs);
      if (res.job.scene_spec) {
        setPreRefineSpec(null);
        setEditedSpec(JSON.parse(JSON.stringify(res.job.scene_spec)));
        setZonesOpen(true);
        showToast(
          `${res.job.scene_spec.zones.length} Bildzonen frisch vom S/W-Foto erkannt`
        );
      }
    } catch (err) {
      showToast((err as Error).message);
    } finally {
      setRescanningJobId(null);
    }
  };

  const handleRefineZones = async (
    targetIndices?: number[],
    overrideDirective?: string
  ) => {
    if (!selectedJob || !editedSpec || refiningZones) return;
    const dir = (overrideDirective ?? zoneDirective).trim();
    const indices =
      targetIndices ??
      Array.from(modifiedZoneIndices.values()).sort((a, b) => a - b);
    if (indices.length === 0 && !dir) return;

    const snapshotBefore: SceneSpec = JSON.parse(JSON.stringify(editedSpec));
    setRefiningZones(true);
    try {
      const res = await api.refineZones(selectedJob.id, editedSpec, indices, dir);
      setPreRefineSpec(snapshotBefore);
      setEditedSpec(res.scene_spec);
      if (overrideDirective === undefined && dir) {
        setZoneDirective("");
      }
      showToast(
        dir
          ? "KI-Stil auf Bildzonen übertragen"
          : indices.length === 1
          ? "Zonen-Beschreibung mit KI verfeinert"
          : `${indices.length} Zonen-Edits mit KI verfeinert`
      );
    } catch (err) {
      showToast((err as Error).message);
    } finally {
      setRefiningZones(false);
    }
  };

  const handleDeleteOutput = async (outputId: string) => {
    if (!selectedJob) return;
    try {
      const res = await api.deleteOutputVersion(selectedJob.id, outputId);
      applyIncomingJobs(res.jobs);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const handleAdoptSettings = (out: OutputVersion) => {
    const s = out.settings;
    setSettings({
      backend: (out.backend === "fibo2" ? "fibo2" : "flux3") as
        | "flux3"
        | "fibo2",
      quant: (s?.quant || "q6") as "q6" | "q4",
      variants: 1,
      upscale: out.output_2x_url ? "2x" : s?.upscale ?? null,
      keep_border: Boolean(s?.keep_border),
      use_pup: s?.use_pup ?? true,
      seed: out.seed_used,
      chroma_gain: s?.chroma_gain ?? 1.1,
      force_refresh: false,
      max_retries: s?.max_retries ?? 2,
      run_label: "",
    });
    if (out.scene_spec) {
      setEditedSpec(JSON.parse(JSON.stringify(out.scene_spec)));
    }
    setAutoSeed(false);
    showToast(`Parameter & Zonen von V${out.version_num} geladen`);
  };

  const handleExport = async () => {
    if (!selectedJob || !selectedOutput) return;
    try {
      const res = await api.exportJob(
        selectedJob.id,
        selectedOutput.output_id,
        previewRes,
        true
      );
      showToast(`Exportiert: ${res.exported_path}`);
    } catch (err) {
      showToast((err as Error).message);
    }
  };

  const anyJobBusy = useMemo(
    () => jobs.some((j) => j.status === "running" || j.status === "queued"),
    [jobs]
  );

  // Smooth 1s client clock ONLY while at least one job is running/queued (0% idle CPU)
  useEffect(() => {
    if (!anyJobBusy) return;
    setNowSec(Date.now() / 1000);
    const id = window.setInterval(() => {
      setNowSec(Date.now() / 1000);
    }, 1000);
    return () => window.clearInterval(id);
  }, [anyJobBusy]);

  const estimatedRunSec = useMemo(
    () =>
      estimateSettingsSeconds(
        timingProfile,
        settings,
        Boolean(selectedJob?.scene_spec)
      ),
    [timingProfile, settings, selectedJob?.id, selectedJob?.scene_spec]
  );

  const selectedLiveEtaSec = useMemo(
    () => (selectedJob ? computeLiveJobEta(selectedJob, nowSec) : null),
    [selectedJob, nowSec]
  );

  const selectedElapsedSec = useMemo(() => {
    if (!selectedJob || selectedJob.status !== "running" || !selectedJob.started_at)
      return null;
    return Math.max(0, Math.floor(nowSec - selectedJob.started_at));
  }, [selectedJob, nowSec]);

  const estimatedRefineSec = useMemo(() => {
    if (!timingProfile) return 4;
    return Math.max(
      3,
      Math.round(
        Math.min(
          timingProfile.stage2_vlm * 0.5,
          Math.max(3.5, timingProfile.stage4_critic * 1.25)
        )
      )
    );
  }, [timingProfile]);

  const nextVerNum =
    selectedJob?.next_version_num || selectedJobOutputs.length + 1;

  return (
    <div className="app-shell">
      {/* Slim 40px Precision Workstation Toolbar */}
      <header className="toolbar">
        <div className="toolbar-left">
          <div className="brand-mark">
            <SplitApertureMark />
            <span>RestorePhoto</span>
          </div>
          {system && (
            <>
              <div className="brand-divider" />
              <span className="hw-readout">
                {system.gpu_name.replace("NVIDIA GeForce ", "")} ·{" "}
                {system.gpu_backend}
              </span>
            </>
          )}
        </div>

        <div className="toolbar-center">
          <div className="seg-track">
            <button
              className={`seg-item ${viewMode === "split" ? "active" : ""}`}
              disabled={!selectedOutput}
              onClick={() => setViewMode("split")}
            >
              <span>Split</span>
              <span className="kbd-hint">1</span>
            </button>
            <button
              className={`seg-item ${viewMode === "side" ? "active" : ""}`}
              disabled={!selectedOutput}
              onClick={() => setViewMode("side")}
            >
              <span>2-Up</span>
              <span className="kbd-hint">2</span>
            </button>
            <button
              className={`seg-item ${viewMode === "after" ? "active" : ""}`}
              onClick={() => setViewMode("after")}
            >
              <span>{selectedOutput ? "Ergebnis" : "Quelle"}</span>
              <span className="kbd-hint">3</span>
            </button>
            <button
              className={`seg-item ${viewMode === "luminance" ? "active" : ""}`}
              disabled={!selectedJob?.mastered_gray_url}
              onClick={() => setViewMode("luminance")}
            >
              <span>Luminanz L*</span>
              <span className="kbd-hint">4</span>
            </button>
            <button
              className={`seg-item ${
                viewMode === "diagnostic" ? "active" : ""
              }`}
              disabled={!selectedOutput?.diagnostic_url}
              onClick={() => setViewMode("diagnostic")}
            >
              <span>300% Audit</span>
              <span className="kbd-hint">5</span>
            </button>
          </div>
        </div>

        <div className="toolbar-right">
          {selectedOutput?.output_2x_url && (
            <div className="seg-track mono">
              <button
                className={`seg-item ${previewRes === "1x" ? "active" : ""}`}
                onClick={() => setPreviewRes("1x")}
              >
                1×
              </button>
              <button
                className={`seg-item ${previewRes === "2x" ? "active" : ""}`}
                onClick={() => setPreviewRes("2x")}
              >
                2× SR
              </button>
            </div>
          )}

          <div className="seg-track mono">
            {(["fit", 1, 2, 3] as const).map((z) => (
              <button
                key={String(z)}
                className={`seg-item ${zoom === z ? "active" : ""}`}
                onClick={() => setZoom(z)}
              >
                {z === "fit" ? "Fit" : `${z * 100}%`}
              </button>
            ))}
          </div>

          <button
            className="engine-status-btn"
            onClick={() => setModelModalOpen(true)}
          >
            <span
              className={`led ${
                download?.active ? "busy" : activePackReady ? "ok" : "warn"
              }`}
            />
            <span>
              {download?.active
                ? `Download ${download.percent.toFixed(0)}%`
                : activePackReady
                ? "Modelle"
                : "Modelle laden"}
            </span>
          </button>
        </div>
      </header>

      {/* Main 3-Column Darkroom Workstation */}
      <div className="workstation-grid">
        {/* LEFT PANE: Source Catalog */}
        <aside
          className="catalog-pane"
          onDragOver={(e) => {
            e.preventDefault();
            setDraggingCatalog(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node)) {
              setDraggingCatalog(false);
            }
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDraggingCatalog(false);
            handleUploadFiles(Array.from(e.dataTransfer.files || []));
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept="image/*"
            style={{ display: "none" }}
            onChange={(e) => {
              handleUploadFiles(Array.from(e.target.files || []));
              e.target.value = "";
            }}
          />

          <div className="pane-header">
            <span className="pane-title">
              Quelle <span className="pane-count">{jobs.length}</span>
            </span>
            <div className="header-actions">
              <button
                className="tool-btn"
                onClick={() => fileInputRef.current?.click()}
                title=" Bilddateien importieren"
              >
                <Plus size={12} /> Datei
              </button>
              <button
                className={`tool-btn ${pathDrawerOpen ? "active" : ""}`}
                onClick={() => setPathDrawerOpen((o) => !o)}
                title="Lokalen Ordnerpfad öffnen"
              >
                <FolderOpen size={12} />
              </button>
            </div>
          </div>

          {pathDrawerOpen && (
            <div className="path-drawer">
              <input
                className="field-input"
                placeholder="Ordner- oder Bildpfad …"
                value={folderInput}
                autoFocus
                onChange={(e) => setFolderInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleAddPath();
                  if (e.key === "Escape") setPathDrawerOpen(false);
                }}
              />
              <button className="tool-btn" onClick={handleAddPath}>
                Öffnen
              </button>
            </div>
          )}

          <div className="catalog-list">
            {jobs.map((j) => {
              const outs =
                j.outputs && j.outputs.length > 0
                  ? j.outputs
                  : j.variants || [];
              const srcThumb = resolveMediaUrl(j.raw_input_url || j.input_url);
              const isBusy = j.status === "running" || j.status === "queued";
              const rowEta = isBusy ? computeLiveJobEta(j, nowSec) : null;

              return (
                <div
                  key={j.id}
                  className={`catalog-row ${
                    selectedJob?.id === j.id ? "selected" : ""
                  }`}
                  onClick={() => setSelectedJobId(j.id)}
                >
                  {srcThumb ? (
                    <img
                      className="source-thumb"
                      src={srcThumb}
                      alt={j.filename}
                    />
                  ) : (
                    <div className="source-thumb" />
                  )}

                  <div className="catalog-meta">
                    <div className="catalog-name" title={j.filename}>
                      {j.filename}
                    </div>
                    <div className="catalog-sub">
                      <span>
                        {j.width}×{j.height}
                      </span>
                      <span
                        className={`take-counter ${
                          outs.length >= 2 ? "has-multi" : ""
                        }`}
                      >
                        {isBusy
                          ? `V${j.next_version_num || outs.length + 1} · ${
                              j.status === "queued"
                                ? "Wartet"
                                : `${j.progress.toFixed(0)}%`
                            }${rowEta ? ` · ${formatShortDuration(rowEta)}` : ""}`
                          : `${outs.length} ${
                              outs.length === 1 ? "Fassung" : "Fassungen"
                            }`}
                      </span>
                    </div>
                    {isBusy && (
                      <div className="row-progress">
                        <div
                          className="row-progress-fill"
                          style={{ width: `${j.progress}%` }}
                        />
                      </div>
                    )}
                  </div>

                  <button
                    className="row-remove"
                    title="Aus Katalog entfernen"
                    onClick={(e) => {
                      e.stopPropagation();
                      api.deleteJob(j.id).then((r) => applyIncomingJobs(r.jobs));
                    }}
                  >
                    <X size={12} />
                  </button>
                </div>
              );
            })}
          </div>

          {draggingCatalog && (
            <div className="drop-overlay">
              <Upload size={18} />
              <span>Fotos hier ablegen</span>
            </div>
          )}
        </aside>

        {/* CENTER PANE: Loupe + Takes Filmstrip */}
        <SplitCanvas
          job={selectedJob}
          outputs={selectedJobOutputs}
          selectedOutput={selectedOutput}
          onSelectOutput={(oid) => {
            if (!selectedJob) return;
            setSelectedOutputByJob((m) => ({ ...m, [selectedJob.id]: oid }));
          }}
          compareSource={compareSource}
          onChangeCompareSource={(src) => {
            if (!selectedJob) return;
            setCompareSourceByJob((m) => ({ ...m, [selectedJob.id]: src }));
          }}
          onDeleteOutput={handleDeleteOutput}
          onAdoptSettings={handleAdoptSettings}
          viewMode={viewMode}
          onChangeViewMode={setViewMode}
          zoom={zoom}
          onZoomChange={setZoom}
          previewRes={previewRes}
          liveEtaText={
            selectedLiveEtaSec ? formatShortDuration(selectedLiveEtaSec) : ""
          }
          onDropFiles={handleUploadFiles}
        />

        {/* RIGHT PANE: Tactile Development Inspector */}
        <aside className="inspector-pane">
          <div className="pane-header">
            <span className="pane-title">Entwicklung</span>
            {selectedJob && (
              <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                Ziel → V{nextVerNum}
              </span>
            )}
          </div>

          {/* Active Render Strip */}
          {selectedJob &&
            (selectedJob.status === "running" ||
              selectedJob.status === "queued") && (
              <div className="active-job-strip">
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    fontSize: 11.5,
                  }}
                >
                  <span style={{ fontWeight: 500 }}>
                    {selectedJob.status === "queued"
                      ? `Eingereiht V${nextVerNum}`
                      : `Entwickelt V${nextVerNum} …`}
                  </span>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                    {selectedElapsedSec !== null
                      ? `${formatShortDuration(selectedElapsedSec, false)} · `
                      : ""}
                    {selectedLiveEtaSec !== null
                      ? `ETA ${formatShortDuration(selectedLiveEtaSec)}`
                      : `${selectedJob.progress.toFixed(0)}%`}
                  </span>
                </div>
                <div className="strip-track">
                  <div
                    className="strip-fill"
                    style={{ width: `${selectedJob.progress}%` }}
                  />
                </div>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <span
                    style={{
                      fontSize: 11,
                      color: "var(--text-lo)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {selectedJob.message}
                  </span>
                  <button
                    className="btn-stop"
                    onClick={() =>
                      api
                        .cancelJob(selectedJob.id)
                        .then((r) => applyIncomingJobs(r.jobs))
                    }
                  >
                    <Square size={10} /> Stopp
                  </button>
                </div>
              </div>
            )}

          <div className="inspector-body">
            {/* Section 1: Color Engine */}
            <div className="insp-section">
              <div className="insp-head">
                <span className="insp-label">Farb-Engine</span>
                <span
                  className="insp-value"
                  title={
                    timingProfile?.source === "calibrated"
                      ? `Selbstkalibriert aus ${timingProfile.samples_recorded} lokalen Messläufen`
                      : "Hardware-Schätzwert für diese Konfiguration"
                  }
                >
                  {settings.backend === "flux3" ? "16 Steps" : "4 Steps"}
                  {estimatedRunSec !== null
                    ? ` · ${formatShortDuration(estimatedRunSec)}`
                    : ""}
                </span>
              </div>

              <div className="seg-track full cols-2">
                <button
                  className={`seg-item ${
                    settings.backend === "flux3" ? "active" : ""
                  }`}
                  onClick={() =>
                    setSettings((s) => ({ ...s, backend: "flux3", quant: "q6" }))
                  }
                >
                  FLUX.3 Q6
                </button>
                <button
                  className={`seg-item ${
                    settings.backend === "fibo2" ? "active" : ""
                  }`}
                  onClick={() =>
                    setSettings((s) => ({ ...s, backend: "fibo2" }))
                  }
                >
                  Fibo 2.0 Turbo
                </button>
              </div>

              <div className="engine-caption">
                {settings.backend === "flux3"
                  ? "Neutrale Archiv-Farbwiedergabe, kühles Tageslicht & feine Hauttöne."
                  : "Schnelle 4-Step-Synthese mit wärmerer Vintage-Charakteristik."}
              </div>

              {settings.backend === "flux3" && (
                <div className="param-row">
                  <span className="param-name">9B Prompt-Upsampler</span>
                  <button
                    className={`toggle ${settings.use_pup ? "on" : ""}`}
                    onClick={() =>
                      setSettings((s) => ({ ...s, use_pup: !s.use_pup }))
                    }
                  />
                </div>
              )}
            </div>

            {/* Section 2: Chroma Density */}
            <div className="insp-section">
              <div className="insp-head">
                <span className="insp-label">OKLab Farbdichte</span>
                <span className="insp-value">
                  {settings.chroma_gain.toFixed(2)}×
                </span>
              </div>

              <input
                type="range"
                className="range-slider"
                min={0.65}
                max={1.65}
                step={0.05}
                value={settings.chroma_gain}
                onChange={(e) =>
                  setSettings((s) => ({
                    ...s,
                    chroma_gain: parseFloat(e.target.value),
                  }))
                }
              />

              <div className="preset-ticks mono">
                {CHROMA_TICKS.map((t) => (
                  <button
                    key={t.label}
                    className={`tick-btn ${
                      Math.abs(settings.chroma_gain - t.val) < 0.04
                        ? "active"
                        : ""
                    }`}
                    onClick={() =>
                      setSettings((s) => ({ ...s, chroma_gain: t.val }))
                    }
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Section 3: Seed & Processing */}
            <div className="insp-section">
              <div className="insp-head">
                <span className="insp-label">Seed & Geometrie</span>
              </div>

              <div className="seed-bar">
                <div className="seg-track">
                  <button
                    className={`seg-item ${autoSeed ? "active" : ""}`}
                    onClick={() => setAutoSeed(true)}
                  >
                    Auto
                  </button>
                  <button
                    className={`seg-item ${!autoSeed ? "active" : ""}`}
                    onClick={() => setAutoSeed(false)}
                  >
                    Fix
                  </button>
                </div>

                <input
                  type="number"
                  className="field-input mono"
                  value={settings.seed}
                  disabled={autoSeed}
                  onChange={(e) =>
                    setSettings((s) => ({
                      ...s,
                      seed: parseInt(e.target.value || "42", 10) || 42,
                    }))
                  }
                />

                <button
                  className="tool-btn"
                  style={{ height: 26 }}
                  title="Neuen Zufalls-Seed würfeln"
                  onClick={() => {
                    setAutoSeed(false);
                    setSettings((s) => ({
                      ...s,
                      seed: rollRandomSeed(s.seed),
                    }));
                  }}
                >
                  <Dices size={13} />
                </button>
              </div>

              <div className="param-row">
                <span className="param-name">Varianten pro Lauf</span>
                <div className="seg-track mono">
                  {[1, 2, 3].map((n) => (
                    <button
                      key={n}
                      className={`seg-item ${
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

              <div className="param-row">
                <span className="param-name">2× Super-Resolution</span>
                <button
                  className={`toggle ${settings.upscale === "2x" ? "on" : ""}`}
                  onClick={() =>
                    setSettings((s) => ({
                      ...s,
                      upscale: s.upscale === "2x" ? null : "2x",
                    }))
                  }
                />
              </div>

              <div className="param-row">
                <span className="param-name">Papierrand behalten</span>
                <button
                  className={`toggle ${settings.keep_border ? "on" : ""}`}
                  onClick={() =>
                    setSettings((s) => ({
                      ...s,
                      keep_border: !s.keep_border,
                    }))
                  }
                />
              </div>

              <div
                className="param-row"
                title="Erlaubt Abdunkeln/Aufhellen von Oberflächen (z. B. dunkle Hauttöne oder schwarzer Lack) unter Erhalt aller Original-Poren & Falten"
              >
                <span className="param-name">
                  Tonwert-Umfärbung (Albedo)
                  {zoneRequestsAlbedo && !settings.allow_albedo_shift ? " · Auto" : ""}
                </span>
                <button
                  className={`toggle ${effectiveAlbedoShift ? "on" : ""}`}
                  onClick={() =>
                    setSettings((s) => ({
                      ...s,
                      allow_albedo_shift: !effectiveAlbedoShift,
                    }))
                  }
                />
              </div>

              <input
                className="field-input"
                placeholder={`Bezeichnung für V${nextVerNum} (optional) …`}
                value={settings.run_label}
                onChange={(e) =>
                  setSettings((s) => ({ ...s, run_label: e.target.value }))
                }
              />
            </div>

            {/* Section 4: Unified Zone Palette (always driven by the bottom white Develop button!) */}
            {selectedJob && (
              <div className="insp-section">
                <button
                  className="section-toggle"
                  onClick={() => setZonesOpen((o) => !o)}
                >
                  <span className="insp-label">
                    Zonen-Palette
                    {editedSpec ? ` (${editedSpec.zones.length})` : ""}
                  </span>
                  <span
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 8,
                    }}
                  >
                    {hasZoneEdits && (
                      <span
                        className="mono"
                        style={{ fontSize: 10, color: "var(--signal-amber)" }}
                      >
                        {modifiedZoneIndices.size} editiert
                      </span>
                    )}
                    {zonesOpen ? (
                      <ChevronUp size={13} color="var(--text-lo)" />
                    ) : (
                      <ChevronDown size={13} color="var(--text-lo)" />
                    )}
                  </span>
                </button>

                {zonesOpen && (
                  <div className="zone-stack">
                    <div className="zone-toolbar">
                      <button
                        className="tool-btn"
                        disabled={
                          Boolean(rescanningJobId) ||
                          refiningZones ||
                          selectedJob.status === "running" ||
                          selectedJob.status === "queued"
                        }
                        title="Qwen3-VL Szenen-KI erneut über das S/W-Original laufen lassen und Zonen frisch erkennen"
                        onClick={handleRescanZones}
                      >
                        {rescanningJobId === selectedJob.id ? (
                          <>
                            <Loader2 size={11} className="spin" />
                            <span>Analysiere S/W-Foto …</span>
                          </>
                        ) : (
                          <>
                            <RefreshCw size={11} />
                            <span>
                              {editedSpec
                                ? "Zonen neu"
                                : "Zonen jetzt erkennen"}
                              {timingProfile
                                ? ` · ${formatShortDuration(
                                    timingProfile.stage2_vlm
                                  )}`
                                : ""}
                            </span>
                          </>
                        )}
                      </button>

                      <div
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: 4,
                        }}
                      >
                        {preRefineSpec && (
                          <button
                            className="tool-btn"
                            disabled={refiningZones}
                            title="Letzte KI-Verfeinerung rückgängig machen"
                            onClick={() => {
                              setEditedSpec(preRefineSpec);
                              setPreRefineSpec(null);
                            }}
                          >
                            <span>KI-Undo</span>
                          </button>
                        )}

                        {hasZoneEdits && selectedJob.scene_spec && (
                          <button
                            className="tool-btn"
                            disabled={refiningZones}
                            title="Alle Zonen auf aktuelle Original-Analyse zurücksetzen"
                            onClick={() => {
                              if (!selectedJob.scene_spec) return;
                              setPreRefineSpec(null);
                              setEditedSpec(
                                JSON.parse(
                                  JSON.stringify(selectedJob.scene_spec)
                                )
                              );
                            }}
                          >
                            <RotateCcw size={11} />
                            <span>Reset</span>
                          </button>
                        )}
                      </div>
                    </div>

                    {editedSpec && (
                      <div className="zone-ai-box">
                        <button
                          className={`zone-ai-btn ${
                            modifiedZoneIndices.size > 0 ||
                            zoneDirective.trim().length > 0
                              ? "ready"
                              : ""
                          }`}
                          disabled={
                            refiningZones ||
                            Boolean(rescanningJobId) ||
                            (modifiedZoneIndices.size === 0 &&
                              zoneDirective.trim().length === 0)
                          }
                          title={
                            zoneDirective.trim()
                              ? "Stil-Impuls per Qwen3-VL auf passende Bildzonen übertragen"
                              : modifiedZoneIndices.size > 0
                              ? "Editierte Kurznotizen per Qwen3-VL in präzise englische Farb- & Lichtbeschreibungen übersetzen"
                              : "Editiere eine Zone unten oder gib einen Stil-Impuls ein"
                          }
                          onClick={() => handleRefineZones()}
                        >
                          {refiningZones ? (
                            <>
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: 6,
                                }}
                              >
                                <Loader2 size={11} className="spin" />
                                <span>KI verfeinert Zonen …</span>
                              </span>
                              <span className="zone-ai-eta mono">
                                {formatShortDuration(estimatedRefineSec)}
                              </span>
                            </>
                          ) : (
                            <>
                              <span>
                                {zoneDirective.trim()
                                  ? "KI-Anweisung anwenden"
                                  : modifiedZoneIndices.size > 0
                                  ? `Edits mit KI verfeinern (${modifiedZoneIndices.size})`
                                  : "Edits mit KI verfeinern"}
                              </span>
                              <span className="zone-ai-eta mono">
                                {formatShortDuration(estimatedRefineSec)}
                              </span>
                            </>
                          )}
                        </button>

                        <input
                          className="field-input zone-ai-input"
                          spellCheck={false}
                          disabled={refiningZones || Boolean(rescanningJobId)}
                          placeholder="Oder Stil-Impuls (z. B. Cyberpunk Neon, Herbst) …"
                          value={zoneDirective}
                          onChange={(e) => setZoneDirective(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" && zoneDirective.trim()) {
                              e.preventDefault();
                              handleRefineZones();
                            }
                          }}
                        />
                      </div>
                    )}

                    {!editedSpec ? (
                      <div style={{ fontSize: 11, color: "var(--text-lo)" }}>
                        Noch keine Szenen-Analyse – wird beim ersten Entwickeln
                        automatisch erstellt oder oben per Klick vorab erkannt.
                      </div>
                    ) : (
                      editedSpec.zones.map((z, idx) => {
                        const isMod = modifiedZoneIndices.has(idx);
                        const baseDesc =
                          selectedJob.scene_spec?.zones?.[idx]
                            ?.color_description;
                        return (
                          <div key={idx} className="zone-item">
                            <div
                              className={`zone-item-head ${
                                isMod ? "modified" : ""
                              }`}
                            >
                              <span>{z.zone}</span>
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: 4,
                                }}
                              >
                                <span className="zone-item-loc">
                                  {z.location}
                                </span>
                                {isMod && (
                                  <button
                                    className="zone-mini-ai-btn"
                                    disabled={refiningZones}
                                    title="Nur diese Zone mit KI verfeinern"
                                    onClick={() =>
                                      handleRefineZones([idx], "")
                                    }
                                  >
                                    KI
                                  </button>
                                )}
                                {isMod && baseDesc !== undefined && (
                                  <button
                                    className="zone-revert-btn"
                                    title="Diese Zone zurücksetzen"
                                    onClick={() => {
                                      setEditedSpec((prev) => {
                                        if (!prev) return prev;
                                        const nextZones = [...prev.zones];
                                        nextZones[idx] = {
                                          ...nextZones[idx],
                                          color_description: baseDesc,
                                        };
                                        return { ...prev, zones: nextZones };
                                      });
                                    }}
                                  >
                                    ↺
                                  </button>
                                )}
                              </span>
                            </div>
                            <AutoGrowTextarea
                              value={z.color_description}
                              modified={isMod}
                              onChange={(val) => {
                                setEditedSpec((prev) => {
                                  if (!prev) return prev;
                                  const nextZones = [...prev.zones];
                                  nextZones[idx] = {
                                    ...nextZones[idx],
                                    color_description: val,
                                  };
                                  const nextVariants = prev.variants.map(
                                    (vp, vi) =>
                                      vi === 0
                                        ? {
                                            ...vp,
                                            hero_overrides:
                                              vp.hero_overrides.map((ho) =>
                                                ho.zone.toLowerCase() ===
                                                z.zone.toLowerCase()
                                                  ? {
                                                      ...ho,
                                                      color_description: val,
                                                    }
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
                        );
                      })
                    )}

                    {/* Transparent & Removable Neutral Locks (achromatic_zones) — zero hidden grey overrides! */}
                    {editedSpec &&
                      editedSpec.achromatic_zones &&
                      editedSpec.achromatic_zones.length > 0 && (
                        <div
                          style={{
                            marginTop: 6,
                            paddingTop: 7,
                            borderTop: "1px solid var(--line-subtle)",
                            display: "flex",
                            flexDirection: "column",
                            gap: 5,
                          }}
                        >
                          <span className="insp-label" style={{ fontSize: 9.5 }}>
                            Neutral-Schutz ({editedSpec.achromatic_zones.length} ·
                            Glas / Reifen / Dampf)
                          </span>
                          {editedSpec.achromatic_zones.map((az, aIdx) => (
                            <div
                              key={aIdx}
                              style={{
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "space-between",
                                gap: 6,
                                padding: "4px 7px",
                                background: "var(--bg-canvas)",
                                border: "1px solid var(--line-subtle)",
                                borderRadius: "var(--r-xs)",
                                fontSize: 11,
                                color: "var(--text-mid)",
                              }}
                            >
                              <span
                                style={{
                                  overflow: "hidden",
                                  textOverflow: "ellipsis",
                                  whiteSpace: "nowrap",
                                }}
                                title={`${az.zone}: ${az.color_description}`}
                              >
                                {az.zone}
                              </span>
                              <button
                                className="zone-revert-btn"
                                title="Neutral-Sperre entfernen, damit diese Zone mitkoloriert wird"
                                onClick={() => {
                                  setEditedSpec((prev) => {
                                    if (!prev) return prev;
                                    return {
                                      ...prev,
                                      achromatic_zones:
                                        prev.achromatic_zones.filter(
                                          (_, j) => j !== aIdx
                                        ),
                                    };
                                  });
                                }}
                              >
                                <X size={11} />
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                  </div>
                )}
              </div>
            )}

            {/* Section 5: Monospace Telemetry for Active Take */}
            {selectedOutput && (
              <div className="insp-section" style={{ borderBottom: "none" }}>
                <div className="insp-head">
                  <span className="insp-label">
                    Telemetrie · V{selectedOutput.version_num}
                  </span>
                </div>
                <div className="telemetry-grid">
                  <div className="telemetry-cell">
                    <span className="telemetry-k">SSIM (Luminanz L*)</span>
                    <span className="telemetry-v">
                      {(
                        selectedOutput.fusion_metrics.ssim_luminance_ok * 100
                      ).toFixed(3)}
                      %
                    </span>
                  </div>
                  <div className="telemetry-cell">
                    <span className="telemetry-k">Flow-Drift (p95)</span>
                    <span className="telemetry-v">
                      {selectedOutput.fusion_metrics.flow_p95_raw_px.toFixed(2)}{" "}
                      px
                    </span>
                  </div>
                  <div className="telemetry-cell">
                    <span className="telemetry-k">Mittlere Chroma</span>
                    <span className="telemetry-v">
                      {selectedOutput.fusion_metrics.mean_chroma_ok.toFixed(4)}
                    </span>
                  </div>
                  <div className="telemetry-cell">
                    <span className="telemetry-k">Abdeckung</span>
                    <span className="telemetry-v">
                      {(
                        selectedOutput.critic_verdict.bg_colored_ratio * 100
                      ).toFixed(0)}
                      %
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Sticky Bottom Develop & Export Dock */}
          <div className="inspector-dock">
            {duplicateExistingVersion ? (
              <div className="delta-line warn">
                Identisch zu V{duplicateExistingVersion.version_num} — Auto-Seed
                oder Parameter ändern
              </div>
            ) : (
              selectedOutput &&
              generatorDiffs.length > 0 && (
                <div
                  className="delta-line"
                  title={`Δ zu V${selectedOutput.version_num}: ${generatorDiffs.join(" · ")}`}
                >
                  Δ zu V{selectedOutput.version_num}: {generatorDiffs.join(" · ")}
                </div>
              )
            )}

            <button
              className="btn-develop"
              disabled={
                !selectedJob ||
                Boolean(rescanningJobId) ||
                refiningZones ||
                selectedJob.status === "running" ||
                selectedJob.status === "queued"
              }
              onClick={() =>
                selectedJob && handleGenerateVersion([selectedJob.id])
              }
            >
              <Plus size={14} />
              <span>
                {hasZoneEdits
                  ? `Fassung V${nextVerNum} mit Zonen entwickeln`
                  : `Fassung V${nextVerNum} entwickeln`}
              </span>
              {estimatedRunSec !== null && (
                <span className="btn-eta-dark">
                  {formatShortDuration(estimatedRunSec)}
                </span>
              )}
            </button>

            {selectedOutput && selectedJob && (
              <div className="dock-row-2">
                <button className="btn-outline" onClick={handleExport}>
                  V{selectedOutput.version_num} exportieren
                </button>
                <button
                  className="btn-outline"
                  onClick={() =>
                    api
                      .reveal({
                        target: "job_output",
                        job_id: selectedJob.id,
                        output_id: selectedOutput.output_id,
                        resolution: previewRes,
                      })
                      .catch((e) => showToast((e as Error).message))
                  }
                >
                  Im Explorer
                </button>
              </div>
            )}
          </div>
        </aside>
      </div>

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
              showToast("Modell entfernt");
            })
            .catch((e) => showToast((e as Error).message))
        }
        onRevealModelsDir={() =>
          api.reveal({ target: "models" }).catch(() => {})
        }
      />

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
};
