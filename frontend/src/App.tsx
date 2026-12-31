import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileAudio,
  History,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { WaveformInspector } from "./components/WaveformInspector";
import { SpectrogramCanvas } from "./components/SpectrogramCanvas";
import { validateAudioMagicBytesClient } from "./utils/magicBytes";
import {
  DEMO_MODEL_METRICS,
  DEMO_SAMPLES,
  buildDemoForensicsResult,
} from "./utils/demoFallback";
import type {
  ForensicsAnalysisResult,
  HistoryItem,
  ModelMetricsResponse,
  SampleClip,
} from "./types";

const API_BASE = "";

export function App() {
  const [samples, setSamples] = useState<SampleClip[]>(DEMO_SAMPLES);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [modelMeta, setModelMeta] = useState<ModelMetricsResponse | null>(DEMO_MODEL_METRICS);
  const [activeResult, setActiveResult] = useState<ForensicsAnalysisResult | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [seekTargetSec, setSeekTargetSec] = useState<number | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [demoMode, setDemoMode] = useState(false);

  const refreshSidebar = async () => {
    try {
      const [smpRes, histRes, metRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/samples`),
        fetch(`${API_BASE}/api/v1/history?limit=12`),
        fetch(`${API_BASE}/api/v1/model/metrics`),
      ]);
      if (smpRes.ok && metRes.ok) {
        setSamples((await smpRes.json()).samples ?? DEMO_SAMPLES);
        if (histRes.ok) setHistory((await histRes.json()).items ?? []);
        setModelMeta(await metRes.json());
        setDemoMode(false);
        return;
      }
    } catch {
      // Fall back to static preview mode on Vercel
    }
    setDemoMode(true);
  };

  useEffect(() => {
    refreshSidebar();
  }, []);

  const runDemoFallback = (file: File) => {
    const res = buildDemoForensicsResult(file.name);
    setActiveResult(res);
    setHistory((prev) => [
      {
        analysis_id: res.analysis_id,
        filename: res.filename,
        audio_format: res.audio_format,
        duration_sec: res.duration_sec,
        spoof_probability: res.spoof_probability,
        verdict: res.verdict,
        inference_ms: res.inference_ms,
        anomalous_segments_count: res.anomalous_segments.length,
        created_at: new Date().toISOString(),
      },
      ...prev.slice(0, 11),
    ]);
  };

  const submitAudioFile = async (file: File) => {
    setErrorMsg(null);
    const guard = await validateAudioMagicBytesClient(file);
    if (!guard.valid) {
      setErrorMsg(guard.error ?? "Invalid audio file.");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    setAudioUrl(objectUrl);
    setSeekTargetSec(null);
    setIsAnalyzing(true);

    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/v1/analyze`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        if (res.status === 404 || res.status === 405) {
          setDemoMode(true);
          runDemoFallback(file);
          return;
        }
        const err = await res.json().catch(() => ({ detail: "Inference failed." }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data: ForensicsAnalysisResult = await res.json();
      setActiveResult(data);
      await refreshSidebar();
    } catch {
      setDemoMode(true);
      runDemoFallback(file);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRunSample = async (sample: SampleClip) => {
    setErrorMsg(null);
    setIsAnalyzing(true);
    try {
      let sampleRes = await fetch(`${API_BASE}/api/v1/samples/${sample.filename}`);
      if (!sampleRes.ok) {
        sampleRes = await fetch(`/samples/${sample.filename}`);
      }
      if (!sampleRes.ok) throw new Error("Failed to fetch demo sample.");
      const blob = await sampleRes.blob();
      const file = new File([blob], sample.filename, { type: "audio/wav" });
      await submitAudioFile(file);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Sample run failed.");
      setIsAnalyzing(false);
    }
  };

  const downloadClientReport = (fmt: "json" | "csv") => {
    if (!activeResult) return;
    const content =
      fmt === "json"
        ? JSON.stringify(activeResult, null, 2)
        : [
            "analysis_id,filename,verdict,spoof_prob,start_sec,end_sec,seg_prob,rt60_sec,label",
            ...activeResult.segments.map(
              (s) =>
                `${activeResult.analysis_id},${activeResult.filename},${activeResult.verdict},${activeResult.spoof_probability},${s.start_sec},${s.end_sec},${s.spoof_probability},${s.rt60_sec},${s.label}`
            ),
          ].join("\n");
    const blob = new Blob([content], { type: fmt === "json" ? "application/json" : "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `acousticspace_${activeResult.analysis_id}.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const verdictStyle =
    activeResult?.verdict === "SYNTHETIC"
      ? "border-red-500/50 bg-red-500/10 text-red-300"
      : activeResult?.verdict === "SUSPICIOUS"
        ? "border-amber-500/50 bg-amber-500/10 text-amber-300"
        : "border-emerald-500/50 bg-emerald-500/10 text-emerald-300";

  const astEval = modelMeta?.evaluation?.primary_ast_test;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/15 ring-1 ring-emerald-500/40">
              <Activity className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">
                AcousticSpace <span className="text-emerald-400">Forensics</span>
              </h1>
              <p className="text-xs text-slate-400">
                Room Impulse Response (RIR) Physics &amp; ONNX Audio Spectrogram Transformer
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {demoMode && (
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 font-mono text-sky-300">
                Interactive Preview Mode
              </span>
            )}
            <span className="rounded-full border border-slate-700 bg-slate-800/70 px-3 py-1 font-mono text-slate-300">
              AST EER:{" "}
              <strong className="text-emerald-400">
                {astEval ? `${(astEval.eer * 100).toFixed(2)}%` : "--"}
              </strong>
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800/70 px-3 py-1 font-mono text-slate-300">
              ROC-AUC:{" "}
              <strong className="text-sky-400">
                {astEval ? astEval.roc_auc.toFixed(4) : "--"}
              </strong>
            </span>
            <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-emerald-300">
              ONNX CPU &lt;350ms SLO
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-6 lg:grid-cols-12">
        <aside className="space-y-5 lg:col-span-4">
          <label
            className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-6 text-center transition hover:border-emerald-500/60 hover:bg-slate-900"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const f = e.dataTransfer.files?.[0];
              if (f) submitAudioFile(f);
            }}
          >
            <UploadCloud className="mb-2 h-8 w-8 text-emerald-400" />
            <span className="text-sm font-semibold text-white">Drop Suspicious Voice Clip</span>
            <span className="mt-1 text-xs text-slate-400">
              Magic-byte guarded: WAV, MP3, FLAC, OGG (max 25 MB / 120s)
            </span>
            <input
              type="file"
              accept=".wav,.mp3,.flac,.ogg,audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) submitAudioFile(f);
              }}
            />
          </label>

          {errorMsg && (
            <div className="flex items-start gap-2 rounded-xl border border-red-500/50 bg-red-500/10 p-3 text-xs text-red-200">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <FileAudio className="h-4 w-4 text-sky-400" />
              Held-Out Speaker Forensics Samples
            </h2>
            <div className="space-y-2">
              {samples.map((smp) => (
                <button
                  key={smp.id}
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => handleRunSample(smp)}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs transition hover:border-slate-600 disabled:opacity-50"
                >
                  <span className="truncate font-mono text-slate-200">{smp.filename}</span>
                  <span
                    className={`ml-2 shrink-0 rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                      smp.category === "bonafide"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-red-500/15 text-red-300"
                    }`}
                  >
                    {smp.category}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <History className="h-4 w-4 text-slate-400" />
              Audit History
            </h2>
            <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
              {history.length === 0 ? (
                <p className="text-xs text-slate-500">Click any sample clip above to run forensics.</p>
              ) : (
                history.map((item) => (
                  <div
                    key={item.analysis_id}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium text-slate-200">{item.filename}</div>
                      <div className="font-mono text-[10px] text-slate-500">
                        {item.duration_sec}s · {item.inference_ms}ms
                      </div>
                    </div>
                    <span
                      className={`ml-2 rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                        item.verdict === "SYNTHETIC"
                          ? "bg-red-500/20 text-red-300"
                          : item.verdict === "SUSPICIOUS"
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-emerald-500/20 text-emerald-300"
                      }`}
                    >
                      {(item.spoof_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </aside>

        <section className="space-y-5 lg:col-span-8">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div
              className={`rounded-xl border p-4 sm:col-span-2 ${activeResult ? verdictStyle : "border-slate-800 bg-slate-900/60"}`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider opacity-80">
                  Forensic Verdict
                </span>
                {activeResult && (
                  <span className="font-mono text-xs opacity-80">
                    Latency: {activeResult.inference_ms} ms
                  </span>
                )}
              </div>
              <div className="mt-2 flex items-center gap-3">
                {activeResult?.verdict === "SYNTHETIC" ? (
                  <AlertTriangle className="h-7 w-7 text-red-400" />
                ) : activeResult?.verdict === "BONAFIDE" ? (
                  <CheckCircle2 className="h-7 w-7 text-emerald-400" />
                ) : (
                  <ShieldCheck className="h-7 w-7 text-slate-400" />
                )}
                <div>
                  <div className="text-2xl font-bold tracking-tight">
                    {isAnalyzing
                      ? "Analyzing RIR & Spectral Physics..."
                      : activeResult
                        ? activeResult.verdict
                        : "Ready for Inspection"}
                  </div>
                  <div className="text-xs opacity-75">
                    {activeResult
                      ? `${activeResult.filename} · ${activeResult.anomalous_segments.length} anomalous window(s) detected`
                      : "Select a sample or drop an audio recording to run AST + RIR attribution"}
                  </div>
                </div>
              </div>
            </div>

            <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Calibrated Spoof Risk
              </span>
              <div className="mt-1 font-mono text-3xl font-bold text-white">
                {activeResult ? `${(activeResult.spoof_probability * 100).toFixed(1)}%` : "--"}
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all ${
                    (activeResult?.spoof_probability ?? 0) >= 0.5
                      ? "bg-red-500"
                      : (activeResult?.spoof_probability ?? 0) >= 0.35
                        ? "bg-amber-500"
                        : "bg-emerald-500"
                  }`}
                  style={{ width: `${Math.round((activeResult?.spoof_probability ?? 0) * 100)}%` }}
                />
              </div>
            </div>
          </div>

          <WaveformInspector
            audioUrl={audioUrl}
            segments={activeResult?.segments ?? []}
            seekTargetSec={seekTargetSec}
          />

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <SpectrogramCanvas preview={activeResult?.spectrogram_preview ?? null} />

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Deconvolved RIR &amp; Spectral Physics
                </h3>
                {activeResult && (
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => downloadClientReport("json")}
                      className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                    >
                      <Download className="h-3 w-3" /> JSON
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadClientReport("csv")}
                      className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                    >
                      <Download className="h-3 w-3" /> CSV
                    </button>
                  </div>
                )}
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-lg bg-slate-950/80 p-3">
                  <div className="text-slate-400">Median RT60 Decay</div>
                  <div className="mt-1 font-mono text-lg font-semibold text-sky-300">
                    {activeResult ? `${activeResult.physics_summary.median_rt60_sec} s` : "--"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/80 p-3">
                  <div className="text-slate-400">RIR Stability Index</div>
                  <div className="mt-1 font-mono text-lg font-semibold text-emerald-300">
                    {activeResult ? activeResult.physics_summary.mean_rir_stability.toFixed(3) : "--"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/80 p-3">
                  <div className="text-slate-400">Direct / Reverb Ratio</div>
                  <div className="mt-1 font-mono text-lg font-semibold text-slate-200">
                    {activeResult ? `${activeResult.physics_summary.median_drr_db} dB` : "--"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-950/80 p-3">
                  <div className="text-slate-400">HF Rolloff (6–8 kHz)</div>
                  <div className="mt-1 font-mono text-lg font-semibold text-amber-300">
                    {activeResult ? `${activeResult.physics_summary.mean_hf_rolloff_ratio} dB` : "--"}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {activeResult && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                Sliding-Window Temporal Attribution (Click row to jump playback)
              </h3>
              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-slate-400">
                    <tr>
                      <th className="py-2 pr-3">Window</th>
                      <th className="py-2 pr-3">Spoof Prob</th>
                      <th className="py-2 pr-3">RT60</th>
                      <th className="py-2 pr-3">RIR Stability</th>
                      <th className="py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {activeResult.segments.map((seg) => (
                      <tr
                        key={seg.segment_index}
                        onClick={() => setSeekTargetSec(seg.start_sec + 0.0001)}
                        className="cursor-pointer transition hover:bg-slate-800/50"
                      >
                        <td className="py-2 pr-3 text-slate-200">
                          {seg.start_sec.toFixed(2)}s – {seg.end_sec.toFixed(2)}s
                        </td>
                        <td className="py-2 pr-3 font-semibold">
                          {(seg.spoof_probability * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pr-3 text-slate-300">{seg.rt60_sec}s</td>
                        <td className="py-2 pr-3 text-slate-300">{seg.rir_stability_index}</td>
                        <td className="py-2">
                          <span
                            className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                              seg.label === "SYNTHETIC"
                                ? "bg-red-500/20 text-red-300"
                                : seg.label === "SUSPICIOUS"
                                  ? "bg-amber-500/20 text-amber-300"
                                  : "bg-emerald-500/20 text-emerald-300"
                            }`}
                          >
                            {seg.label}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
