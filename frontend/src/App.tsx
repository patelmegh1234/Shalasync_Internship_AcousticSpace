import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FileAudio,
  History,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import { WaveformInspector } from "./components/WaveformInspector";
import { SpectrogramCanvas } from "./components/SpectrogramCanvas";
import { validateAudioMagicBytesClient } from "./utils/magicBytes";
import type {
  ForensicsAnalysisResult,
  HistoryItem,
  ModelMetricsResponse,
  SampleClip,
} from "./types";

const API_BASE = "";

export function App() {
  const [samples, setSamples] = useState<SampleClip[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [modelMeta, setModelMeta] = useState<ModelMetricsResponse | null>(null);
  const [activeResult, setActiveResult] = useState<ForensicsAnalysisResult | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshSidebar = async () => {
    try {
      const [smpRes, histRes, metRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/samples`),
        fetch(`${API_BASE}/api/v1/history?limit=12`),
        fetch(`${API_BASE}/api/v1/model/metrics`),
      ]);
      if (smpRes.ok) setSamples((await smpRes.json()).samples ?? []);
      if (histRes.ok) setHistory((await histRes.json()).items ?? []);
      if (metRes.ok) setModelMeta(await metRes.json());
    } catch {
      // Backend starting
    }
  };

  useEffect(() => {
    refreshSidebar();
  }, []);

  const submitAudioFile = async (file: File) => {
    setErrorMsg(null);
    const guard = await validateAudioMagicBytesClient(file);
    if (!guard.valid) {
      setErrorMsg(guard.error ?? "Invalid audio file.");
      return;
    }

    setAudioUrl(URL.createObjectURL(file));
    setIsAnalyzing(true);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/v1/analyze`, { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Inference failed." }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      setActiveResult(await res.json());
      await refreshSidebar();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Failed to analyze clip.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRunSample = async (sample: SampleClip) => {
    setErrorMsg(null);
    setIsAnalyzing(true);
    try {
      const sampleRes = await fetch(`${API_BASE}/api/v1/samples/${sample.filename}`);
      if (!sampleRes.ok) throw new Error("Failed to fetch demo sample.");
      const blob = await sampleRes.blob();
      await submitAudioFile(new File([blob], sample.filename, { type: "audio/wav" }));
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : "Sample run failed.");
      setIsAnalyzing(false);
    }
  };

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
                Room Impulse Response (RIR) Physics &amp; Audio Spectrogram Transformer (Weeks 1–2)
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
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
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-6 lg:grid-cols-12">
        <aside className="space-y-5 lg:col-span-4">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-6 text-center transition hover:border-emerald-500/60">
            <UploadCloud className="mb-2 h-8 w-8 text-emerald-400" />
            <span className="text-sm font-semibold text-white">Drop Suspicious Voice Clip</span>
            <span className="mt-1 text-xs text-slate-400">
              Magic-byte guarded: WAV, MP3, FLAC, OGG (max 25 MB)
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
              Held-Out Speaker Samples
            </h2>
            <div className="space-y-2">
              {samples.map((smp) => (
                <button
                  key={smp.id}
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => handleRunSample(smp)}
                  className="flex w-full items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left text-xs hover:border-slate-600"
                >
                  <span className="truncate font-mono text-slate-200">{smp.filename}</span>
                  <span className="ml-2 rounded bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-slate-300">
                    {smp.category}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <History className="h-4 w-4 text-slate-400" />
              Analysis History
            </h2>
            <div className="max-h-56 space-y-2 overflow-y-auto">
              {history.map((item) => (
                <div
                  key={item.analysis_id}
                  className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
                >
                  <span className="truncate font-medium text-slate-200">{item.filename}</span>
                  <span className="font-mono text-slate-300">
                    {(item.spoof_probability * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </aside>

        <section className="space-y-5 lg:col-span-8">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 sm:col-span-2">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Calibrated Clip Verdict
              </div>
              <div className="mt-2 flex items-center gap-3">
                {activeResult?.verdict === "SYNTHETIC" ? (
                  <AlertTriangle className="h-7 w-7 text-red-400" />
                ) : activeResult?.verdict === "BONAFIDE" ? (
                  <CheckCircle2 className="h-7 w-7 text-emerald-400" />
                ) : (
                  <ShieldCheck className="h-7 w-7 text-slate-400" />
                )}
                <div className="text-2xl font-bold text-white">
                  {isAnalyzing
                    ? "Analyzing..."
                    : activeResult
                      ? activeResult.verdict
                      : "Ready for Inspection"}
                </div>
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Spoof Confidence
              </span>
              <div className="mt-1 font-mono text-3xl font-bold text-white">
                {activeResult ? `${(activeResult.spoof_probability * 100).toFixed(1)}%` : "--"}
              </div>
            </div>
          </div>

          <WaveformInspector audioUrl={audioUrl} segments={[]} seekTargetSec={null} />
          <SpectrogramCanvas preview={activeResult?.spectrogram_preview ?? null} />
        </section>
      </main>
    </div>
  );
}

export default App;
