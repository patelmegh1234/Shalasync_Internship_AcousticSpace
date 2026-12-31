import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import { Pause, Play, ZoomIn, ZoomOut } from "lucide-react";
import type { SegmentAttribution } from "../types";

interface Props {
  audioUrl: string | null;
  segments: SegmentAttribution[];
  seekTargetSec: number | null;
}

export const WaveformInspector: React.FC<Props> = ({
  audioUrl,
  segments,
  seekTargetSec,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [zoomPx, setZoomPx] = useState(40);

  useEffect(() => {
    if (!containerRef.current || !audioUrl) return;

    const regions = RegionsPlugin.create();
    regionsRef.current = regions;

    const ws = WaveSurfer.create({
      container: containerRef.current,
      waveColor: "#38bdf8",
      progressColor: "#10b981",
      cursorColor: "#f8fafc",
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      height: 112,
      normalize: true,
      minPxPerSec: zoomPx,
      plugins: [regions],
    });

    ws.load(audioUrl);

    ws.on("ready", () => {
      setDuration(ws.getDuration());
      regions.clearRegions();
      segments.forEach((seg) => {
        if (seg.label === "SYNTHETIC") {
          regions.addRegion({
            start: seg.start_sec,
            end: seg.end_sec,
            color: "rgba(239, 68, 68, 0.28)",
            drag: false,
            resize: false,
            content: `${Math.round(seg.spoof_probability * 100)}%`,
          });
        } else if (seg.label === "SUSPICIOUS") {
          regions.addRegion({
            start: seg.start_sec,
            end: seg.end_sec,
            color: "rgba(245, 158, 11, 0.24)",
            drag: false,
            resize: false,
          });
        }
      });
    });

    ws.on("play", () => setIsPlaying(true));
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => setIsPlaying(false));
    ws.on("timeupdate", (t) => setCurrentTime(t));

    wsRef.current = ws;
    return () => {
      ws.destroy();
      wsRef.current = null;
    };
  }, [audioUrl, segments]);

  useEffect(() => {
    if (wsRef.current) {
      wsRef.current.zoom(zoomPx);
    }
  }, [zoomPx]);

  useEffect(() => {
    if (wsRef.current && seekTargetSec !== null && duration > 0) {
      wsRef.current.setTime(Math.min(seekTargetSec, duration));
      wsRef.current.play();
    }
  }, [seekTargetSec, duration]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={!audioUrl}
            onClick={() => wsRef.current?.playPause()}
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-500/20 px-3 py-1.5 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/30 disabled:opacity-40"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isPlaying ? "Pause" : "Play Clip"}
          </button>
          <span className="font-mono text-xs text-slate-400">
            {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-red-500/70" /> Synthetic Window
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-500/70" /> Suspicious
          </span>
          <button
            type="button"
            onClick={() => setZoomPx((z) => Math.max(20, z - 20))}
            className="ml-2 rounded border border-slate-700 p-1 hover:bg-slate-800"
            title="Zoom Out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoomPx((z) => Math.min(200, z + 20))}
            className="rounded border border-slate-700 p-1 hover:bg-slate-800"
            title="Zoom In"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {audioUrl ? (
        <div ref={containerRef} className="w-full overflow-x-auto rounded-lg bg-slate-950/80 p-2" />
      ) : (
        <div className="flex h-28 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
          Upload an audio file or load a forensics sample to inspect waveform &amp; anomalous regions
        </div>
      )}
    </div>
  );
};
