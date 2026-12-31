import React, { useEffect, useRef } from "react";
import type { SpectrogramPreview } from "../types";

interface Props {
  preview: SpectrogramPreview | null;
}

export const SpectrogramCanvas: React.FC<Props> = ({ preview }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !preview || preview.matrix.length === 0) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const bins = preview.bins;
    const frames = preview.frames;
    const cellW = canvas.width / frames;
    const cellH = canvas.height / bins;

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (const row of preview.matrix) {
      for (const v of row) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
    const span = Math.max(1e-3, maxVal - minVal);

    for (let b = 0; b < bins; b++) {
      for (let t = 0; t < frames; t++) {
        const norm = (preview.matrix[bins - 1 - b][t] - minVal) / span;
        const hue = 220 - norm * 195; // deep indigo -> cyan -> amber/red
        const light = 10 + norm * 58;
        ctx.fillStyle = `hsl(${hue}, 88%, ${light}%)`;
        ctx.fillRect(t * cellW, b * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }, [preview]);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
          Log-Mel Spectrogram Preview (20 Hz – 8 kHz)
        </h3>
        <span className="font-mono text-[11px] text-slate-500">
          {preview ? `${preview.bins} mel bins × ${preview.frames} frames` : "Awaiting signal"}
        </span>
      </div>
      <canvas
        ref={canvasRef}
        width={640}
        height={160}
        className="h-36 w-full rounded-lg border border-slate-800/80 bg-slate-950"
      />
    </div>
  );
};
