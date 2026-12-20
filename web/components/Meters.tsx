'use client';

import { motion, useReducedMotion } from 'framer-motion';
import { useEffect, useRef, useState } from 'react';
import { get, thermal } from '@/lib/api';

export type Live = Record<string, any>;

/** Polls hardware state, and prefers the websocket when it connects. */
export function useTelemetry(intervalMs = 1500) {
  const [live, setLive] = useState<Live>({});
  const [spec, setSpec] = useState<Live>({});
  const [model, setModel] = useState<Live>({});
  const [history, setHistory] = useState<number[]>([]);
  const push = useRef((l: Live) => {});

  push.current = (l: Live) => {
    setLive(l);
    setHistory((h) => [...h.slice(-59), Number(l.gpu_util_pct ?? l.vram_pct ?? 0)]);
  };

  useEffect(() => {
    let socket: WebSocket | null = null;
    let timer: any;
    let alive = true;

    const poll = async () => {
      try {
        const d = await get('/api/lab/hardware');
        if (!alive) return;
        setSpec(d.spec); setModel(d.model); push.current(d.live);
      } catch {}
    };
    poll();
    timer = setInterval(poll, intervalMs);

    try {
      const base = (process.env.NEXT_PUBLIC_API_URL || window.location.origin)
        .replace(/^http/, 'ws');
      socket = new WebSocket(`${base}/api/lab/telemetry`);
      socket.onmessage = (e) => {
        const d = JSON.parse(e.data);
        push.current(d.live);
        setModel((m) => ({ ...m, ...d.model }));
        clearInterval(timer);
      };
      socket.onclose = () => { clearInterval(timer); timer = setInterval(poll, intervalMs); };
    } catch {}

    return () => { alive = false; clearInterval(timer); socket?.close(); };
  }, [intervalMs]);

  return { live, spec, model, history };
}

function Sparkline({ values }: { values: number[] }) {
  const w = 96, h = 26;
  if (values.length < 2) return <svg width={w} height={h} aria-hidden />;
  const pts = values
    .map((v, i) => `${(i / (values.length - 1)) * w},${h - (Math.min(v, 100) / 100) * (h - 2) - 1}`)
    .join(' ');
  return (
    <svg width={w} height={h} aria-hidden className="overflow-visible">
      <polyline points={pts} fill="none" stroke={thermal(values[values.length - 1])}
        strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

function Bar({ pct }: { pct: number }) {
  const reduce = useReducedMotion();
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-pill bg-[#20242f]">
      <motion.div
        className="h-full rounded-pill"
        style={{ background: thermal(pct) }}
        initial={{ width: reduce ? `${pct}%` : 0 }}
        animate={{ width: `${Math.min(pct, 100)}%` }}
        transition={{ duration: reduce ? 0 : 0.45, ease: 'easeOut' }}
      />
    </div>
  );
}

export function MeterStrip({ live, spec, history }:
  { live: Live; spec: Live; history: number[] }) {
  const vramPct = Number(live.vram_pct ?? 0);
  const util = live.gpu_util_pct;
  const reduce = useReducedMotion();

  return (
    <motion.section
      initial={reduce ? false : { opacity: 0, y: -6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: 'easeOut' }}
      className="panel grid gap-px overflow-hidden bg-line sm:grid-cols-2 lg:grid-cols-4"
      aria-label="Live hardware readout"
    >
      <div className="bg-panel p-4">
        <div className="flex items-baseline justify-between text-muted">
          <span className="text-xs">Video memory in use</span>
          <span className="num text-xs">{vramPct.toFixed(0)}%</span>
        </div>
        <p className="num mt-1.5 text-2xl text-ink">
          {live.vram_used_mb?.toLocaleString() ?? '—'}
          <span className="ml-1 text-sm text-muted">
            / {live.vram_total_mb?.toLocaleString() ?? '—'} MB
          </span>
        </p>
        <div className="mt-3"><Bar pct={vramPct} /></div>
      </div>

      <div className="bg-panel p-4">
        <div className="flex items-baseline justify-between text-muted">
          <span className="text-xs">Shader utilisation</span>
          <span className="num text-xs">last 60 s</span>
        </div>
        <div className="mt-1.5 flex items-end justify-between gap-3">
          <p className="num text-2xl text-ink">
            {util == null ? '—' : `${util}%`}
          </p>
          <Sparkline values={history} />
        </div>
        <p className="mt-2 text-xs leading-snug text-muted">
          Low during decode is normal: the shaders wait on memory.
        </p>
      </div>

      <div className="bg-panel p-4">
        <span className="text-xs text-muted">Temperature and power</span>
        <p className="num mt-1.5 text-2xl text-ink">
          {live.temp_c == null ? '—' : `${live.temp_c}°C`}
          <span className="ml-2 text-sm text-muted">
            {live.power_w == null ? '' : `${live.power_w} W`}
          </span>
        </p>
        <div className="mt-3"><Bar pct={Math.min(Number(live.temp_c ?? 0) / 95 * 100, 100)} /></div>
      </div>

      <div className="bg-panel p-4">
        <span className="text-xs text-muted">Memory bandwidth ceiling</span>
        <p className="num mt-1.5 text-2xl text-ink">
          {spec.bandwidth_gbs ?? '—'}<span className="ml-1 text-sm text-muted">GB/s</span>
        </p>
        <p className="mt-2 text-xs leading-snug text-muted">
          {spec.name ?? 'Detecting device'}
          {spec.bandwidth_estimated ? ' · bandwidth estimated' : ''}
        </p>
      </div>
    </motion.section>
  );
}
