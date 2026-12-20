'use client';

import { useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import AgentPanel from '@/components/AgentPanel';
import ArchPanel from '@/components/ArchPanel';
import ChatPanel from '@/components/ChatPanel';
import KernelPanel from '@/components/KernelPanel';
import LabPanel from '@/components/LabPanel';
import RetrievalPanel from '@/components/RetrievalPanel';
import StudioPanel from '@/components/StudioPanel';
import { MeterStrip, useTelemetry } from '@/components/Meters';

const TABS = [
  { id: 'chat', label: 'Chat', hint: 'Generate, and watch what it costs' },
  { id: 'retrieval', label: 'Retrieval', hint: 'Index documents, inspect the ranking' },
  { id: 'agent', label: 'Agent', hint: 'Tool use, one step at a time' },
  { id: 'architectures', label: 'Architectures', hint: 'Experts, sparsity, adaptive depth' },
  { id: 'kernels', label: 'Kernels & evals', hint: 'Custom CUDA, and what quantisation costs' },
  { id: 'lab', label: 'Lab', hint: 'Swap weights, sweep configurations' },
  { id: 'studio', label: 'Studio', hint: 'Images and speech' },
] as const;

type TabId = (typeof TABS)[number]['id'];

export default function Home() {
  const [tab, setTab] = useState<TabId>('chat');
  const { live, spec, model, history } = useTelemetry();
  const reduce = useReducedMotion();
  const active = TABS.find((t) => t.id === tab)!;

  return (
    <div className="mx-auto max-w-[1280px] px-4 py-6 sm:px-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[26px] font-medium leading-none tracking-tight">Saturate</h1>
          <p className="mt-2 max-w-[58ch] text-sm leading-relaxed text-muted">
            A serving lab for one consumer GPU. Every answer comes back with the memory
            traffic it caused, so tuning is a measurement rather than a guess.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <span className="tag">
            <span className="h-1.5 w-1.5 rounded-pill"
              style={{ background: model.ready ? '#4D8DFF' : model.error ? '#FF5765' : '#FF9A3C' }} />
            {model.ready ? model.model_id?.split('/').pop()
              : model.loading ? 'loading model, first run downloads about 1 GB'
              : model.error ? 'model failed to load' : 'no model loaded'}
          </span>
          {model.precision && <span className="tag">{model.precision}</span>}
          {model.adapter && <span className="tag">adapter: {model.adapter}</span>}
          <span className="tag">{spec.capability || '—'}</span>
        </div>
      </header>

      <div className="mt-6">
        <MeterStrip live={live} spec={spec} history={history} />
      </div>

      <nav className="mt-6 flex flex-wrap items-center gap-1 border-b border-line" role="tablist">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`relative px-3 py-2.5 text-sm transition-colors ${
              tab === t.id ? 'text-ink' : 'text-muted hover:text-ink'}`}>
            {t.label}
            {tab === t.id && (
              <motion.span layoutId="tab-underline"
                className="absolute inset-x-2 -bottom-px h-px bg-cold"
                transition={{ duration: reduce ? 0 : 0.2 }} />
            )}
          </button>
        ))}
        <span className="ml-auto hidden pr-1 text-xs text-muted sm:block">{active.hint}</span>
      </nav>

      <main className="mt-4">
        {tab === 'chat' && <ChatPanel />}
        {tab === 'retrieval' && <RetrievalPanel />}
        {tab === 'agent' && <AgentPanel />}
        {tab === 'architectures' && <ArchPanel />}
        {tab === 'kernels' && <KernelPanel />}
        {tab === 'lab' && <LabPanel model={model} />}
        {tab === 'studio' && <StudioPanel />}
      </main>

      <footer className="mt-8 flex flex-wrap gap-x-6 gap-y-1 border-t border-line pt-4 text-xs text-muted">
        <span>{spec.name ?? 'detecting GPU'}</span>
        <span className="num">{spec.total_vram_gb ?? '—'} GB VRAM</span>
        <span className="num">{spec.bandwidth_gbs ?? '—'} GB/s</span>
        <a className="ml-auto hover:text-ink"
          href={`${process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8001'}/docs`}
          target="_blank" rel="noreferrer">API reference</a>
      </footer>
    </div>
  );
}
