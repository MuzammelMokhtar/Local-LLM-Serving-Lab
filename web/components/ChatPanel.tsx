'use client';

import { useRef, useState } from 'react';
import { Square, Send } from 'lucide-react';
import { stream, type Json } from '@/lib/api';

type Turn = { role: 'user' | 'assistant'; content: string; stats?: Json; hits?: Json[] };

const KV_HELP: Record<string, string> = {
  fp16: 'Full precision cache. The baseline.',
  int8: 'Keys and values stored as int8 with an fp16 window of recent tokens. About 1.9x smaller.',
};

export default function ChatPanel() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [grounded, setGrounded] = useState(false);
  const [kvMode, setKvMode] = useState<'fp16' | 'int8'>('fp16');
  const [speculative, setSpeculative] = useState(0);
  const [maxTokens, setMaxTokens] = useState(320);
  const [error, setError] = useState('');
  const abort = useRef<AbortController | null>(null);

  async function send() {
    const text = input.trim();
    if (!text || busy) return;
    setError('');
    setInput('');
    const history = [...turns, { role: 'user' as const, content: text }];
    setTurns([...history, { role: 'assistant', content: '' }]);
    setBusy(true);
    abort.current = new AbortController();

    const path = grounded ? '/api/chat/rag/stream' : '/api/chat/stream';
    const payload: Json = {
      messages: history.map(({ role, content }) => ({ role, content })),
      max_new_tokens: maxTokens, kv_mode: kvMode, speculative,
      ...(grounded ? { top_k: 4 } : {}),
    };

    try {
      for await (const ev of stream(path, payload, abort.current.signal)) {
        setTurns((prev) => {
          const next = [...prev];
          const last = { ...next[next.length - 1] };
          if (ev.type === 'token') last.content += ev.text;
          else if (ev.type === 'stats') last.stats = ev;
          else if (ev.type === 'sources') last.hits = ev.hits;
          next[next.length - 1] = last;
          return next;
        });
        if (ev.type === 'error') setError(ev.message);
      }
    } catch (e: any) {
      if (e.name !== 'AbortError') setError(`${e.message}. Check that the API is running on port 8001.`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_260px]">
      <div className="panel flex min-h-[560px] flex-col">
        <div className="scroll flex-1 space-y-5 overflow-y-auto p-5">
          {turns.length === 0 && (
            <div className="max-w-[62ch] text-sm leading-relaxed text-muted">
              <p className="text-ink">Ask the model something, then read the numbers underneath its answer.</p>
              <p className="mt-2">
                Every reply reports time to first token, decode throughput, what the KV
                cache cost, and how close that throughput came to the memory bandwidth
                ceiling of this card. Change the cache mode on the right and ask the same
                question again to see the trade.
              </p>
            </div>
          )}

          {turns.map((t, i) => (
            <div key={i} className={t.role === 'user' ? 'flex justify-end' : ''}>
              <div className={t.role === 'user'
                ? 'max-w-[80%] rounded-panel border border-line bg-raised px-3.5 py-2.5 text-sm'
                : 'max-w-[72ch] text-[15px] leading-relaxed'}>
                <p className="whitespace-pre-wrap">
                  {t.content}
                  {busy && i === turns.length - 1 && t.role === 'assistant' && (
                    <span className="caret" />
                  )}
                </p>

                {t.hits && t.hits.length > 0 && (
                  <ol className="mt-3 space-y-1.5">
                    {t.hits.map((h, n) => (
                      <li key={n} className="rounded-panel border border-line bg-raised p-2.5 text-xs text-muted">
                        <span className="num text-cold">[{n + 1}]</span>{' '}
                        <span className="text-ink">{h.source}</span>
                        <span className="num ml-2">dense {h.dense} · lexical {h.lexical}</span>
                        <p className="mt-1 line-clamp-2">{h.text}</p>
                      </li>
                    ))}
                  </ol>
                )}

                {t.stats && <StatsRow s={t.stats} />}
              </div>
            </div>
          ))}

          {error && (
            <p className="rounded-panel border border-critical/40 bg-critical/10 p-3 text-sm text-ink">
              {error}
            </p>
          )}
        </div>

        <div className="flex gap-2 border-t border-line p-3">
          <textarea
            className="field resize-none" rows={2} value={input}
            placeholder={grounded ? 'Ask about your indexed documents' : 'Ask anything'}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } }}
          />
          {busy ? (
            <button className="btn" onClick={() => abort.current?.abort()}>
              <Square size={14} /> Stop
            </button>
          ) : (
            <button className="btn btn-primary" onClick={send} disabled={!input.trim()}>
              <Send size={14} /> Send
            </button>
          )}
        </div>
      </div>

      <aside className="panel h-fit space-y-4 p-4">
        <Toggle label="Ground answers in my documents" checked={grounded} onChange={setGrounded} />
        <p className="text-xs leading-snug text-muted">
          {grounded
            ? 'Retrieves four passages, forces citations, and refuses to answer beyond them.'
            : 'The model answers from its weights alone.'}
        </p>

        <label className="block">
          <span className="text-xs text-muted">KV cache</span>
          <select className="field mt-1.5" value={kvMode}
            onChange={(e) => setKvMode(e.target.value as 'fp16' | 'int8')}>
            <option value="fp16">fp16 — baseline</option>
            <option value="int8">int8 + fp16 window</option>
          </select>
          <span className="mt-1.5 block text-xs leading-snug text-muted">{KV_HELP[kvMode]}</span>
        </label>

        <label className="block">
          <span className="flex items-baseline justify-between text-xs text-muted">
            Speculative lookahead <span className="num">{speculative || 'off'}</span>
          </span>
          <input type="range" min={0} max={16} value={speculative} className="mt-2 w-full accent-cold"
            onChange={(e) => setSpeculative(Number(e.target.value))} />
          <span className="mt-1 block text-xs leading-snug text-muted">
            Drafts n-grams copied from the prompt and verifies them in one pass. Helps most
            when the answer quotes the question.
          </span>
        </label>

        <label className="block">
          <span className="flex items-baseline justify-between text-xs text-muted">
            Reply length cap <span className="num">{maxTokens}</span>
          </span>
          <input type="range" min={64} max={1024} step={32} value={maxTokens}
            className="mt-2 w-full accent-cold"
            onChange={(e) => setMaxTokens(Number(e.target.value))} />
        </label>
      </aside>
    </div>
  );
}

export function Toggle({ label, checked, onChange }:
  { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <button role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
      className="flex w-full items-center justify-between gap-3 text-left text-sm text-ink">
      <span>{label}</span>
      <span className={`relative h-5 w-9 shrink-0 rounded-pill border transition-colors ${
        checked ? 'border-cold/60 bg-cold/30' : 'border-line bg-raised'}`}>
        <span className={`absolute top-0.5 h-3.5 w-3.5 rounded-pill transition-all ${
          checked ? 'left-[18px] bg-cold' : 'left-0.5 bg-muted'}`} />
      </span>
    </button>
  );
}

function StatsRow({ s }: { s: Json }) {
  const r = s.roofline || {};
  const cells: [string, string][] = [
    ['first token', `${s.ttft_ms} ms`],
    ['decode', `${s.decode_tps} tok/s`],
    ['ceiling', `${r.ceiling_tps} tok/s`],
    ['bandwidth used', `${r.saturation_pct}%`],
    ['KV cache', `${s.cache?.physical_mb} MB ×${s.cache?.compression}`],
    ['peak VRAM', `${s.peak_vram_mb} MB`],
  ];
  return (
    <div className="mt-3 rounded-panel border border-line bg-raised/60 p-3">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-3">
        {cells.map(([k, v]) => (
          <div key={k}>
            <dt className="text-[11px] text-muted">{k}</dt>
            <dd className="num text-sm text-ink">{v}</dd>
          </div>
        ))}
      </dl>
      {s.notes?.length > 0 && (
        <p className="mt-2 border-t border-line pt-2 text-[11px] text-muted">{s.notes.join(' · ')}</p>
      )}
    </div>
  );
}
