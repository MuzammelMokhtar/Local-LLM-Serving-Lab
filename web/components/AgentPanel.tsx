'use client';

import { useEffect, useState } from 'react';
import { Play, Wrench } from 'lucide-react';
import { get, stream, type Json } from '@/lib/api';

const SUGGESTIONS = [
  'How much VRAM is free right now, and how many tokens of KV cache would fit in it?',
  'Work out 2048 * 12288 / 1048576 and tell me what that number means.',
  'Search my documents for what breaks first when context grows, then summarise it.',
];

const TONE: Record<string, string> = {
  thought: 'border-line',
  action: 'border-cold/50',
  observation: 'border-warm/40',
  final: 'border-hot/50',
};

export default function AgentPanel() {
  const [tools, setTools] = useState<Json[]>([]);
  const [question, setQuestion] = useState(SUGGESTIONS[0]);
  const [events, setEvents] = useState<Json[]>([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => { get('/api/agent/tools').then((d) => setTools(d.tools)).catch(() => {}); }, []);

  async function run() {
    setBusy(true); setEvents([]);
    try {
      for await (const ev of stream('/api/agent/stream', { question, max_steps: 5 })) {
        if (ev.type !== 'done') setEvents((p) => [...p, ev]);
      }
    } catch (e: any) {
      setEvents((p) => [...p, { type: 'error', text: e.message }]);
    } finally { setBusy(false); }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_280px]">
      <section className="panel flex min-h-[560px] flex-col">
        <div className="flex gap-2 border-b border-line p-3">
          <input className="field" value={question} onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && run()} placeholder="Give the agent a task" />
          <button className="btn btn-primary" onClick={run} disabled={busy || !question.trim()}>
            <Play size={14} /> {busy ? 'Working' : 'Run'}
          </button>
        </div>

        <ol className="scroll flex-1 space-y-2 overflow-y-auto p-4">
          {events.length === 0 && !busy && (
            <li className="max-w-[62ch] text-sm leading-relaxed text-muted">
              The agent plans one JSON step at a time, calls a tool, reads the result and
              decides again. A 0.5B model can only hold a short schema in working memory,
              so the loop repairs malformed JSON instead of failing the turn.
              <ul className="mt-3 space-y-1.5">
                {SUGGESTIONS.map((s) => (
                  <li key={s}>
                    <button className="text-left text-cold hover:underline" onClick={() => setQuestion(s)}>
                      {s}
                    </button>
                  </li>
                ))}
              </ul>
            </li>
          )}

          {events.map((ev, i) => (
            <li key={i} className={`rounded-panel border-l-2 bg-raised p-3 ${TONE[ev.type] || 'border-critical/60'}`}>
              <div className="flex items-baseline gap-2">
                <span className="num text-[11px] text-muted">step {ev.step ?? '—'}</span>
                <span className="text-xs text-ink">
                  {ev.type === 'action' ? `calls ${ev.tool}`
                    : ev.type === 'observation' ? `${ev.tool} returned`
                    : ev.type}
                </span>
              </div>
              <p className="mt-1.5 max-w-[76ch] whitespace-pre-wrap text-sm leading-relaxed text-muted">
                {ev.text || JSON.stringify(ev.input)}
              </p>
            </li>
          ))}
          {busy && <li className="text-sm text-muted">Thinking<span className="caret" /></li>}
        </ol>
      </section>

      <aside className="panel h-fit p-4">
        <h2 className="flex items-center gap-2 text-sm text-ink"><Wrench size={14} /> Tools it can reach</h2>
        <ul className="mt-3 space-y-3">
          {tools.map((t) => (
            <li key={t.name}>
              <p className="num text-sm text-ink">{t.name}</p>
              <p className="text-xs leading-snug text-muted">{t.description}</p>
            </li>
          ))}
        </ul>
        <p className="mt-4 border-t border-line pt-3 text-xs leading-relaxed text-muted">
          The calculator parses to an AST and walks it, so arithmetic works and
          anything that could reach the interpreter raises instead.
        </p>
      </aside>
    </div>
  );
}
