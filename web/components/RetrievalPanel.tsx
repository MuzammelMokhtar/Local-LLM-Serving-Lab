'use client';

import { useEffect, useRef, useState } from 'react';
import { FileUp, Search, Trash2 } from 'lucide-react';
import { del, get, post, upload, type Json } from '@/lib/api';

export default function RetrievalPanel() {
  const [stats, setStats] = useState<Json>({});
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<Json[]>([]);
  const [status, setStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const refresh = () => get('/api/rag/stats').then(setStats).catch(() => {});
  useEffect(() => { refresh(); }, []);

  async function run<T>(fn: () => Promise<T>, done: (r: T) => string) {
    setBusy(true); setStatus('');
    try { setStatus(done(await fn())); } catch (e: any) { setStatus(e.message); }
    finally { setBusy(false); refresh(); }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_1fr]">
      <aside className="panel space-y-4 p-4">
        <div>
          <h2 className="text-sm text-ink">Index</h2>
          <dl className="mt-2 space-y-1.5 text-sm">
            {[['Chunks', stats.chunks], ['Documents', stats.documents],
              ['Vector size', `${stats.index_mb ?? 0} MB`],
              ['Embeddings on', stats.embed_device]].map(([k, v]) => (
              <div key={String(k)} className="flex justify-between">
                <dt className="text-muted">{k}</dt><dd className="num text-ink">{String(v ?? '—')}</dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="space-y-2 border-t border-line pt-4">
          <input ref={fileRef} type="file" accept=".txt,.md,.pdf" className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              const form = new FormData(); form.append('file', f);
              run(() => upload('/api/rag/ingest/file', form),
                  (r: any) => `Added ${r.chunks} chunks from ${r.source}.`);
              e.target.value = '';
            }} />
          <button className="btn btn-primary w-full justify-center" disabled={busy}
            onClick={() => fileRef.current?.click()}>
            <FileUp size={14} /> Add a document
          </button>
          <button className="btn w-full justify-center" disabled={busy}
            onClick={() => run(() => post('/api/rag/ingest/corpus'),
              (r: any) => `Indexed ${Object.keys(r.added || {}).length} file(s) from data/corpus.`)}>
            Index the sample corpus
          </button>
          <button className="btn w-full justify-center" disabled={busy || !stats.chunks}
            onClick={() => run(() => del('/api/rag/index'), () => 'Index cleared.')}>
            <Trash2 size={14} /> Clear the index
          </button>
          {status && <p className="text-xs leading-snug text-muted">{status}</p>}
        </div>

        <p className="border-t border-line pt-4 text-xs leading-relaxed text-muted">
          Dense search finds paraphrase, BM25 finds exact terms. Results are merged with
          reciprocal rank fusion, which needs no score calibration between the two.
        </p>
      </aside>

      <section className="panel flex min-h-[560px] flex-col">
        <div className="flex gap-2 border-b border-line p-3">
          <input className="field" value={query} placeholder="Search the indexed passages"
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && run(
              () => post('/api/rag/query', { query, top_k: 6 }),
              (r: any) => { setHits(r.hits); return `${r.hits.length} passages.`; })} />
          <button className="btn btn-primary" disabled={busy || !query.trim()}
            onClick={() => run(() => post('/api/rag/query', { query, top_k: 6 }),
              (r: any) => { setHits(r.hits); return `${r.hits.length} passages.`; })}>
            <Search size={14} /> Search
          </button>
        </div>

        <div className="scroll flex-1 space-y-3 overflow-y-auto p-4">
          {hits.length === 0 && (
            <p className="max-w-[60ch] text-sm leading-relaxed text-muted">
              Nothing searched yet. Index the sample corpus, then try
              “why is decoding memory bound” and compare the dense and lexical
              scores each passage earned.
            </p>
          )}
          {hits.map((h, i) => (
            <article key={i} className="rounded-panel border border-line bg-raised p-3.5">
              <header className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <span className="num text-cold">[{i + 1}]</span>
                <span className="text-sm text-ink">{h.source}</span>
                <span className="num ml-auto text-xs text-muted">
                  fused {h.score} · dense {h.dense} · lexical {h.lexical}
                </span>
              </header>
              <p className="mt-2 max-w-[78ch] text-sm leading-relaxed text-muted">{h.text}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
