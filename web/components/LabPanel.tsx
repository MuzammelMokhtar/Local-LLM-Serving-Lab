'use client';

import { useEffect, useRef, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Gauge, Layers, Play } from 'lucide-react';
import { get, post, thermal, type Json } from '@/lib/api';

export default function LabPanel({ model }: { model: Json }) {
  const [catalog, setCatalog] = useState<Json>({ models: [], precisions: [], adapters: [] });
  const [modelId, setModelId] = useState('');
  const [precision, setPrecision] = useState('fp16');
  const [job, setJob] = useState<Json | null>(null);
  const [busy, setBusy] = useState('');
  const [note, setNote] = useState('');
  const poll = useRef<any>(null);

  useEffect(() => {
    get('/api/lab/model/catalog').then((c) => {
      setCatalog(c);
      setModelId((m) => m || model.model_id || c.models[0]);
    }).catch(() => {});
    return () => clearInterval(poll.current);
  }, [model.model_id]);

  async function act(label: string, fn: () => Promise<any>, msg: (r: any) => string) {
    setBusy(label); setNote('');
    try { setNote(msg(await fn())); } catch (e: any) { setNote(e.message); }
    finally { setBusy(''); }
  }

  async function runBenchmark() {
    setNote(''); setJob(null); setBusy('bench');
    try {
      const started = await post('/api/lab/benchmark', { model_id: modelId, max_new_tokens: 96 });
      poll.current = setInterval(async () => {
        const j = await get(`/api/lab/benchmark/${started.job_id}`);
        setJob(j);
        if (j.status === 'done') { clearInterval(poll.current); setBusy(''); }
      }, 1200);
    } catch (e: any) { setNote(e.message); setBusy(''); }
  }

  const rows = (job?.rows || []).filter((r: Json) => !r.error);
  const failed = (job?.rows || []).filter((r: Json) => r.error);

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_1fr]">
      <aside className="panel h-fit space-y-4 p-4">
        <h2 className="flex items-center gap-2 text-sm text-ink"><Layers size={14} /> Loaded model</h2>
        <dl className="space-y-1.5 text-sm">
          {[['Weights', model.model_id?.split('/').pop()],
            ['Precision', model.precision],
            ['Parameters', model.params ? `${(model.params / 1e6).toFixed(0)} M` : '—'],
            ['Weight bytes', model.weight_bytes ? `${(model.weight_bytes / 2 ** 20).toFixed(0)} MB` : '—'],
            ['KV per token', model.kv_bytes_per_token ? `${(model.kv_bytes_per_token / 1024).toFixed(1)} KB` : '—'],
            ['Load time', model.load_weights_s ? `${model.load_weights_s} s` : '—'],
            ['Adapter', model.adapter || 'none']].map(([k, v]) => (
            <div key={String(k)} className="flex justify-between gap-3">
              <dt className="shrink-0 text-muted">{k}</dt>
              <dd className="num truncate text-right text-ink">{String(v ?? '—')}</dd>
            </div>
          ))}
        </dl>

        <div className="space-y-2 border-t border-line pt-4">
          <select className="field" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            {(catalog.models || []).map((m: string) => (
              <option key={m} value={m}>{m.split('/').pop()}</option>
            ))}
          </select>
          <select className="field" value={precision} onChange={(e) => setPrecision(e.target.value)}>
            {(catalog.precisions || []).map((p: string) => (
              <option key={p} value={p}>{p === 'int4' ? 'int4 — NF4, smallest' : p === 'int8' ? 'int8' : 'fp16 — baseline'}</option>
            ))}
          </select>
          <button className="btn btn-primary w-full justify-center" disabled={!!busy}
            onClick={() => act('load', () => post('/api/lab/model/load', { model_id: modelId, precision }),
              (r) => `Loaded ${r.model_id?.split('/').pop()} at ${r.precision} in ${r.load_weights_s}s.`)}>
            {busy === 'load' ? 'Loading' : 'Load these weights'}
          </button>
          <button className="btn w-full justify-center" disabled={!!busy}
            onClick={() => act('unload', () => post('/api/lab/model/unload'), () => 'VRAM released.')}>
            Release VRAM
          </button>
        </div>

        {(catalog.adapters?.length > 0 || model.adapter) && (
          <div className="space-y-2 border-t border-line pt-4">
            <p className="text-xs text-muted">LoRA adapters found in data/adapters</p>
            {(catalog.adapters || []).map((a: string) => (
              <button key={a} className="btn w-full justify-center" disabled={!!busy}
                onClick={() => act('adapter', () => post('/api/lab/adapter', { name: a }),
                  () => `Attached ${a} without reloading the base model.`)}>
                Attach {a}
              </button>
            ))}
            {model.adapter && (
              <button className="btn w-full justify-center" disabled={!!busy}
                onClick={() => act('adapter', () => post('/api/lab/adapter', {}), () => 'Back to the base model.')}>
                Detach
              </button>
            )}
          </div>
        )}
        {note && <p className="text-xs leading-snug text-muted">{note}</p>}
      </aside>

      <section className="panel flex min-h-[560px] flex-col">
        <div className="flex items-center justify-between gap-3 border-b border-line p-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm text-ink"><Gauge size={14} /> Configuration sweep</h2>
            <p className="mt-0.5 text-xs text-muted">
              Same prompt, four serving configurations, measured end to end.
            </p>
          </div>
          <button className="btn btn-primary shrink-0" onClick={runBenchmark} disabled={!!busy}>
            <Play size={14} /> {busy === 'bench' ? `${job?.progress?.done ?? 0}/${job?.progress?.total ?? 4}` : 'Run the sweep'}
          </button>
        </div>

        <div className="scroll flex-1 overflow-y-auto p-4">
          {!job && (
            <p className="max-w-[62ch] text-sm leading-relaxed text-muted">
              The sweep reloads the model at each precision, so it takes a minute or two and
              briefly spikes VRAM. It reports decode throughput against the bandwidth ceiling
              for this card, which is the number that says whether tuning has headroom left.
            </p>
          )}

          {rows.length > 0 && (
            <>
              <div className="h-64 w-full">
                <ResponsiveContainer>
                  <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
                    <CartesianGrid stroke="#252936" vertical={false} />
                    <XAxis dataKey="label" tick={{ fill: '#8A90A3', fontSize: 11 }} tickLine={false} axisLine={{ stroke: '#252936' }} />
                    <YAxis tick={{ fill: '#8A90A3', fontSize: 11 }} tickLine={false} axisLine={false}
                      label={{ value: 'tokens/s', angle: -90, position: 'insideLeft', fill: '#8A90A3', fontSize: 11 }} />
                    <Tooltip cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                      contentStyle={{ background: '#1D212C', border: '1px solid #252936', borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="decode_tps" name="decode tok/s" radius={[3, 3, 0, 0]}>
                      {rows.map((r: Json, i: number) => (
                        <Cell key={i} fill={thermal(r.saturation_pct)} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="scroll mt-4 overflow-x-auto">
                <table className="w-full min-w-[720px] text-sm">
                  <thead>
                    <tr className="border-b border-line text-left text-xs text-muted">
                      {['configuration', 'first token', 'decode', 'bandwidth used', 'weights', 'KV cache', 'peak VRAM']
                        .map((h) => <th key={h} className="py-2 pr-4 font-normal">{h}</th>)}
                    </tr>
                  </thead>
                  <tbody className="num">
                    {rows.map((r: Json, i: number) => (
                      <tr key={i} className="border-b border-line/60">
                        <td className="py-2 pr-4 text-ink">{r.label}</td>
                        <td className="py-2 pr-4">{r.ttft_ms} ms</td>
                        <td className="py-2 pr-4 text-ink">{r.decode_tps}</td>
                        <td className="py-2 pr-4" style={{ color: thermal(r.saturation_pct) }}>
                          {r.saturation_pct}%
                        </td>
                        <td className="py-2 pr-4">{r.weight_mb} MB</td>
                        <td className="py-2 pr-4">{r.cache?.physical_mb} MB ×{r.cache?.compression}</td>
                        <td className="py-2 pr-4">{r.peak_vram_mb} MB</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {failed.map((r: Json, i: number) => (
            <p key={i} className="mt-3 rounded-panel border border-critical/40 bg-critical/10 p-3 text-sm">
              {r.label} did not run: {r.error}
            </p>
          ))}
        </div>
      </section>
    </div>
  );
}
