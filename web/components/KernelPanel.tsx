'use client';

import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Cpu, ShieldCheck } from 'lucide-react';
import { get, post, runJob, thermal, type Json } from '@/lib/api';

const AXIS = { fill: '#8A90A3', fontSize: 11 };
const TIP = { background: '#1D212C', border: '1px solid #252936', borderRadius: 10, fontSize: 12 };

export default function KernelPanel() {
  const [status, setStatus] = useState<Json | null>(null);
  const [checks, setChecks] = useState<Json | null>(null);
  const [bench, setBench] = useState<Json | null>(null);
  const [evals, setEvals] = useState<Json | null>(null);
  const [precisions, setPrecisions] = useState<string[]>(['fp16', 'int4']);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  useEffect(() => { get('/api/arch/kernels/status').then(setStatus).catch(() => {}); }, []);

  async function go(kind: string, fn: () => Promise<any>, set: (v: any) => void) {
    setBusy(kind); setError('');
    try { set(await fn()); } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const backend = status?.active_backend;
  const canBuild = status && !status.cuda_extension && status.toolchain?.nvcc && status.toolchain?.cl !== false;
  const results = bench?.results || [];

  return (
    <div className="space-y-4">
      <section className="panel p-4">
        <h2 className="flex items-center gap-2 text-sm text-ink"><Cpu size={14} /> Custom kernels</h2>
        <p className="mt-1 max-w-[76ch] text-sm leading-relaxed text-muted">
          Three CUDA kernels are compiled at first use: a fused RMSNorm, an int8 KV
          dequantiser, and MoE top-k routing with its histogram in one pass. If the CUDA
          Toolkit or a host compiler is missing, the dispatcher falls back to the PyTorch
          reference and says why. Nothing in the project fails because a kernel would not build.
        </p>

        <div className="mt-3 grid gap-px overflow-hidden rounded-panel border border-line bg-line sm:grid-cols-3">
          {[['CUDA extension', status?.cuda_extension, status?.cuda_reason],
            ['Triton', status?.triton, status?.triton_reason],
            ['Answering now', backend, status?.device]].map(([label, ok, why]) => (
            <div key={String(label)} className="bg-panel p-3">
              <p className="text-[11px] text-muted">{String(label)}</p>
              <p className="mt-1 flex items-center gap-2 text-sm text-ink">
                <span className="h-1.5 w-1.5 rounded-pill"
                  style={{ background: ok === true || ok === 'cuda' ? '#4D8DFF'
                    : ok === 'triton' ? '#B36BE0' : '#FF9A3C' }} />
                {typeof ok === 'boolean' ? (ok ? 'built' : 'not available') : String(ok ?? '—')}
              </p>
              <p className="mt-1 break-words text-[11px] leading-snug text-muted">{String(why ?? '')}</p>
            </div>
          ))}
        </div>

        <div className="mt-3 flex flex-wrap gap-2">
          {canBuild && (
            <button className="btn btn-primary" disabled={!!busy}
              onClick={() => go('build', () => runJob('/api/arch/kernels/build'), setStatus)}>
              {busy === 'build' ? 'Compiling, 1 to 3 minutes' : 'Build the CUDA kernels'}
            </button>
          )}
          <button className="btn btn-primary" disabled={!!busy}
            onClick={() => go('verify', () => runJob('/api/arch/kernels/verify'), setChecks)}>
            <ShieldCheck size={14} /> {busy === 'verify' ? 'Checking' : 'Check against the reference'}
          </button>
          <button className="btn" disabled={!!busy}
            onClick={() => go('bench', () => runJob('/api/arch/kernels/benchmark'), setBench)}>
            {busy === 'bench' ? 'Timing' : 'Time the backends'}
          </button>
          <button className="btn" disabled={!!busy}
            onClick={() => go('router', () => post('/api/arch/kernels/router', {}),
              (r) => setChecks({ ...(checks || {}), router: r }))}>
            Route 4096 tokens
          </button>
        </div>

        {checks?.checks && (
          <table className="mt-4 w-full text-sm">
            <thead><tr className="border-b border-line text-left text-xs text-muted">
              {['kernel', 'largest disagreement', 'verdict'].map((h) =>
                <th key={h} className="py-2 pr-4 font-normal">{h}</th>)}
            </tr></thead>
            <tbody className="num">
              {checks.checks.map((c: Json) => (
                <tr key={c.op} className="border-b border-line/60">
                  <td className="py-2 pr-4 text-ink">{c.op}</td>
                  <td className="py-2 pr-4">{c.max_abs_error}</td>
                  <td className="py-2 pr-4" style={{ color: c.passes ? '#4D8DFF' : '#FF5765' }}>
                    {c.passes ? 'matches the reference' : 'disagrees'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}

        {checks?.router && (
          <p className="num mt-3 text-xs text-muted">
            router backend {checks.router.backend} · expert histogram [{checks.router.counts.join(', ')}]
          </p>
        )}

        {results.length > 0 && (
          <div className="mt-4 h-56">
            <ResponsiveContainer>
              <BarChart data={results} layout="vertical" margin={{ left: 40 }}>
                <CartesianGrid stroke="#252936" horizontal={false} />
                <XAxis type="number" tick={AXIS} tickLine={false} axisLine={{ stroke: '#252936' }}
                  label={{ value: 'effective GB/s', position: 'insideBottom', offset: -2, ...AXIS }} />
                <YAxis type="category" dataKey="backend" tick={AXIS} tickLine={false} axisLine={false} width={120} />
                <Tooltip cursor={{ fill: 'rgba(255,255,255,0.03)' }} contentStyle={TIP} />
                <Bar dataKey="effective_gbps" radius={[0, 3, 3, 0]}>
                  {results.map((r: Json, i: number) => <Cell key={i} fill={thermal(i * 35)} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
        {results.length > 0 && (
          <p className="num mt-1 text-xs text-muted">
            {results.map((r: Json) => `${r.backend} ${r.ms} ms (${r.speedup}×)`).join(' · ')}
          </p>
        )}
      </section>

      <section className="panel p-4">
        <h2 className="text-sm text-ink">Does quantisation still answer correctly?</h2>
        <p className="mt-1 max-w-[76ch] text-sm leading-relaxed text-muted">
          Fourteen fixed tasks — facts, arithmetic, domain questions, instruction
          following, and two prompts that should be refused — run at each precision,
          next to held-out perplexity. A speed win that quietly drops accuracy or erodes
          a refusal is not a win, and this is the table that catches it.
        </p>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          {['fp16', 'int8', 'int4'].map((p) => (
            <button key={p} className={`btn ${precisions.includes(p) ? 'btn-primary' : ''}`}
              onClick={() => setPrecisions((s) =>
                s.includes(p) ? s.filter((x) => x !== p) : [...s, p])}>
              {p}
            </button>
          ))}
          <button className="btn" disabled={!!busy || precisions.length === 0}
            onClick={() => go('evals', () => runJob('/api/arch/evals/run', { precisions }), setEvals)}>
            {busy === 'evals' ? 'Running the suite' : 'Run the suite'}
          </button>
          <span className="text-xs text-muted">reloads the model at each precision, a few minutes</span>
        </div>

        {evals?.results && (
          <div className="scroll mt-4 overflow-x-auto">
            <table className="w-full min-w-[720px] text-sm">
              <thead><tr className="border-b border-line text-left text-xs text-muted">
                {['precision', 'accuracy', 'vs fp16', 'refusals held', 'perplexity', 'weights', 'memory saved']
                  .map((h) => <th key={h} className="py-2 pr-4 font-normal">{h}</th>)}
              </tr></thead>
              <tbody className="num">
                {evals.results.map((r: Json) => r.error ? (
                  <tr key={r.precision} className="border-b border-line/60">
                    <td className="py-2 pr-4 text-ink">{r.precision}</td>
                    <td className="py-2 pr-4 text-critical" colSpan={6}>{r.error}</td>
                  </tr>
                ) : (
                  <tr key={r.precision} className="border-b border-line/60">
                    <td className="py-2 pr-4 text-ink">{r.precision}</td>
                    <td className="py-2 pr-4 text-ink">{(r.accuracy * 100).toFixed(0)}%</td>
                    <td className="py-2 pr-4" style={{
                      color: r.accuracy_delta === undefined ? '#8A90A3'
                        : r.accuracy_delta < -0.1 ? '#FF5765' : r.accuracy_delta < 0 ? '#FF9A3C' : '#4D8DFF' }}>
                      {r.accuracy_delta === undefined ? 'baseline'
                        : `${r.accuracy_delta > 0 ? '+' : ''}${(r.accuracy_delta * 100).toFixed(0)} pts`}
                    </td>
                    <td className="py-2 pr-4">{((r.by_type?.refusal ?? 0) * 100).toFixed(0)}%</td>
                    <td className="py-2 pr-4">{r.perplexity}</td>
                    <td className="py-2 pr-4">{r.weight_mb} MB</td>
                    <td className="py-2 pr-4">{r.memory_saved_pct ?? 0}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {error && <p className="mt-3 text-sm text-critical">{error}</p>}
      </section>
    </div>
  );
}
