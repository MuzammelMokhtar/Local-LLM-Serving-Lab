'use client';

import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart,
         ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Boxes, Grid3x3, Timer } from 'lucide-react';
import { get, post, runJob, thermal, type Json } from '@/lib/api';

const SUB = [
  { id: 'moe', label: 'Mixture of experts', icon: Boxes },
  { id: 'sparse', label: 'Sparse attention', icon: Grid3x3 },
  { id: 'dynamic', label: 'Dynamic compute', icon: Timer },
] as const;

const AXIS = { fill: '#8A90A3', fontSize: 11 };
const TIP = { background: '#1D212C', border: '1px solid #252936', borderRadius: 10, fontSize: 12 };

export default function ArchPanel() {
  const [sub, setSub] = useState<(typeof SUB)[number]['id']>('moe');
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {SUB.map(({ id, label, icon: Icon }) => (
          <button key={id} onClick={() => setSub(id)}
            className={`btn ${sub === id ? 'btn-primary' : ''}`}>
            <Icon size={14} /> {label}
          </button>
        ))}
      </div>
      {sub === 'moe' && <MoE />}
      {sub === 'sparse' && <Sparse />}
      {sub === 'dynamic' && <Dynamic />}
    </div>
  );
}

/* ------------------------------------------------------------------ MoE */
function MoE() {
  const [cfg, setCfg] = useState({ n_experts: 8, top_k: 2, resident: 0, batch: 8, seq_len: 128 });
  const [data, setData] = useState<Json | null>(null);
  const [sample, setSample] = useState<Json | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  async function route() {
    setBusy('route'); setError(''); setSample(null);
    try { setData(await post('/api/arch/moe/route', cfg)); }
    catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }
  async function generate() {
    setBusy('sample'); setError('');
    try { setSample(await post('/api/arch/moe/sample', {})); }
    catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const layers = data?.routing || [];
  const p = data?.params;

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_1fr]">
      <aside className="panel h-fit space-y-4 p-4">
        <p className="max-w-[40ch] text-xs leading-relaxed text-muted">
          Eight experts, two consulted per token. Watch the share each expert wins:
          without the balancing loss a few of them take everything and the rest never
          learn. Set resident below the expert count to stream the cold ones over PCIe
          from pinned host memory, which is how a large mixture fits on a small card.
        </p>
        {([['n_experts', 'Experts', 2, 16, 1],
           ['top_k', 'Consulted per token', 1, 4, 1],
           ['resident', 'Experts kept on the GPU', 0, 16, 1],
           ['batch', 'Batch', 1, 24, 1]] as const).map(([key, label, min, max, step]) => (
          <label key={key} className="block">
            <span className="flex items-baseline justify-between text-xs text-muted">
              {label}
              <span className="num">{key === 'resident' && !cfg.resident ? 'all' : (cfg as any)[key]}</span>
            </span>
            <input type="range" min={min} max={max} step={step} value={(cfg as any)[key]}
              className="mt-2 w-full accent-cold"
              onChange={(e) => setCfg({ ...cfg, [key]: Number(e.target.value) })} />
          </label>
        ))}
        <button className="btn btn-primary w-full justify-center" onClick={route} disabled={!!busy}>
          {busy === 'route' ? 'Routing' : 'Route a batch'}
        </button>
        <button className="btn w-full justify-center" onClick={generate}
          disabled={!!busy || !data}>
          {busy === 'sample' ? 'Generating' : 'Generate, full depth vs early exit'}
        </button>
        {error && <p className="text-xs text-critical">{error}</p>}
      </aside>

      <section className="panel min-h-[540px] p-4">
        {!data && (
          <p className="max-w-[62ch] text-sm leading-relaxed text-muted">
            Nothing routed yet. If you have trained the model
            (<span className="num">python -m app.architectures.train_moe</span>) the
            checkpoint is picked up automatically and the histogram will be close to
            flat. Untrained, the router is random and the histogram shows what collapse
            looks like.
          </p>
        )}

        {p && (
          <dl className="grid grid-cols-2 gap-4 border-b border-line pb-4 sm:grid-cols-4">
            {[['Total parameters', `${(p.total_params / 1e6).toFixed(2)} M`],
              ['Active per token', `${(p.active_fraction * 100).toFixed(0)}%`],
              ['Checkpoint', data.trained_checkpoint ? 'trained' : 'random init'],
              ['Experts on GPU', cfg.resident || 'all']].map(([k, v]) => (
              <div key={k}><dt className="text-[11px] text-muted">{k}</dt>
                <dd className="num text-lg text-ink">{v}</dd></div>
            ))}
          </dl>
        )}

        {layers.map((layer: Json) => (
          <div key={layer.layer} className="mt-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-sm text-ink">Layer {layer.layer}</h3>
              <span className="num text-xs" style={{ color: thermal((layer.imbalance - 1) * 60) }}>
                imbalance {layer.imbalance} · 1.0 is perfectly even
              </span>
            </div>
            <div className="h-36">
              <ResponsiveContainer>
                <BarChart data={layer.counts.map((c: number, i: number) => ({ expert: `e${i}`, tokens: c }))}>
                  <CartesianGrid stroke="#252936" vertical={false} />
                  <XAxis dataKey="expert" tick={AXIS} tickLine={false} axisLine={{ stroke: '#252936' }} />
                  <YAxis tick={AXIS} tickLine={false} axisLine={false} />
                  <Tooltip cursor={{ fill: 'rgba(255,255,255,0.03)' }} contentStyle={TIP} />
                  <Bar dataKey="tokens" radius={[3, 3, 0, 0]}>
                    {layer.counts.map((c: number, i: number) => {
                      const even = layer.tokens * 2 / layer.counts.length;
                      return <Cell key={i} fill={thermal(Math.min(c / (even || 1) * 50, 100))} />;
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            {layer.offload?.mb_moved > 0 && (
              <p className="num mt-1 text-xs text-muted">
                PCIe: {layer.offload.mb_moved} MB moved in {layer.offload.transfer_s}s
                ({layer.offload.pcie_gbps} GB/s) · cache hit rate {layer.offload.hit_rate}
              </p>
            )}
          </div>
        ))}

        {sample && (
          <div className="mt-5 grid gap-3 border-t border-line pt-4 sm:grid-cols-2">
            <div>
              <p className="text-xs text-muted">Every layer, every token</p>
              <pre className="mt-1 whitespace-pre-wrap break-words rounded-panel border border-line bg-raised p-3 font-mono text-xs">{sample.full_depth}</pre>
            </div>
            <div>
              <p className="text-xs text-muted">
                Early exit · mean depth {sample.early_exit.mean_depth}/{sample.early_exit.max_depth},
                {' '}{sample.early_exit.compute_saved_pct}% of layer work skipped
              </p>
              <pre className="mt-1 whitespace-pre-wrap break-words rounded-panel border border-line bg-raised p-3 font-mono text-xs">{sample.early_exit.text}</pre>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

/* --------------------------------------------------------------- Sparse */
const PATTERNS = ['dense', 'sliding', 'sliding_global', 'dilated', 'bigbird'];

function Sparse() {
  const [kind, setKind] = useState('sliding_global');
  const [grid, setGrid] = useState<Json | null>(null);
  const [rows, setRows] = useState<Json[]>([]);
  const [fid, setFid] = useState<Json | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  async function loadPattern(k: string) {
    setKind(k);
    try { setGrid(await get(`/api/arch/sparse/pattern?kind=${k}&seq_len=256&window=48&n_global=6&size=48`)); }
    catch (e: any) { setError(e.message); }
  }
  async function sweep() {
    setBusy('sweep'); setError('');
    try {
      setRows(await runJob<Json[]>('/api/arch/sparse/sweep', { seq_lens: [512, 1024, 2048, 4096], window: 128 }));
      setFid(await get('/api/arch/sparse/fidelity?seq_len=512&window=128'));
    } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  const chart = rows.filter((r) => r.banded_ms).map((r) => ({
    seq: r.seq_len, dense: r.dense_ms ?? null, banded: r.banded_ms,
  }));

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      <aside className="panel h-fit space-y-4 p-4">
        <p className="max-w-[40ch] text-xs leading-relaxed text-muted">
          A mask alone saves nothing: the T×T mask is the memory you were avoiding.
          The banded path walks query blocks and reads only the key blocks inside the
          window plus the global prefix, so it never allocates anything of size T×T.
        </p>
        <select className="field" value={kind} onChange={(e) => loadPattern(e.target.value)}>
          {PATTERNS.map((p) => <option key={p} value={p}>{p.replace('_', ' + ')}</option>)}
        </select>
        {grid && (
          <>
            <svg viewBox="0 0 48 48" className="w-full rounded-panel border border-line bg-raised"
              role="img" aria-label={`${kind} attention pattern`}>
              {grid.grid.map((row: number[], y: number) =>
                row.map((v: number, x: number) => v > 0 ? (
                  <rect key={`${x}-${y}`} x={x} y={y} width={1} height={1}
                    fill="#4D8DFF" opacity={Math.min(0.12 + v / 60, 1)} />
                ) : null))}
            </svg>
            <p className="num text-xs text-muted">
              queries down, keys across · {(grid.density * 100).toFixed(1)}% of pairs computed
            </p>
          </>
        )}
        <button className="btn btn-primary w-full justify-center" onClick={sweep} disabled={!!busy}>
          {busy ? 'Measuring' : 'Measure dense vs banded'}
        </button>
        {error && <p className="text-xs text-critical">{error}</p>}
      </aside>

      <section className="panel min-h-[540px] p-4">
        {rows.length === 0 && (
          <p className="max-w-[62ch] text-sm leading-relaxed text-muted">
            The sweep grows context from 512 to 4096 tokens and times both paths. Dense
            time rises quadratically; banded time rises linearly. On a 4 GB card the
            dense row eventually reports out of memory, which is the clearest version of
            the result.
          </p>
        )}
        {chart.length > 0 && (
          <>
            <div className="h-64">
              <ResponsiveContainer>
                <LineChart data={chart}>
                  <CartesianGrid stroke="#252936" vertical={false} />
                  <XAxis dataKey="seq" tick={AXIS} tickLine={false} axisLine={{ stroke: '#252936' }} />
                  <YAxis tick={AXIS} tickLine={false} axisLine={false}
                    label={{ value: 'ms', angle: -90, position: 'insideLeft', ...AXIS }} />
                  <Tooltip contentStyle={TIP} />
                  <Legend wrapperStyle={{ fontSize: 11, color: '#8A90A3' }} />
                  <Line type="monotone" dataKey="dense" stroke="#FF9A3C" strokeWidth={2} dot={{ r: 3 }} />
                  <Line type="monotone" dataKey="banded" stroke="#4D8DFF" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="scroll mt-4 overflow-x-auto">
              <table className="w-full min-w-[640px] text-sm">
                <thead><tr className="border-b border-line text-left text-xs text-muted">
                  {['context', 'dense', 'banded', 'speedup', 'dense peak', 'banded peak', 'pairs computed']
                    .map((h) => <th key={h} className="py-2 pr-4 font-normal">{h}</th>)}
                </tr></thead>
                <tbody className="num">
                  {rows.map((r, i) => (
                    <tr key={i} className="border-b border-line/60">
                      <td className="py-2 pr-4 text-ink">{r.seq_len}</td>
                      <td className="py-2 pr-4">{r.dense_ms ? `${r.dense_ms} ms` : r.dense_note || '—'}</td>
                      <td className="py-2 pr-4 text-ink">{r.banded_ms} ms</td>
                      <td className="py-2 pr-4" style={{ color: r.speedup > 1 ? '#4D8DFF' : '#8A90A3' }}>
                        {r.speedup ? `${r.speedup}×` : '—'}
                      </td>
                      <td className="py-2 pr-4">{r.dense_peak_mb ?? '—'} MB</td>
                      <td className="py-2 pr-4">{r.banded_peak_mb} MB</td>
                      <td className="py-2 pr-4">{(r.density * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {fid && (
              <p className="mt-4 rounded-panel border border-line bg-raised p-3 text-sm leading-relaxed text-muted">
                Cost of the approximation at 512 tokens with a 128 window: cosine
                similarity <span className="num text-ink">{fid.cosine_similarity}</span>,
                mean absolute error <span className="num text-ink">{fid.mean_abs_error}</span>.
                A speed number without this one next to it is not a result.
              </p>
            )}
          </>
        )}
      </section>
    </div>
  );
}

/* -------------------------------------------------------------- Dynamic */
function Dynamic() {
  const [prompt, setPrompt] = useState('Explain in one sentence why decoding is memory bound.');
  const [profile, setProfile] = useState<Json | null>(null);
  const [adaptive, setAdaptive] = useState<Json | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  async function go(kind: 'confidence' | 'adaptive') {
    setBusy(kind); setError('');
    try {
      const r = await runJob(`/api/arch/dynamic/${kind}`,
        kind === 'confidence' ? { prompt } : { prompt, max_new_tokens: 192 });
      kind === 'confidence' ? setProfile(r) : setAdaptive(r);
    } catch (e: any) { setError(e.message); } finally { setBusy(''); }
  }

  return (
    <div className="space-y-4">
      <div className="panel p-4">
        <p className="max-w-[72ch] text-sm leading-relaxed text-muted">
          A logit lens pushes every layer&apos;s hidden state through the final norm and
          output head, so you can see the depth at which each prediction stops changing.
          Layers after that point are computation the answer did not need, and they are
          the budget early exit spends.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          <input className="field flex-1" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          <button className="btn btn-primary" onClick={() => go('confidence')} disabled={!!busy}>
            {busy === 'confidence' ? 'Profiling' : 'Profile the layers'}
          </button>
          <button className="btn" onClick={() => go('adaptive')} disabled={!!busy}>
            {busy === 'adaptive' ? 'Generating' : 'Generate with an adaptive budget'}
          </button>
        </div>
        {error && <p className="mt-2 text-xs text-critical">{error}</p>}
      </div>

      {profile && (
        <div className="panel p-4">
          <div className="flex flex-wrap gap-6 border-b border-line pb-3">
            {[['Layers', profile.n_layers], ['Settles at layer', profile.settles_at],
              ['Depth that changed nothing', `${profile.compute_saved_pct}%`],
              ['Forward pass', `${profile.forward_ms} ms`]].map(([k, v]) => (
              <div key={String(k)}><p className="text-[11px] text-muted">{k}</p>
                <p className="num text-lg text-ink">{String(v)}</p></div>
            ))}
          </div>
          <div className="mt-4 h-64">
            <ResponsiveContainer>
              <LineChart data={profile.layers}>
                <CartesianGrid stroke="#252936" vertical={false} />
                <XAxis dataKey="layer" tick={AXIS} tickLine={false} axisLine={{ stroke: '#252936' }} />
                <YAxis tick={AXIS} tickLine={false} axisLine={false} domain={[0, 1]} />
                <Tooltip contentStyle={TIP} />
                <Legend wrapperStyle={{ fontSize: 11, color: '#8A90A3' }} />
                <Line type="monotone" dataKey="agreement" name="agrees with the final answer"
                  stroke="#4D8DFF" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="confidence" name="top-1 probability"
                  stroke="#B36BE0" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {adaptive && (
        <div className="panel p-4">
          <div className="flex flex-wrap gap-6 border-b border-line pb-3">
            {[['Tokens used', `${adaptive.tokens_used} of ${adaptive.budget}`],
              ['Budget unspent', `${adaptive.saved_pct}%`],
              ['Wall time', `${adaptive.seconds}s`]].map(([k, v]) => (
              <div key={String(k)}><p className="text-[11px] text-muted">{k}</p>
                <p className="num text-lg text-ink">{v}</p></div>
            ))}
          </div>
          <p className="mt-3 max-w-[72ch] text-sm leading-relaxed">{adaptive.text}</p>
          <div className="mt-3 h-28">
            <ResponsiveContainer>
              <LineChart data={adaptive.entropy_trace.map((e: number, i: number) => ({ step: i, entropy: e }))}>
                <CartesianGrid stroke="#252936" vertical={false} />
                <XAxis dataKey="step" tick={AXIS} tickLine={false} axisLine={{ stroke: '#252936' }} />
                <YAxis tick={AXIS} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={TIP} />
                <Line type="monotone" dataKey="entropy" stroke="#FF9A3C" strokeWidth={1.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-1 text-xs text-muted">
            Entropy per generated token. Generation stops when it stays low and the text
            has reached a sentence boundary.
          </p>
        </div>
      )}
    </div>
  );
}
