'use client';

import { useRef, useState } from 'react';
import { ImageIcon, Mic, Volume2 } from 'lucide-react';
import { post, upload, type Json } from '@/lib/api';

export default function StudioPanel() {
  const [preview, setPreview] = useState('');
  const [vision, setVision] = useState<Json | null>(null);
  const [labels, setLabels] = useState('a laptop, a person, a circuit board, a chart');
  const [audio, setAudio] = useState<Json | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const imgRef = useRef<HTMLInputElement>(null);
  const audRef = useRef<HTMLInputElement>(null);
  const fileRef = useRef<File | null>(null);

  async function runVision(kind: 'caption' | 'classify') {
    if (!fileRef.current) return;
    setBusy(kind); setError('');
    const form = new FormData();
    form.append('file', fileRef.current);
    if (kind === 'classify') form.append('labels', labels);
    try { setVision({ kind, ...(await upload(`/api/mm/${kind}`, form)) }); }
    catch (e: any) { setError(e.message); }
    finally { setBusy(''); }
  }

  function speak(text: string) {
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.02;
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section className="panel p-4">
        <h2 className="flex items-center gap-2 text-sm text-ink"><ImageIcon size={14} /> Images</h2>
        <p className="mt-1 max-w-[52ch] text-xs leading-relaxed text-muted">
          A captioner describes the picture; CLIP scores it against labels you write.
          Both load on first use and can be evicted, because three models will not fit
          alongside the language model.
        </p>

        <input ref={imgRef} type="file" accept="image/*" className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (!f) return;
            fileRef.current = f;
            setPreview(URL.createObjectURL(f));
            setVision(null);
          }} />

        <button className="btn btn-primary mt-3" onClick={() => imgRef.current?.click()}>
          Choose an image
        </button>

        {preview && (
          <div className="mt-3 space-y-3">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={preview} alt="Selected" className="max-h-56 w-full rounded-panel border border-line object-contain bg-raised" />
            <div className="flex flex-wrap gap-2">
              <button className="btn" disabled={!!busy} onClick={() => runVision('caption')}>
                {busy === 'caption' ? 'Reading' : 'Describe it'}
              </button>
              <button className="btn" disabled={!!busy} onClick={() => runVision('classify')}>
                {busy === 'classify' ? 'Scoring' : 'Score my labels'}
              </button>
            </div>
            <input className="field" value={labels} onChange={(e) => setLabels(e.target.value)}
              placeholder="Comma-separated labels for scoring" />
          </div>
        )}

        {vision?.caption && (
          <div className="mt-3 rounded-panel border border-line bg-raised p-3">
            <p className="text-sm leading-relaxed">{vision.caption}</p>
            <button className="btn mt-2" onClick={() => speak(vision.caption)}>
              <Volume2 size={14} /> Read it aloud
            </button>
          </div>
        )}

        {vision?.labels && (
          <ul className="mt-3 space-y-2">
            {vision.labels.map((l: Json) => (
              <li key={l.label}>
                <div className="flex justify-between text-sm">
                  <span>{l.label}</span><span className="num text-muted">{(l.score * 100).toFixed(1)}%</span>
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-pill bg-[#20242f]">
                  <div className="h-full rounded-pill bg-cold" style={{ width: `${l.score * 100}%` }} />
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="panel p-4">
        <h2 className="flex items-center gap-2 text-sm text-ink"><Mic size={14} /> Speech</h2>
        <p className="mt-1 max-w-[52ch] text-xs leading-relaxed text-muted">
          Whisper runs int8 on the CPU here. It is fast enough on an i5 and it leaves the
          whole GPU to the language model. Speech back out uses the browser voice, so
          nothing extra has to be downloaded.
        </p>

        <input ref={audRef} type="file" accept="audio/*,video/mp4" className="hidden"
          onChange={async (e) => {
            const f = e.target.files?.[0];
            if (!f) return;
            setBusy('audio'); setError(''); setAudio(null);
            const form = new FormData(); form.append('file', f);
            try { setAudio(await upload('/api/mm/transcribe', form)); }
            catch (err: any) { setError(err.message); }
            finally { setBusy(''); e.target.value = ''; }
          }} />

        <div className="mt-3 flex flex-wrap gap-2">
          <button className="btn btn-primary" disabled={!!busy} onClick={() => audRef.current?.click()}>
            {busy === 'audio' ? 'Transcribing' : 'Choose an audio file'}
          </button>
          <button className="btn" onClick={() => post('/api/mm/unload')}>Evict vision and speech models</button>
        </div>

        {audio && (
          <div className="mt-3 space-y-3">
            <div className="rounded-panel border border-line bg-raised p-3">
              <p className="text-sm leading-relaxed">{audio.text || 'No speech detected.'}</p>
              <p className="num mt-2 text-xs text-muted">
                {audio.language} · {audio.duration_s}s · {audio.segments?.length ?? 0} segments
              </p>
            </div>
            <ol className="scroll max-h-48 space-y-1 overflow-y-auto text-xs text-muted">
              {(audio.segments || []).map((s: Json, i: number) => (
                <li key={i}><span className="num text-cold">{s.start}s</span> {s.text}</li>
              ))}
            </ol>
          </div>
        )}

        {error && (
          <p className="mt-3 rounded-panel border border-critical/40 bg-critical/10 p-3 text-sm">{error}</p>
        )}
      </section>
    </div>
  );
}
