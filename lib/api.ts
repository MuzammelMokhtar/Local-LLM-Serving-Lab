export const API = process.env.NEXT_PUBLIC_API_URL || '';

export type Json = Record<string, any>;

async function unwrap(res: Response) {
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = j.detail || j.error || detail; } catch {}
    throw new Error(`${res.status} — ${detail}`);
  }
  return res.json();
}

export const get = (path: string) => fetch(`${API}${path}`).then(unwrap);

export const post = (path: string, body?: Json) =>
  fetch(`${API}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).then(unwrap);

export const del = (path: string) =>
  fetch(`${API}${path}`, { method: 'DELETE' }).then(unwrap);

export const upload = (path: string, form: FormData) =>
  fetch(`${API}${path}`, { method: 'POST', body: form }).then(unwrap);

/** Reads a `data: {...}\n\n` stream and yields each parsed event. */
export async function* stream(path: string, body: Json, signal?: AbortSignal) {
  const res = await fetch(`${API}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(`${res.status} — ${res.statusText}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut: number;
    while ((cut = buffer.indexOf('\n\n')) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const line = frame.split('\n').find((l) => l.startsWith('data:'));
      if (!line) continue;
      try { yield JSON.parse(line.slice(5).trim()) as Json; } catch {}
    }
  }
}

/** Blue below 60%, violet to 85%, amber to 95%, red above. Colour is the
 *  measurement here — nothing else in the interface is saturated. */
export function thermal(pct: number): string {
  if (pct < 60) return '#4D8DFF';
  if (pct < 85) return '#B36BE0';
  if (pct < 95) return '#FF9A3C';
  return '#FF5765';
}

export const mb = (n?: number) => (n == null ? '—' : `${n.toLocaleString()} MB`);

/** Long jobs answer with a job_id and are polled. Anything that can reload a
 *  model must not hold an HTTP request open. */
export async function runJob<T = Json>(
  startPath: string,
  body?: Json,
  onTick?: (n: number) => void,
  pollPath = '/api/arch/job'
): Promise<T> {
  const started = await post(startPath, body);
  const id = started.job_id;
  for (let i = 0; i < 900; i++) {
    await new Promise((r) => setTimeout(r, 1200));
    const job = await get(`${pollPath}/${id}`);
    onTick?.(i + 1);
    if (job.status === 'done') return job.result;
    if (job.status === 'error') throw new Error(job.result?.error || 'job failed');
  }
  throw new Error('Job did not finish within 18 minutes.');
}
