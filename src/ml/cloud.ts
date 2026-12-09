// Modo Ultra: super-resolución generativa x4 (InvSR) en una demo pública de Hugging Face (ZeroGPU).
// La llamada sale directo del navegador del visitante (no hay servidor propio): cada visitante usa su propio cupo
// gratis de GPU, que es de pocos minutos por día; con un token de Hugging Face (opcional) el cupo es mayor.
// Protocolo REST de Gradio 5: subir archivo → POST /call/predict → leer el resultado por SSE → bajar el archivo.

export const CLOUD_SPACE = 'https://oaoa-invsr.hf.space';
/** Área máxima que se manda (la salida es x4): ~1,2 MP → hasta ~20 MP y unos 40 s de GPU. */
export const CLOUD_MAX_IN_MP = 1.23;
export const CLOUD_SCALE = 4;

/** Tamaño de la imagen que se sube para una entrada w×h (reducida si supera CLOUD_MAX_IN_MP). */
export function cloudInputSize(w: number, h: number): { w: number; h: number } {
  const k = Math.min(1, Math.sqrt((CLOUD_MAX_IN_MP * 1e6) / (w * h)));
  return { w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
}

export class CloudError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CloudError';
  }
}

/** Traduce los errores de la demo a algo que se entienda. */
export function friendlyCloudError(raw: string | null | undefined, status?: number): string {
  const s = raw ?? '';
  if (/quota/i.test(s)) {
    const m = s.match(/Try again in ([0-9:]+)/i);
    const wait = m && m[1] !== '0:00:00' ? ` Se renueva en ${m[1]} (h:mm:ss).` : ' Probá de nuevo más tarde (se renueva cada día).';
    return `Se terminó tu cupo gratis de IA en la nube de hoy.${wait} Con un token gratis de Hugging Face tenés más cupo, o procesá sin el modo Ultra.`;
  }
  if (status === 401 || status === 403) return 'Hugging Face rechazó el token. Revisá que sea un token de lectura válido o dejalo vacío.';
  if (status === 404 || status === 502 || status === 503 || /sleep|paused|building|not running/i.test(s))
    return 'La IA en la nube no está disponible en este momento (la demo de Hugging Face está apagada o reiniciándose). Probá en unos minutos o procesá sin el modo Ultra.';
  if (/queue.*full|too many/i.test(s)) return 'La IA en la nube está saturada en este momento. Probá en unos minutos.';
  return `La IA en la nube devolvió un error${s ? `: ${s.slice(0, 200)}` : ''}. Probá de nuevo o procesá sin el modo Ultra.`;
}

export interface CloudOpts {
  token?: string;
  signal?: AbortSignal;
  onStatus?: (msg: string) => void;
  base?: string;
}

/** Manda la imagen (PNG/JPEG) y devuelve la imagen ampliada x4 que genera la demo. */
export async function cloudUpscale(image: Blob, opts: CloudOpts = {}): Promise<Blob> {
  const base = opts.base ?? CLOUD_SPACE;
  const auth: Record<string, string> = opts.token ? { Authorization: `Bearer ${opts.token.trim()}` } : {};
  const say = opts.onStatus ?? (() => {});
  const f = async (url: string, init: RequestInit = {}) => {
    try {
      return await fetch(url, { ...init, signal: opts.signal, credentials: 'omit' });
    } catch (e) {
      if ((e as Error).name === 'AbortError') throw e;
      throw new CloudError('No se pudo conectar con la IA en la nube (Hugging Face). Revisá tu conexión a internet.');
    }
  };

  say('Subiendo la foto a la IA en la nube');
  const fd = new FormData();
  fd.append('files', image, image.type === 'image/png' ? 'foto.png' : 'foto.jpg');
  const up = await f(`${base}/gradio_api/upload`, { method: 'POST', body: fd, headers: auth });
  if (!up.ok) throw new CloudError(friendlyCloudError(await up.text().catch(() => ''), up.status));
  const [path] = (await up.json()) as string[];

  // la función 'predict' de la demo (se busca en /config, así sobrevive cambios de orden en la interfaz)
  const cfgRes = await f(`${base}/config`, { headers: auth });
  if (!cfgRes.ok) throw new CloudError(friendlyCloudError(await cfgRes.text().catch(() => ''), cfgRes.status));
  const cfg = (await cfgRes.json()) as { dependencies: { id?: number; api_name?: string; targets?: [number, string][] }[] };
  const fnIndex = cfg.dependencies.findIndex((d) => d.api_name === 'predict');
  if (fnIndex < 0) throw new CloudError(friendlyCloudError('la demo cambió y ya no tiene la función esperada'));
  const dep = cfg.dependencies[fnIndex];

  // cola de Gradio (a diferencia de /call, trae el mensaje de error real y la posición en la fila)
  const session = Math.random().toString(36).slice(2, 12);
  const join = await f(`${base}/gradio_api/queue/join`, {
    method: 'POST',
    headers: { ...auth, 'content-type': 'application/json' },
    // num_steps 1, chopping_size 128, semilla fija (resultados repetibles)
    body: JSON.stringify({ data: [{ path, meta: { _type: 'gradio.FileData' } }, 1, 128, 12345], fn_index: dep.id ?? fnIndex, trigger_id: dep.targets?.[0]?.[0] ?? null, session_hash: session, event_data: null }),
  });
  if (!join.ok) throw new CloudError(friendlyCloudError(await join.text().catch(() => ''), join.status));

  const ev = await f(`${base}/gradio_api/queue/data?session_hash=${session}`, { headers: auth });
  if (!ev.ok || !ev.body) throw new CloudError(friendlyCloudError(await ev.text().catch(() => ''), ev.status));
  const result = await readQueue(ev.body, say);
  // salidas: [imagen (webp, con pérdida), archivo descargable (png, sin pérdida)] → usar el PNG si está
  const files = result as ({ url?: string } | string | null)[];
  const pick = files[1] ?? files[0];
  const url = typeof pick === 'string' ? pick : pick?.url;
  if (!url) throw new CloudError(friendlyCloudError('respuesta sin imagen'));

  say('Bajando el resultado de la nube');
  // el token solo viaja a la demo misma, nunca a otro dominio
  const img = await f(url, { headers: url.startsWith(`${base}/`) ? auth : {} });
  if (!img.ok) throw new CloudError(friendlyCloudError(await img.text().catch(() => ''), img.status));
  return img.blob();
}

/** Lee el SSE de la cola de Gradio hasta `process_completed` (devuelve output.data) o un error (lanza). */
export async function readQueue(body: ReadableStream<Uint8Array>, say: (m: string) => void = () => {}): Promise<unknown[]> {
  const reader = body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (value) buf += dec.decode(value, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).replace(/\r$/, '');
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        let m: { msg?: string; rank?: number; output?: { data?: unknown[]; error?: string | null }; success?: boolean };
        try {
          m = JSON.parse(line.slice(5));
        } catch {
          continue;
        }
        if (m.msg === 'estimation' && typeof m.rank === 'number' && m.rank > 0) say(`En la fila de la IA en la nube (hay ${m.rank} antes)`);
        else if (m.msg === 'process_starts') say('La IA en la nube está generando el detalle');
        else if (m.msg === 'queue_full') throw new CloudError(friendlyCloudError('queue full'));
        else if (m.msg === 'process_completed') {
          if (m.success && m.output?.data) return m.output.data;
          throw new CloudError(friendlyCloudError(m.output?.error ?? 'la demo no dio detalles (puede estar reiniciándose)'));
        } else if (m.msg === 'close_stream') throw new CloudError(friendlyCloudError('la demo cerró la conexión sin resultado'));
      }
      if (done) throw new CloudError(friendlyCloudError('la conexión se cortó antes de terminar'));
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}
