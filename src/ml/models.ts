// Carga perezosa de modelos ONNX: manifiesto, caché persistente (Cache API), descarga con progreso,
// descompresión gzip en el navegador, verificación sha256 y sesiones de ONNX Runtime Web (WebGPU o WASM).
import type { Backend } from '../core/types';

export interface ModelFile {
  file: string;
  bytes: number; // bytes a descargar (comprimido)
  rawBytes: number;
  sha256: string;
}
export interface ModelInfo {
  scale: number;
  dynamic: boolean;
  fixedTile: number | null;
  multiple: number;
  files: { fp16: ModelFile; w16: ModelFile };
  license: string;
  source: string;
}
export interface Manifest {
  version: number;
  models: Record<string, ModelInfo>;
}

export interface Caps {
  backend: Backend;
  f16: boolean;
  adapter: string;
  threads: number;
  crossOriginIsolated: boolean;
  reason?: string;
}

export interface ModelRunner {
  backend: Backend;
  run(id: string, input: Float32Array, dims: number[]): Promise<{ data: Float32Array; dims: number[] }>;
  runAll(id: string, input: Float32Array, dims: number[]): Promise<Record<string, Float32Array>>;
  release(id?: string): Promise<void>;
}

const CACHE = 'fotomejora-modelos-v1';

export async function detectCaps(forceWasm = false): Promise<Caps> {
  const g = globalThis as unknown as { crossOriginIsolated?: boolean; navigator: Navigator & { gpu?: { requestAdapter(o?: object): Promise<GPUAdapterLike | null> } } };
  const coi = !!g.crossOriginIsolated;
  const threads = coi ? Math.max(1, Math.min(8, (g.navigator.hardwareConcurrency || 4) - 1)) : 1;
  if (!forceWasm && g.navigator.gpu) {
    try {
      const ad = await g.navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (ad) {
        const info = ad.info ?? {};
        return { backend: 'webgpu', f16: ad.features.has('shader-f16'), adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'GPU', threads, crossOriginIsolated: coi };
      }
    } catch {
      /* sin adaptador */
    }
    return { backend: 'wasm', f16: false, adapter: 'CPU', threads, crossOriginIsolated: coi, reason: 'WebGPU presente pero sin adaptador disponible' };
  }
  return { backend: 'wasm', f16: false, adapter: 'CPU', threads, crossOriginIsolated: coi, reason: forceWasm ? 'WASM forzado' : 'El navegador no ofrece WebGPU' };
}
interface GPUAdapterLike {
  features: Set<string>;
  info?: { vendor?: string; architecture?: string; description?: string };
}

/** Identificador del motor de IA (binario WASM de ONNX Runtime) en la lista de descargas. */
export const RUNTIME_ID = 'runtime';

export class ModelStore {
  manifest: Manifest | null = null;
  runtime: Record<Backend, ModelFile> | null = null;
  constructor(public base: string) {}

  async loadManifest(): Promise<Manifest> {
    if (!this.manifest) {
      const [r, rt] = await Promise.all([fetch(`${this.base}models/manifest.json`, { cache: 'no-cache' }), fetch(`${this.base}ort/runtime.json`, { cache: 'no-cache' })]);
      if (!r.ok) throw new Error(`No se pudo leer el manifiesto de modelos (${r.status})`);
      if (!rt.ok) throw new Error(`No se pudo leer el manifiesto del motor de IA (${rt.status})`);
      this.manifest = (await r.json()) as Manifest;
      this.runtime = ((await rt.json()) as { runtime: Record<Backend, ModelFile> }).runtime;
    }
    return this.manifest;
  }

  fileFor(id: string, caps: Caps): ModelFile {
    if (id === RUNTIME_ID) return this.runtime![caps.backend];
    const m = this.manifest?.models[id];
    if (!m) throw new Error(`Modelo desconocido: ${id}`);
    return caps.backend === 'webgpu' && caps.f16 ? m.files.fp16 : m.files.w16;
  }

  url(f: ModelFile): string {
    return f.file.startsWith('ort-') ? `${this.base}ort/${f.file}` : `${this.base}models/${f.file}`;
  }

  /** Archivos guardados en la caché y su peso total (para la sección "Modelos descargados"). */
  async cacheInfo(): Promise<{ files: number; bytes: number }> {
    if (typeof caches === 'undefined') return { files: 0, bytes: 0 };
    const c = await caches.open(CACHE);
    let bytes = 0;
    const keys = await c.keys();
    for (const k of keys) {
      const r = await c.match(k);
      const n = Number(r?.headers.get('x-bytes'));
      bytes += n > 0 ? n : (await r!.clone().arrayBuffer()).byteLength;
    }
    return { files: keys.length, bytes };
  }

  async isCached(f: ModelFile): Promise<boolean> {
    if (typeof caches === 'undefined') return false;
    const c = await caches.open(CACHE);
    return !!(await c.match(this.url(f)));
  }

  /** Lista de descargas pendientes (para avisar el peso antes de bajar). */
  async pending(ids: string[], caps: Caps): Promise<{ id: string; bytes: number }[]> {
    await this.loadManifest();
    const out: { id: string; bytes: number }[] = [];
    for (const id of ids) {
      const f = this.fileFor(id, caps);
      if (!(await this.isCached(f))) out.push({ id, bytes: f.bytes });
    }
    return out;
  }

  /** Devuelve el modelo descomprimido. Descarga (con progreso) solo si no está en caché. */
  async get(id: string, caps: Caps, onProgress?: (loaded: number, total: number) => void): Promise<Uint8Array> {
    await this.loadManifest();
    const f = this.fileFor(id, caps);
    return this.getFile(id, f, onProgress);
  }

  async getFile(id: string, f: ModelFile, onProgress?: (loaded: number, total: number) => void): Promise<Uint8Array> {
    const url = this.url(f);
    const cache = typeof caches !== 'undefined' ? await caches.open(CACHE) : null;
    let resp = cache ? await cache.match(url) : undefined;
    let raw: Uint8Array;
    if (resp) {
      raw = new Uint8Array(await resp.arrayBuffer());
    } else {
      resp = await fetch(url);
      if (!resp.ok || !resp.body) throw new Error(`Error al descargar ${f.file} (${resp.status})`);
      // si el servidor envía el .gz con Content-Encoding, el navegador ya entrega los bytes descomprimidos
      let total = resp.headers.get('content-encoding') ? f.rawBytes : Number(resp.headers.get('content-length')) || f.bytes;
      const reader = resp.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        if (loaded > total) total = Math.max(f.rawBytes, loaded);
        onProgress?.(loaded, total);
      }
      raw = concat(chunks, loaded);
      if (cache) await cache.put(url, new Response(raw.slice().buffer, { headers: { 'content-type': 'application/octet-stream', 'x-bytes': String(raw.length) } }));
    }
    // Si el servidor ya descomprimió (Content-Encoding), no habrá cabecera gzip.
    const data = raw[0] === 0x1f && raw[1] === 0x8b ? await gunzip(raw) : raw;
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const h = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data.slice().buffer))).map((b) => b.toString(16).padStart(2, '0')).join('');
      if (h !== f.sha256) {
        if (cache) await cache.delete(url);
        throw new Error(`${id === RUNTIME_ID ? 'El motor de IA' : `El modelo ${id}`} está dañado (sha256 no coincide). Se borró de la caché; volvé a intentar.`);
      }
    }
    return data;
  }

  async clear(): Promise<void> {
    if (typeof caches !== 'undefined') await caches.delete(CACHE);
  }
}

function concat(chunks: Uint8Array[], len: number): Uint8Array {
  const out = new Uint8Array(len);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

async function gunzip(data: Uint8Array): Promise<Uint8Array> {
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([data.slice().buffer]).stream().pipeThrough(ds);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

type Ort = typeof import('onnxruntime-web');

/** Ejecutor de modelos sobre ONNX Runtime Web. Carga el paquete WebGPU o el WASM (más liviano) según el equipo. */
export class OrtRunner implements ModelRunner {
  backend: Backend;
  private ort!: Ort;
  private sessions = new Map<string, import('onnxruntime-web').InferenceSession>();
  constructor(private caps: Caps, private store: ModelStore, private onDownload?: (id: string, loaded: number, total: number) => void) {
    this.backend = caps.backend;
  }

  async init(): Promise<void> {
    this.ort = (this.caps.backend === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm')) as unknown as Ort;
    // El binario WASM (7 MB WebGPU / 4 MB CPU comprimido) se baja como un modelo más: con progreso,
    // caché persistente y verificación; así su peso se muestra antes de descargar.
    this.ort.env.wasm.wasmBinary = await this.store.get(RUNTIME_ID, this.caps, (l, t) => this.onDownload?.(RUNTIME_ID, l, t));
    // En desarrollo Vite agrega ?import a las importaciones dinámicas y no lo permite sobre public/:
    // se sirve el runtime desde node_modules. En producción se usa la copia de public/ort/.
    this.ort.env.wasm.wasmPaths = import.meta.env.DEV ? '/node_modules/onnxruntime-web/dist/' : `${this.store.base}ort/`;
    this.ort.env.wasm.numThreads = this.caps.threads;
    this.ort.env.logLevel = 'error';
  }

  async session(id: string): Promise<import('onnxruntime-web').InferenceSession> {
    let s = this.sessions.get(id);
    if (s) return s;
    const bytes = await this.store.get(id, this.caps, (l, t) => this.onDownload?.(id, l, t));
    const opts: import('onnxruntime-web').InferenceSession.SessionOptions = {
      executionProviders: [this.caps.backend === 'webgpu' ? 'webgpu' : 'wasm'],
      graphOptimizationLevel: 'all',
    };
    s = await this.ort.InferenceSession.create(bytes, opts);
    this.sessions.set(id, s);
    return s;
  }

  async run(id: string, input: Float32Array, dims: number[]): Promise<{ data: Float32Array; dims: number[] }> {
    const s = await this.session(id);
    const t = new this.ort.Tensor('float32', input, dims);
    const out = await s.run({ [s.inputNames[0]]: t });
    const o = out[s.outputNames[0]];
    const data = (await o.getData()) as Float32Array;
    const res = { data, dims: [...o.dims] };
    t.dispose?.();
    o.dispose?.();
    return res;
  }

  async runAll(id: string, input: Float32Array, dims: number[]): Promise<Record<string, Float32Array>> {
    const s = await this.session(id);
    const t = new this.ort.Tensor('float32', input, dims);
    const out = await s.run({ [s.inputNames[0]]: t });
    const r: Record<string, Float32Array> = {};
    for (const k of s.outputNames) r[k] = (await out[k].getData()) as Float32Array;
    return r;
  }

  async release(id?: string): Promise<void> {
    for (const [k, s] of this.sessions) {
      if (id && k !== id) continue;
      await s.release();
      this.sessions.delete(k);
    }
  }
}
