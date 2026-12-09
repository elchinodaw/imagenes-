// Cliente del worker de procesamiento: una petición a la vez, con eventos de progreso y descarga.
import type { Diagnosis, EnhanceOptions, Plan } from '../core/types';
import type { Caps, ModelFile } from '../ml/models';

export interface Pending { id: string; bytes: number }
export interface Loaded { w: number; h: number; srcW: number; srcH: number; reduced: boolean; hasExif: boolean; diag: Diagnosis; preview: { w: number; h: number; rgba: ArrayBuffer } }
export interface PlanInfo { plan: Plan; pending: Pending[]; estimate: number }
export interface Result { w: number; h: number; rgba: Uint8ClampedArray<ArrayBuffer>; orig: Uint8ClampedArray<ArrayBuffer>; plan: Plan; diag: Diagnosis; timings: Record<string, number>; backend: string; specks: number }
export interface EncodeCaps { jpeg: boolean; webp: boolean; png: boolean }
export type Format = 'jpeg' | 'png' | 'webp';
/** `fit`: achicar si supera ese lado mayor o esos megapíxeles (p. ej., para que WhatsApp no la vuelva a comprimir). */
export interface ExportOpts { intensity: number; format: Format; quality: number; keepExif: boolean; stripGps: boolean; fit?: { side: number; mp: number } }

type Msg = { type: string; [k: string]: any };

export class Engine {
  private worker!: Worker;
  private chain: Promise<unknown> = Promise.resolve();
  private waiting: ((m: Msg) => void) | null = null;
  caps!: Caps;
  encode!: EncodeCaps;
  runtime!: ModelFile;
  onProgress: (stage: string, fraction: number, detail?: string, eta?: number) => void = () => {};
  onDownload: (id: string, loaded: number, total: number) => void = () => {};
  onDiag: (d: Diagnosis) => void = () => {};

  async start(forceWasm: boolean): Promise<void> {
    this.worker?.terminate();
    this.chain = Promise.resolve();
    this.worker = new Worker(new URL('../worker/enhance.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (e) => this.onMsg(e.data);
    this.worker.onerror = (e) => this.waiting?.({ type: 'error', message: `Error interno del procesador: ${e.message}` });
    const r = await this.request({ type: 'init', base: import.meta.env.BASE_URL, forceWasm }, 'ready');
    this.caps = r.caps;
    this.encode = r.encode;
    this.runtime = r.runtime;
  }

  private onMsg(m: Msg) {
    switch (m.type) {
      case 'progress':
        this.onProgress(m.stage, m.fraction, m.detail, m.eta);
        return;
      case 'download':
        this.onDownload(m.id, m.loaded, m.total);
        return;
      case 'diag':
        this.onDiag(m.diag);
        return;
    }
    this.waiting?.(m);
  }

  /** Envía un mensaje y espera la respuesta `want` (o error/cancelado). Las peticiones se encadenan. */
  private request(msg: Msg, want: string, transfer: Transferable[] = []): Promise<Msg> {
    const run = () =>
      new Promise<Msg>((res, rej) => {
        this.waiting = (m) => {
          if (m.type === want) res(m);
          else if (m.type === 'error') rej(Object.assign(new Error(m.message), { detail: m.detail }));
          else if (m.type === 'cancelled') rej(new CancelError());
          else return;
          this.waiting = null;
        };
        this.worker.postMessage(msg, transfer);
      });
    const p = this.chain.then(run, run);
    this.chain = p.catch(() => {});
    return p;
  }

  async load(bytes: ArrayBuffer, lite: boolean): Promise<Loaded> {
    const copy = bytes.slice(0);
    return (await this.request({ type: 'load', bytes: copy, lite }, 'loaded', [copy])) as unknown as Loaded;
  }
  async plan(opts: EnhanceOptions): Promise<PlanInfo> {
    return (await this.request({ type: 'plan', opts }, 'plan')) as unknown as PlanInfo;
  }
  /** Detecta rostros ya (sin procesar), para que el plan sepa si hace falta el restaurador de caras. */
  async faces(): Promise<void> {
    await this.request({ type: 'faces' }, 'facesDone');
  }
  /** `cloudToken`: token de Hugging Face opcional para el modo Ultra (más cupo). */
  async process(opts: EnhanceOptions, cloudToken?: string): Promise<Result> {
    const m = await this.request({ type: 'process', opts, cloudToken }, 'result');
    return { ...(m as any), rgba: new Uint8ClampedArray(m.rgba), orig: new Uint8ClampedArray(m.orig) };
  }
  /** Exporta: presta los búferes al worker (sin copiar) y los devuelve junto al archivo. */
  async export(r: { w: number; h: number; rgba: Uint8ClampedArray<ArrayBuffer>; orig: Uint8ClampedArray<ArrayBuffer> }, o: ExportOpts): Promise<{ blob: Blob; exifWritten: boolean; rgba: Uint8ClampedArray<ArrayBuffer>; orig: Uint8ClampedArray<ArrayBuffer> }> {
    const m = await this.request({ type: 'export', w: r.w, h: r.h, rgba: r.rgba.buffer, orig: r.orig.buffer, ...o, quality: o.quality }, 'exported', [r.rgba.buffer, r.orig.buffer]);
    return { blob: new Blob([m.bytes], { type: m.mime }), exifWritten: m.exifWritten, rgba: new Uint8ClampedArray(m.rgba), orig: new Uint8ClampedArray(m.orig) };
  }
  cancel(): void {
    this.worker.postMessage({ type: 'cancel' });
  }
  async cacheInfo(): Promise<{ files: number; bytes: number }> {
    return (await this.request({ type: 'cacheInfo' }, 'cacheInfo')) as unknown as { files: number; bytes: number };
  }
  async clearCache(): Promise<{ files: number; bytes: number }> {
    return (await this.request({ type: 'clearCache' }, 'cacheInfo')) as unknown as { files: number; bytes: number };
  }
}

export class CancelError extends Error {
  constructor() {
    super('Proceso cancelado');
  }
}
