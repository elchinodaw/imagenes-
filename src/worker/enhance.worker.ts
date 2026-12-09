/// <reference lib="webworker" />
// Worker de procesamiento: todo el trabajo pesado ocurre aquí (la interfaz nunca se congela):
// decodificación, diagnóstico, IA, ajuste clásico, mezcla final y codificación del archivo exportado.
import { fromRGBA, resize, toRGBA } from '../core/image';
import { parseJpeg } from '../core/jpeg';
import { analyze, blendLinear, detectFaces, enhance, upscaleOriginal } from '../core/pipeline';
import { diagnose } from '../core/diagnose';
import { makePlan, estimateSeconds } from '../core/plan';
import { extractExif, sanitizeExif, injectJpeg, injectPng, injectWebp } from '../core/exif';
import { encodePng } from '../core/encode';
import { CancelledError } from '../core/types';
import type { Diagnosis, EnhanceOptions, Img, Plan } from '../core/types';
import { cloudUpscale } from '../ml/cloud';
import { detectCaps, ModelStore, OrtRunner, RUNTIME_ID, type Caps } from '../ml/models';

declare const self: DedicatedWorkerGlobalScope;

/** Máximo de megapíxeles que se decodifican a resolución completa (la imagen planar usa 12 bytes/píxel). */
const DECODE_CAP_MP = { normal: 50, lite: 16 };

let caps: Caps | null = null;
let store: ModelStore | null = null;
let runner: OrtRunner | null = null;
let cancelled = false;
let abort: AbortController | null = null;
let current: { img: Img; jpegQuality: number | null; diag: Diagnosis; facesDone: boolean; exif: Uint8Array | null } | null = null;

const post = (m: unknown, transfer: Transferable[] = []) => self.postMessage(m, transfer);

/** Detecta rostros (baja el motor y el detector si hace falta) y avisa el diagnóstico actualizado. */
async function facesNow(): Promise<void> {
  const r = await ensureRunner();
  post({ type: 'progress', stage: 'Detectando rostros', fraction: 0 });
  const faces = await detectFaces(current!.img, r);
  current!.diag = diagnose(current!.img, { jpegQuality: current!.jpegQuality, faces });
  current!.facesDone = true;
  post({ type: 'diag', diag: current!.diag });
}

/** Modo Ultra: sube la foto (reducida a ~1,2 MP, PNG sin pérdida) a la nube y devuelve la versión x4. */
async function cloudStep(size: { inW: number; inH: number }, token?: string): Promise<Img> {
  const img = current!.img;
  const small = size.inW === img.w && size.inH === img.h ? img : resize(img, size.inW, size.inH, 'lanczos3');
  const rgba = toRGBA(small);
  const c = new OffscreenCanvas(small.w, small.h);
  (c.getContext('2d') as OffscreenCanvasRenderingContext2D).putImageData(new ImageData(rgba.data as Uint8ClampedArray<ArrayBuffer>, small.w, small.h), 0, 0);
  const png = await c.convertToBlob({ type: 'image/png' });
  abort = new AbortController();
  const t0 = performance.now();
  let stage = 'Subiendo la foto a la IA en la nube';
  // la nube no informa avance: barra estimada (~45 s) que se frena antes del final
  const tick = setInterval(() => {
    const el = (performance.now() - t0) / 1000;
    post({ type: 'progress', stage, fraction: Math.min(0.85, el / 55), detail: `${Math.round(el)} s`, eta: Math.max(5, 50 - el) });
  }, 500);
  try {
    const blob = await cloudUpscale(png, { token, signal: abort.signal, onStatus: (m) => (stage = m) });
    const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'default' } as ImageBitmapOptions);
    const oc = new OffscreenCanvas(bmp.width, bmp.height);
    const g = oc.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true }) as OffscreenCanvasRenderingContext2D;
    g.drawImage(bmp, 0, 0);
    bmp.close();
    return fromRGBA({ w: oc.width, h: oc.height, data: g.getImageData(0, 0, oc.width, oc.height, { colorSpace: 'srgb' }).data });
  } catch (e) {
    if (cancelled || (e as Error).name === 'AbortError') throw new CancelledError();
    throw e;
  } finally {
    clearInterval(tick);
    abort = null;
  }
}

async function ensureRunner(): Promise<OrtRunner> {
  if (!runner) {
    const r = new OrtRunner(caps!, store!, (id, loaded, total) => post({ type: 'download', id, loaded, total }));
    await r.init();
    runner = r;
  }
  return runner;
}

/** Qué formatos puede codificar este navegador en el worker (Safari no codifica WebP). */
async function encodeCaps(): Promise<{ jpeg: boolean; webp: boolean; png: boolean }> {
  const test = async (type: string) => {
    try {
      if (typeof OffscreenCanvas === 'undefined') return false;
      const c = new OffscreenCanvas(2, 2);
      c.getContext('2d')!.fillRect(0, 0, 2, 2);
      return (await c.convertToBlob({ type, quality: 0.9 })).type === type;
    } catch {
      return false;
    }
  };
  return { jpeg: await test('image/jpeg'), webp: await test('image/webp'), png: true };
}

async function decode(bytes: ArrayBuffer, lite: boolean): Promise<{ img: Img; srcW: number; srcH: number; reduced: boolean }> {
  let bmp: ImageBitmap;
  try {
    // imageOrientation 'from-image' respeta la orientación EXIF; el perfil de color lo convierte el navegador a sRGB.
    bmp = await createImageBitmap(new Blob([bytes]), { imageOrientation: 'from-image', colorSpaceConversion: 'default' } as ImageBitmapOptions);
  } catch {
    const head = new Uint8Array(bytes.slice(0, 16));
    const ftyp = String.fromCharCode(...head.subarray(4, 12));
    if (/ftyp(heic|heix|mif1|hevc)/.test(ftyp)) throw new Error('Este navegador no puede abrir fotos HEIC. Exportala como JPEG desde la galería (o usá Safari) y volvé a intentar.');
    throw new Error('No se pudo abrir el archivo: el formato no es compatible con este navegador o el archivo está dañado.');
  }
  const srcW = bmp.width, srcH = bmp.height;
  const cap = (lite ? DECODE_CAP_MP.lite : DECODE_CAP_MP.normal) * 1e6;
  let w = srcW, h = srcH;
  if (w * h > cap) {
    const k = Math.sqrt(cap / (w * h));
    w = Math.max(1, Math.round(w * k));
    h = Math.max(1, Math.round(h * k));
    bmp.close();
    bmp = await createImageBitmap(new Blob([bytes]), { imageOrientation: 'from-image', resizeWidth: w, resizeHeight: h, resizeQuality: 'high' } as ImageBitmapOptions);
  }
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext('2d', { colorSpace: 'srgb', willReadFrequently: true }) as OffscreenCanvasRenderingContext2D;
  g.drawImage(bmp, 0, 0);
  bmp.close();
  let id: ImageData;
  try {
    id = g.getImageData(0, 0, w, h, { colorSpace: 'srgb' });
  } catch {
    throw new Error(`La foto (${((srcW * srcH) / 1e6).toFixed(0)} MP) supera lo que este navegador puede manejar en memoria. Probá con una versión más chica.`);
  }
  return { img: fromRGBA({ w, h, data: id.data }), srcW, srcH, reduced: w !== srcW };
}

function planFor(opts: EnhanceOptions): Plan {
  return makePlan(current!.diag, opts, { backend: caps!.backend });
}

async function encode(rgba: Uint8ClampedArray, w: number, h: number, format: 'jpeg' | 'png' | 'webp', quality: number): Promise<Uint8Array> {
  if (format === 'png') return encodePng(rgba, w, h, (f) => post({ type: 'progress', stage: 'Guardando PNG', fraction: f }));
  const type = `image/${format}`;
  let blob: Blob;
  try {
    const c = new OffscreenCanvas(w, h);
    const g = c.getContext('2d', { colorSpace: 'srgb' }) as OffscreenCanvasRenderingContext2D;
    g.putImageData(new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, w, h, { colorSpace: 'srgb' }), 0, 0);
    blob = await c.convertToBlob({ type, quality });
  } catch {
    throw new Error(`Este navegador no pudo codificar ${format.toUpperCase()} de ${((w * h) / 1e6).toFixed(0)} MP. Probá con PNG (sin límite de tamaño) o una ampliación menor.`);
  }
  if (blob.type !== type) throw new Error(`Este navegador no puede guardar ${format.toUpperCase()}. Elegí JPEG o PNG.`);
  return new Uint8Array(await blob.arrayBuffer());
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  try {
    switch (msg.type) {
      case 'init': {
        caps = await detectCaps(!!msg.forceWasm);
        store = new ModelStore(msg.base);
        await store.loadManifest();
        runner = null;
        post({ type: 'ready', caps, encode: await encodeCaps(), runtime: store.runtime![caps.backend] });
        break;
      }
      case 'load': {
        cancelled = false;
        const t0 = performance.now();
        const { img, srcW, srcH, reduced } = await decode(msg.bytes, !!msg.lite);
        const u8 = new Uint8Array(msg.bytes);
        const jq = parseJpeg(u8).quality;
        // diagnóstico inicial sin rostros (el detector se descarga solo con permiso)
        const diag = diagnose(img, { jpegQuality: jq, faces: [] });
        current = { img, jpegQuality: jq, diag, facesDone: false, exif: extractExif(u8) };
        // vista previa liviana (≤ 3 MP) para mostrar la foto antes de procesarla
        const k = Math.min(1, Math.sqrt(3e6 / (img.w * img.h)));
        const pv = toRGBA(k < 1 ? resize(img, Math.max(1, Math.round(img.w * k)), Math.max(1, Math.round(img.h * k)), 'lanczos3') : img, false);
        const pb = pv.data.buffer as ArrayBuffer;
        post({ type: 'loaded', w: img.w, h: img.h, srcW, srcH, reduced, hasExif: !!current.exif, diag, ms: performance.now() - t0, preview: { w: pv.w, h: pv.h, rgba: pb } }, [pb]);
        break;
      }
      case 'plan': {
        // si el motor y el detector ya están guardados, detectar caras ahora (es rápido): el plan y el aviso de
        // descarga ya saben si hace falta el restaurador de caras
        if (!current!.facesDone && !msg.opts.classicOnly && (runner || !(await store!.pending([RUNTIME_ID, 'yunet'], caps!)).length)) await facesNow();
        const plan = planFor(msg.opts);
        const ids = msg.opts.classicOnly ? [] : [...(runner ? [] : [RUNTIME_ID]), ...(current!.facesDone ? [] : ['yunet']), ...plan.models];
        const pending = ids.length ? await store!.pending(ids, caps!) : [];
        post({ type: 'plan', plan, pending, estimate: estimateSeconds(plan, current!.diag) });
        break;
      }
      case 'faces': {
        if (!current!.facesDone) await facesNow();
        post({ type: 'facesDone' });
        break;
      }
      case 'process': {
        cancelled = false;
        const opts: EnhanceOptions = msg.opts;
        const t0 = performance.now();
        const r = opts.classicOnly ? null : await ensureRunner();
        if (r && !current!.facesDone) {
          post({ type: 'progress', stage: 'Detectando rostros', fraction: 0 });
          const faces = await detectFaces(current!.img, r);
          current!.diag = diagnose(current!.img, { jpegQuality: current!.jpegQuality, faces });
          current!.facesDone = true;
          post({ type: 'diag', diag: current!.diag });
        }
        const plan = planFor(opts);
        const est = estimateSeconds(plan, current!.diag);
        const tStart = performance.now();
        let cloud: Img | undefined;
        if (plan.cloud) cloud = await cloudStep(plan.cloud, msg.cloudToken as string | undefined);
        const res = await enhance(current!.img, current!.diag, plan, {
          runner: r,
          cancelled: () => cancelled,
          progress: (stage, fraction, detail) => {
            const el = (performance.now() - tStart) / 1000;
            // ETA: estimación inicial al principio, luego la velocidad observada
            const eta = fraction > 0.05 ? (el / fraction) * (1 - fraction) : Math.max(0, est - el);
            post({ type: 'progress', stage, fraction, detail, eta });
          },
        }, cloud);
        const orig = upscaleOriginal(current!.img, plan.outW, plan.outH);
        post(
          { type: 'result', w: plan.outW, h: plan.outH, rgba: res.rgba.data.buffer, orig: orig.data.buffer, plan, diag: current!.diag, timings: { ...res.timings, wall: performance.now() - t0 }, backend: caps!.backend, specks: res.specks },
          [res.rgba.data.buffer, orig.data.buffer],
        );
        break;
      }
      case 'export': {
        // Recibe los búferes (transferidos, sin copia), mezcla a la intensidad elegida, codifica y los devuelve.
        const { intensity, format, quality, keepExif, stripGps } = msg;
        let { w, h } = msg as { w: number; h: number };
        const res = new Uint8ClampedArray(msg.rgba as ArrayBuffer);
        const orig = new Uint8ClampedArray(msg.orig as ArrayBuffer);
        post({ type: 'progress', stage: 'Preparando archivo', fraction: 0 });
        let mixed = intensity >= 0.999 ? res : blendLinear({ w, h, data: orig }, { w, h, data: res }, intensity).data;
        const fit = msg.fit as { side: number; mp: number } | undefined;
        if (fit) {
          const k = Math.min(1, fit.side / Math.max(w, h), Math.sqrt((fit.mp * 1e6) / (w * h)));
          if (k < 1) {
            post({ type: 'progress', stage: 'Ajustando el tamaño', fraction: 0.3 });
            const nw = Math.max(1, Math.round(w * k)), nh = Math.max(1, Math.round(h * k));
            mixed = toRGBA(resize(fromRGBA({ w, h, data: mixed }), nw, nh, 'lanczos3')).data;
            w = nw;
            h = nh;
          }
        }
        let bytes = await encode(mixed, w, h, format, quality);
        let exifWritten = false;
        if (keepExif && current?.exif) {
          const tiff = sanitizeExif(current.exif, { width: w, height: h, stripGps });
          if (tiff) {
            bytes = format === 'jpeg' ? injectJpeg(bytes, tiff) : format === 'png' ? injectPng(bytes, tiff) : injectWebp(bytes, tiff, w, h);
            exifWritten = true;
          }
        }
        const out = bytes.byteOffset === 0 && bytes.buffer.byteLength === bytes.length ? bytes : bytes.slice();
        const outBuf = out.buffer as ArrayBuffer;
        post({ type: 'exported', bytes: outBuf, mime: `image/${format}`, exifWritten, rgba: res.buffer, orig: orig.buffer }, [outBuf, res.buffer, orig.buffer]);
        break;
      }
      case 'cancel':
        cancelled = true;
        abort?.abort();
        break;
      case 'cacheInfo':
        post({ type: 'cacheInfo', ...(await store!.cacheInfo()) });
        break;
      case 'clearCache':
        await runner?.release();
        runner = null;
        await store!.clear();
        post({ type: 'cacheInfo', ...(await store!.cacheInfo()) });
        break;
      case 'analyzeFull': {
        // usado por los tests: diagnóstico con rostros
        const r = await ensureRunner();
        const d = await analyze(current!.img, current!.jpegQuality, { runner: r, progress: () => {}, cancelled: () => false });
        current!.diag = d;
        current!.facesDone = true;
        post({ type: 'diag', diag: d });
        break;
      }
    }
  } catch (e) {
    if (e instanceof CancelledError) post({ type: 'cancelled' });
    else {
      const err = e as Error;
      const oom = /memory|allocation|Array buffer|RangeError/i.test(String(err?.message ?? err));
      post({ type: 'error', message: oom ? 'No hay memoria suficiente para procesar esta foto en este equipo. Activá el "modo liviano" o elegí una ampliación menor.' : String(err?.message ?? err), detail: String(err?.stack ?? ''), during: msg.type });
    }
  }
};
