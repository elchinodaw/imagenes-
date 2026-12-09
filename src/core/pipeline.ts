// Orquestación del pipeline: análisis → denoise → super-resolución por teselas → post-proceso por franjas.
// Memoria acotada: nunca se materializa la salida del modelo completa ni la imagen de salida en float;
// solo la salida final en RGBA8 y bloques de algunas filas.
import type { Diagnosis, EnhanceOptions, FaceBox, Img, Plan, ProgressFn, RGBA8 } from './types';
import { removeSpecks } from './specks';
import { restoreFaces, pasteFaces, type RestoredFace } from './facerestore';
import { CancelledError } from './types';
import { cropReflect, newImg, resampleRegion, resize, hash01 } from './image';
import { diagnose } from './diagnose';
import { makePlan } from './plan';
import { prepareTone, applyTone } from './tone';
import { reinjectTexture, protectFaces, sharpen, addGrain, anchorLowFreq } from './detail';
import { guidedFilter, gaussian } from './filters';
import { yunetDecode, yunetInput, YUNET_SIZE } from './faces';
import type { ModelRunner } from '../ml/models';

export interface PipelineCtx {
  runner: ModelRunner | null;
  progress: ProgressFn;
  cancelled: () => boolean;
}

export interface Timings {
  [k: string]: number;
}

function check(ctx: PipelineCtx): void {
  if (ctx.cancelled()) throw new CancelledError();
}
const now = () => performance.now();
const yieldUI = () => new Promise((r) => setTimeout(r, 0));

export async function detectFaces(img: Img, runner: ModelRunner | null): Promise<FaceBox[]> {
  if (!runner) return [];
  try {
    const { tensor, scale } = yunetInput(img);
    const out = await runner.runAll('yunet', tensor, [1, 3, YUNET_SIZE, YUNET_SIZE]);
    // descartar caras diminutas (< 16 px): no se tratan de forma especial
    return yunetDecode(out, scale).filter((f) => Math.max(f.w, f.h) >= 16);
  } catch (e) {
    console.warn('Detección de rostros no disponible:', e);
    return [];
  }
}

export async function analyze(img: Img, jpegQuality: number | null, ctx: PipelineCtx): Promise<Diagnosis> {
  ctx.progress('Analizando la foto', 0);
  const faces = await detectFaces(img, ctx.runner);
  ctx.progress('Analizando la foto', 0.5);
  const d = diagnose(img, { jpegQuality, faces });
  ctx.progress('Analizando la foto', 1);
  return d;
}

export { makePlan };

/** Ejecuta un modelo de escala `ms` sobre una tesela T×T (NCHW, lote 1 => planar) y devuelve la salida como Img. */
async function runTile(runner: ModelRunner, id: string, tile: Img, ms: number): Promise<Img> {
  const { data, dims } = await runner.run(id, tile.d, [1, 3, tile.h, tile.w]);
  const oh = dims[2], ow = dims[3];
  if (oh !== tile.h * ms || ow !== tile.w * ms) throw new Error(`Salida inesperada del modelo ${id}: ${dims.join('x')}`);
  return { w: ow, h: oh, d: data };
}

/** Denoise por teselas de tamaño fijo (SCUNet: 256). Cada píxel sale de exactamente una tesela, con contexto `m`. */
async function denoiseTiled(D0: Img, runner: ModelRunner, id: string, T: number, m: number, strength: number, ctx: PipelineCtx, onTile: (k: number, n: number) => void): Promise<Img> {
  const C = T - 2 * m;
  const nx = Math.ceil(D0.w / C), ny = Math.ceil(D0.h / C);
  const out = newImg(D0.w, D0.h);
  const N = D0.w * D0.h;
  let k = 0;
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      check(ctx);
      const x0 = i * C, y0 = j * C;
      const t = cropReflect(D0, x0 - m, y0 - m, T, T);
      const r = await runTile(runner, id, t, 1);
      const cw = Math.min(C, D0.w - x0), ch = Math.min(C, D0.h - y0);
      for (let c = 0; c < 3; c++)
        for (let y = 0; y < ch; y++)
          for (let x = 0; x < cw; x++) {
            const di = c * N + (y0 + y) * D0.w + x0 + x;
            const v = r.d[c * T * T + (y + m) * T + x + m];
            out.d[di] = D0.d[di] + strength * (v - D0.d[di]);
          }
      onTile(++k, nx * ny);
      await yieldUI();
    }
  return out;
}

/**
 * Devolución de textura del residuo del denoise (contracción de Wiener local sobre la luminancia).
 * r = entrada − denoise. Si la energía local de r supera claramente la del ruido (σ²), lo quitado era textura
 * (pasto, piedra, poros) y se devuelve; donde r tiene energía de ruido, se descarta. La croma no se devuelve.
 */
export function returnResidualTexture(D0: Img, D: Img, sigma01: number, k = 1.6): void {
  const { w, h } = D;
  const n = w * h;
  const r = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    r[i] = 0.2126 * (D0.d[i] - D.d[i]) + 0.7152 * (D0.d[n + i] - D.d[n + i]) + 0.0722 * (D0.d[2 * n + i] - D.d[2 * n + i]);
  }
  const e2 = new Float32Array(n);
  for (let i = 0; i < n; i++) e2[i] = r[i] * r[i];
  const E = gaussian(e2, w, h, 1.5);
  const nv = k * sigma01 * sigma01;
  for (let i = 0; i < n; i++) {
    const g = E[i] > 1e-9 ? Math.max(0, (E[i] - nv) / E[i]) : 0;
    const v = g * r[i];
    D.d[i] += v;
    D.d[n + i] += v;
    D.d[2 * n + i] += v;
  }
}

/** Denoise clásico: filtro guiado (luminancia suave, crominancia fuerte guiada por la luminancia). */
export function denoiseClassic(D0: Img, sigma: number, strength: number): Img {
  const { w, h } = D0;
  const n = w * h;
  const s = sigma / 255;
  const Y = new Float32Array(n), Cb = new Float32Array(n), Cr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = D0.d[i], g = D0.d[n + i], b = D0.d[2 * n + i];
    Y[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Cb[i] = b - Y[i];
    Cr[i] = r - Y[i];
  }
  const Yf = guidedFilter(Y, Y, w, h, 2, (2.2 * s) ** 2 + 1e-6);
  const Cbf = guidedFilter(Yf, Cb, w, h, 4, (3 * s) ** 2 + 1e-5);
  const Crf = guidedFilter(Yf, Cr, w, h, 4, (3 * s) ** 2 + 1e-5);
  const out = newImg(w, h);
  const ks = strength;
  for (let i = 0; i < n; i++) {
    const y = Y[i] + ks * 0.8 * (Yf[i] - Y[i]);
    const cb = Cb[i] + ks * (Cbf[i] - Cb[i]);
    const cr = Cr[i] + ks * (Crf[i] - Cr[i]);
    const r = cr + y, b = cb + y;
    const g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    out.d[i] = r;
    out.d[n + i] = g;
    out.d[2 * n + i] = b;
  }
  return out;
}

/** Límites de filas/columnas de salida asignadas a cada núcleo de tesela (asignación única, sin mezcla). */
function bounds(count: number, C: number, scaleOut: number, total: number): number[] {
  const b: number[] = [];
  for (let k = 0; k <= count; k++) b.push(k === count ? total : Math.min(total, Math.max(0, Math.ceil(k * C * scaleOut - 0.5))));
  return b;
}

/**
 * Radio del anclaje de colores al original en modo Ultra. El modelo generativo aporta estructura hasta ~2 px de
 * entrada (8 px de salida a x4): anclar por debajo de eso borraba parte de ese detalle. Solo se anclan tono y color
 * de zonas grandes.
 */
function cloudAnchor(tx: number): number {
  const env = (globalThis as { process?: { env?: Record<string, string> } }).process?.env?.ANCHOR;
  return env ? Number(env) : 3 * tx;
}

export interface EnhanceResult {
  rgba: RGBA8;
  timings: Timings;
  /** Motas de polvo quitadas (0 si no se detectó polvo). */
  specks: number;
}

/**
 * Ejecuta el plan. `img` es la entrada completa (sRGB float).
 * Devuelve la imagen mejorada al 100% de intensidad (la mezcla con el original se hace aparte).
 */
/** `cloud`: en modo Ultra, la imagen ya ampliada por la nube (cualquier tamaño; se lleva a outW×outH). */
export async function enhance(img: Img, diag: Diagnosis, plan: Plan, ctx: PipelineCtx, cloud?: Img): Promise<EnhanceResult> {
  const T0 = now();
  const timings: Timings = {};
  const W = plan.outW, H = plan.outH;
  const sx = W / img.w; // escala salida/entrada (para rostros)
  const sigma = Math.max(diag.noise.sigma, diag.noise.chroma * 0.6);

  // ---- 0. motas de polvo (sobre la entrada: así la reinyección de textura tampoco las devuelve) ----
  let specks = 0;
  if (plan.despeckle) {
    const r = removeSpecks(img, { noiseSigma: sigma, faces: diag.faces });
    if (r.applied) {
      img = r.img;
      specks = r.count;
    }
  }

  // ---- 1. prescala ----
  let D0 = img;
  if (plan.preScale < 0.999) D0 = resize(img, Math.max(1, Math.round(img.w * plan.preScale)), Math.max(1, Math.round(img.h * plan.preScale)), 'lanczos3');
  // Original de referencia (para mezcla de textura): la entrada, reducida solo si era enorme.
  const inScale = Math.min(1, plan.outScale < 1 ? plan.outScale : 1);
  const O = inScale < 0.999 ? resize(img, Math.round(img.w * inScale), Math.round(img.h * inScale), 'lanczos3') : img;
  check(ctx);

  // ---- 2. denoise ----
  const wDen = plan.denoise.kind === 'scunet' ? 0.35 : 0.03;
  let D = D0;
  const t1 = now();
  if (plan.denoise.kind === 'scunet' && ctx.runner) {
    D = await denoiseTiled(D0, ctx.runner, 'scunet-real', 256, 32, plan.denoise.strength, ctx, (k, n) => ctx.progress('Quitando ruido con IA', (k / n) * wDen, `parte ${k} de ${n}`));
    // el ruido en D0 escala con la prescala (promediar reduce σ)
    returnResidualTexture(D0, D, (sigma / 255) * Math.max(0.5, plan.preScale), 1.6);
  } else if (plan.denoise.kind === 'classic') {
    ctx.progress('Reduciendo ruido', 0);
    D = denoiseClassic(D0, sigma * plan.preScale ** 0.5, plan.denoise.strength);
  }
  timings.denoise = now() - t1;
  check(ctx);

  // ---- 2b. caras (CodeFormer sobre la entrada; se pegan después, a la resolución de salida) ----
  let restored: RestoredFace[] = [];
  if (plan.faceRestore && ctx.runner) {
    const t = now();
    // sobre la versión limpia si no hubo prescala (mismas coordenadas que la entrada); si no, sobre la entrada
    const src = D.w === img.w ? D : img;
    restored = await restoreFaces(src, diag.faces, ctx.runner, plan.faceRestore.fidelity, (k, n) => ctx.progress('Mejorando caras con IA', wDen, `cara ${k} de ${n}`));
    timings.faces = now() - t;
    check(ctx);
  }

  // ---- 3. contexto tonal (sobre la versión limpia) ----
  const night = diag.exposure.p50 < 0.22 && diag.exposure.p99 > 0.7;
  const tctx = prepareTone(D, plan.tone, diag.faces, night);

  // ---- 4. SR por filas de teselas + post-proceso por franjas ----
  if (plan.sr.kind === 'cloud' && !cloud) throw new Error('Falta la imagen de la nube (modo Ultra).');
  const noTiles = plan.sr.kind === 'bicubic' || plan.sr.kind === 'cloud';
  const ms = noTiles ? 1 : plan.sr.modelScale;
  const T = noTiles ? 256 : plan.sr.tile;
  const m = noTiles ? 0 : plan.sr.margin;
  const C = T - 2 * m;
  const tx = W / D.w, ty = H / D.h;
  const nx = Math.ceil(D.w / C), ny = Math.ceil(D.h / C);
  const xb = bounds(nx, C, tx, W), yb = bounds(ny, C, ty, H);
  const exact = ms > 1 && W === D.w * ms && H === D.h * ms;
  const out: RGBA8 = { w: W, h: H, data: new Uint8ClampedArray(W * H * 4) };
  const P = 24; // halo de filas para el post-proceso (>= 3σ del filtro más ancho)
  const blocks = new Map<number, Img>();
  const totalTiles = nx * ny;
  let doneTiles = 0;
  const t2 = now();
  let tPost = 0;

  const makeBlock = async (j: number): Promise<Img> => {
    const rows = yb[j + 1] - yb[j];
    const blk = newImg(W, rows);
    if (rows <= 0) return blk;
    if (cloud && plan.sr.kind === 'cloud') {
      doneTiles += nx;
      return resampleRegion(cloud, 0, 0, cloud.w, cloud.h, W, H, 0, yb[j], W, rows, W >= cloud.w ? 'cubic' : 'lanczos3');
    }
    if (plan.sr.kind === 'bicubic' || !ctx.runner || !plan.sr.model) {
      const r = resampleRegion(D, 0, 0, D.w, D.h, W, H, 0, yb[j], W, rows, tx >= 1 ? 'cubic' : 'lanczos3');
      doneTiles += nx;
      return r;
    }
    const NB = W * rows;
    for (let i = 0; i < nx; i++) {
      check(ctx);
      const cols = xb[i + 1] - xb[i];
      if (cols <= 0) continue;
      const tile = cropReflect(D, i * C - m, j * C - m, T, T);
      const M = await runTile(ctx.runner, plan.sr.model, tile, ms);
      const ox = (i * C - m) * ms, oy = (j * C - m) * ms;
      if (exact) {
        for (let c = 0; c < 3; c++)
          for (let y = 0; y < rows; y++) {
            const src = c * M.w * M.h + (yb[j] + y - oy) * M.w + (xb[i] - ox);
            blk.d.set(M.d.subarray(src, src + cols), c * NB + y * W + xb[i]);
          }
      } else {
        const r = resampleRegion(M, ox, oy, D.w * ms, D.h * ms, W, H, xb[i], yb[j], cols, rows, 'lanczos3');
        for (let c = 0; c < 3; c++)
          for (let y = 0; y < rows; y++) blk.d.set(r.d.subarray(c * cols * rows + y * cols, c * cols * rows + (y + 1) * cols), c * NB + y * W + xb[i]);
      }
      doneTiles++;
      ctx.progress(`${plan.outScale >= 1.5 ? 'Ampliando' : 'Mejorando la nitidez'} con IA${plan.sr.kind === 'esrgan' ? ' (alta calidad)' : ''}`, wDen + (1 - wDen) * (doneTiles / totalTiles) * 0.92, `parte ${doneTiles} de ${totalTiles}`);
      await yieldUI();
    }
    return blk;
  };

  const post = (j: number) => {
    const tp = now();
    const cur = blocks.get(j)!;
    const prev = blocks.get(j - 1);
    const next = blocks.get(j + 1);
    const pa = prev ? Math.min(P, prev.h) : 0;
    const pb = next ? Math.min(P, next.h) : 0;
    const rows = cur.h + pa + pb;
    const y0 = yb[j] - pa;
    const S = newImg(W, rows);
    const N = W * rows;
    for (let c = 0; c < 3; c++) {
      if (prev && pa) S.d.set(prev.d.subarray(c * W * prev.h + (prev.h - pa) * W, (c + 1) * W * prev.h), c * N);
      S.d.set(cur.d.subarray(c * W * cur.h, (c + 1) * W * cur.h), c * N + pa * W);
      if (next && pb) S.d.set(next.d.subarray(c * W * next.h, c * W * next.h + pb * W), c * N + (pa + cur.h) * W);
    }
    const Oup = resampleRegion(O, 0, 0, O.w, O.h, W, H, 0, y0, W, rows, W >= O.w ? 'cubic' : 'lanczos3');
    const Cup = resampleRegion(D, 0, 0, D.w, D.h, W, H, 0, y0, W, rows, tx >= 1 ? 'cubic' : 'lanczos3');
    if (plan.sr.kind !== 'bicubic') {
      anchorLowFreq(S, Cup, plan.sr.kind === 'cloud' ? cloudAnchor(tx) : Math.min(7, 1.1 * tx + 1));
      if (plan.srMix < 1) for (let i = 0; i < S.d.length; i++) S.d[i] = Cup.d[i] + plan.srMix * (S.d[i] - Cup.d[i]);
    }
    reinjectTexture(S, Oup, {
      amount: plan.texture,
      noiseSigma: (sigma / 255) * (W / O.w > 1.5 ? 0.6 : 1),
      hpSigma: Math.max(1, 0.9 * Math.min(2.5, W / O.w)),
    });
    if (plan.faceProtect > 0 && diag.faces.length) protectFaces(S, Cup, diag.faces, y0, sx, plan.faceProtect);
    if (restored.length) pasteFaces(S, y0, restored, sx, plan.faceRestore!.amount);
    applyTone(S, y0, W, H, tctx, sx);
    const residual = (sigma / 255) * (plan.denoise.kind === 'none' ? 0.6 : 0.25) * Math.min(1, D.w / W + 0.3);
    sharpen(S, { amount: plan.sharpen.amount, radius: plan.sharpen.radius, noiseSigma: residual, faces: diag.faces, sx, yOff: y0 });
    addGrain(S, plan.grain, y0);
    // escribir filas centrales con tramado
    const d = out.data;
    for (let y = 0; y < cur.h; y++) {
      const Y = yb[j] + y;
      const sy = (pa + y) * W;
      for (let x = 0; x < W; x++) {
        const i = sy + x;
        const o = 4 * (Y * W + x);
        const t = (hash01(x, Y, 7) + hash01(x, Y, 13) - 1) * 0.5;
        d[o] = S.d[i] * 255 + t;
        d[o + 1] = S.d[N + i] * 255 + t;
        d[o + 2] = S.d[2 * N + i] * 255 + t;
        d[o + 3] = 255;
      }
    }
    tPost += now() - tp;
  };

  for (let j = 0; j < ny; j++) {
    blocks.set(j, await makeBlock(j));
    if (j >= 1) {
      post(j - 1);
      blocks.delete(j - 2);
    }
    if (noTiles) ctx.progress(cloud ? 'Pegando caras y ajustando' : 'Ampliando y ajustando', (j + 1) / ny);
    check(ctx);
  }
  post(ny - 1);
  blocks.clear();
  timings.srAndPost = now() - t2;
  timings.post = tPost;
  timings.total = now() - T0;
  ctx.progress('Listo', 1);
  return { rgba: out, timings, specks };
}

/** Mezcla final controlada por la intensidad, en luz lineal: orig (ya ampliado al tamaño de salida) ↔ resultado. */
/**
 * Mezcla original ↔ resultado en luz lineal (lo mismo que hace el deslizador de intensidad en pantalla).
 * Usa tablas: 256 entradas sRGB→lineal y 65536 lineal→sRGB 8 bits (error < 0,5 niveles), así 36 MP tardan < 1 s.
 */
export function blendLinear(orig: RGBA8, res: RGBA8, t: number, out?: Uint8ClampedArray): RGBA8 {
  const o = out ?? new Uint8ClampedArray(res.data.length);
  const { toLin, toS } = blendLuts();
  const a = orig.data, b = res.data;
  for (let i = 0; i < b.length; i += 4) {
    for (let c = i; c < i + 3; c++) {
      const la = toLin[a[c]];
      const v = la + t * (toLin[b[c]] - la);
      o[c] = toS[v <= 0 ? 0 : v >= 1 ? 65535 : (v * 65535 + 0.5) | 0];
    }
    o[i + 3] = 255;
  }
  return { w: res.w, h: res.h, data: o };
}
let LUTS: { toLin: Float32Array; toS: Uint8Array } | null = null;
function blendLuts() {
  if (!LUTS) {
    const toLin = new Float32Array(256);
    for (let i = 0; i < 256; i++) toLin[i] = i / 255 <= 0.04045 ? i / 255 / 12.92 : Math.pow((i / 255 + 0.055) / 1.055, 2.4);
    const toS = new Uint8Array(65536);
    for (let i = 0; i < 65536; i++) {
      const v = i / 65535;
      toS[i] = Math.round((v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055) * 255);
    }
    LUTS = { toLin, toS };
  }
  return LUTS;
}

export function upscaleOriginal(img: Img, W: number, H: number): RGBA8 {
  const r = W === img.w && H === img.h ? img : resize(img, W, H, W >= img.w ? 'cubic' : 'lanczos3');
  const n = W * H;
  const data = new Uint8ClampedArray(4 * n);
  for (let i = 0; i < n; i++) {
    data[4 * i] = r.d[i] * 255;
    data[4 * i + 1] = r.d[n + i] * 255;
    data[4 * i + 2] = r.d[2 * n + i] * 255;
    data[4 * i + 3] = 255;
  }
  return { w: W, h: H, data };
}

export type { EnhanceOptions };
