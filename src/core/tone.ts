import type { Diagnosis, FineSettings, Img, Preset, ToneParams } from './types';
import { resize } from './image';
import { guidedCoefs, percentiles } from './filters';
import { linToOklab, lumLin, oklabToLin, skinWeight, toLinear, toSrgb } from './color';
import { faceMaskAt } from './faces';
import type { FaceBox } from './types';

const PRESET_GAIN: Record<Preset, number> = { natural: 0.65, equilibrado: 0.9, maximo: 1.15 };

/** Parámetros neutros: el ajuste tonal no modifica la imagen (para medir solo la restauración). */
export function neutralTone(): ToneParams {
  return { wbGains: [1, 1, 1], exposureGain: 1, blackPoint: 0, whitePoint: 1, compress: 1, shadowLift: 0, highlightRecover: 0,
    clarityMid: 0, clarityFine: 0, contrast: 0, vibrance: 0, baseRadiusFrac: 0.035, levels: 0 };
}

export function makeToneParams(diag: Diagnosis, preset: Preset, fine: FineSettings): ToneParams {
  const P = PRESET_GAIN[preset];
  const lc = diag.dynamicRange.lowContrast;
  const ev = diag.exposure.evOffset;
  const g = diag.color.gains;
  const cs = Math.min(1.5, fine.color);
  // ganancias de balance de blancos escaladas por el preset y el ajuste fino de color
  const wbScale = Math.min(1, 0.75 * P) * Math.min(1.3, fine.color);
  const wb: [number, number, number] = [1 + (g[0] - 1) * wbScale, 1, 1 + (g[2] - 1) * wbScale];
  return {
    wbGains: wb,
    exposureGain: Math.pow(2, ev * Math.min(1, 0.85 * P)),
    blackPoint: 0, // se calcula sobre el proxy en prepareTone
    whitePoint: 1,
    compress: 1,
    shadowLift: Math.min(0.6, (0.15 + 0.25 * Math.max(0, diag.dynamicRange.stops - 7) / 4) * P),
    highlightRecover: Math.min(0.6, (0.2 + 2 * diag.exposure.clipHigh) * P),
    clarityMid: (0.1 + 0.25 * lc) * P * fine.clarity,
    clarityFine: 0.04 * P * fine.clarity,
    contrast: (0.1 + 0.3 * lc) * P,
    vibrance: (0.1 + 0.12 * lc) * P * cs,
    baseRadiusFrac: 0.035,
    levels: Math.min(1, lc * 1.3 + (diag.exposure.p99 < 0.6 ? 0.4 : 0)),
  };
}

/** Contexto tonal: coeficientes del filtro guiado (capa base) calculados en un proxy, más estadísticos globales. */
export interface ToneCtx {
  p: ToneParams;
  pw: number;
  ph: number;
  coarseA: Float32Array;
  coarseB: Float32Array;
  midA: Float32Array;
  midB: Float32Array;
  anchor: number; // log2 de la luminancia mediana (tras exposición)
  compress: number;
  shadowKnee: number;
  highlightKnee: number;
  faces: FaceBox[];
}

const EPS = 1 / 4096;
const log2 = Math.log2;

/** Aplica balance de blancos, exposición y niveles a un píxel lineal (in place sobre el arreglo de 3). */
function preTone(p: ToneParams, rgb: number[]): void {
  const g = p.exposureGain;
  const bp = p.blackPoint;
  const sc = 1 / Math.max(0.2, p.whitePoint - bp);
  for (let c = 0; c < 3; c++) rgb[c] = Math.max(0, (rgb[c] * p.wbGains[c] * g - bp) * sc);
}

/** Prepara el contexto tonal a partir de una versión reducida y limpia de la imagen (sRGB). */
export function prepareTone(src: Img, p: ToneParams, faces: FaceBox[], night: boolean): ToneCtx {
  const s = Math.min(1, Math.sqrt(600000 / (src.w * src.h)));
  const P = s < 1 ? resize(src, Math.max(8, Math.round(src.w * s)), Math.max(8, Math.round(src.h * s)), 'lanczos3') : src;
  const n = P.w * P.h;
  const L = new Float32Array(n);
  const Ylin = new Float32Array(n);
  const rgb = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    rgb[0] = toLinear(P.d[i]);
    rgb[1] = toLinear(P.d[n + i]);
    rgb[2] = toLinear(P.d[2 * n + i]);
    for (let c = 0; c < 3; c++) rgb[c] *= p.wbGains[c] * p.exposureGain;
    Ylin[i] = lumLin(rgb[0], rgb[1], rgb[2]);
  }
  // Niveles automáticos suaves: negro en p0.1 (solo si hay velo) y blanco en p99.9 (solo si falta brillo)
  const [b01, w999] = percentiles(Ylin, [0.001, 0.999], 0, 2, 16384);
  const pp = { ...p };
  const lv = p.levels;
  pp.blackPoint = b01 > 0.003 ? Math.min(0.06, b01 * 0.8) * Math.max(0.4, lv) : 0;
  pp.whitePoint = !night && w999 < 0.85 ? 1 - lv * (1 - Math.max(0.6, w999 / 0.95)) : 1;
  const sc = 1 / Math.max(0.2, pp.whitePoint - pp.blackPoint);
  for (let i = 0; i < n; i++) {
    const y = Math.max(0, (Ylin[i] - pp.blackPoint) * sc);
    L[i] = log2(y + EPS);
  }
  const diag = Math.hypot(P.w, P.h);
  const rc = Math.max(2, Math.round(p.baseRadiusFrac * diag));
  const rm = Math.max(1, Math.round(0.01 * diag));
  const coarse = guidedCoefs(L, P.w, P.h, rc, 0.3);
  const mid = guidedCoefs(L, P.w, P.h, rm, 0.05);
  const base = new Float32Array(n);
  for (let i = 0; i < n; i++) base[i] = coarse.a[i] * L[i] + coarse.b[i];
  const [b01l, b50, b99] = percentiles(base, [0.01, 0.5, 0.99], -13, 1, 8192);
  const dr = b99 - b01l;
  // Compresión de rango de la capa base solo si supera ~7 pasos.
  const neutral = p.levels === 0 && p.contrast === 0 && p.shadowLift === 0 && p.highlightRecover === 0 && p.clarityMid === 0;
  if (neutral) {
    pp.blackPoint = 0;
    pp.whitePoint = 1;
  }
  const compress = neutral ? 1 : Math.max(0.7, Math.min(1, 7.5 / Math.max(dr, 1e-3)));
  return {
    p: pp, pw: P.w, ph: P.h,
    coarseA: coarse.a, coarseB: coarse.b, midA: mid.a, midB: mid.b,
    anchor: b50, compress,
    shadowKnee: Math.min(b50 - 1.2, log2(0.04)),
    highlightKnee: Math.max(b50 + 1.5, log2(0.5)),
    faces,
  };
}

function bilinear(arr: Float32Array, w: number, h: number, x: number, y: number): number {
  x = Math.min(w - 1, Math.max(0, x));
  y = Math.min(h - 1, Math.max(0, y));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const a = arr[y0 * w + x0] + fx * (arr[y0 * w + x1] - arr[y0 * w + x0]);
  const b = arr[y1 * w + x0] + fx * (arr[y1 * w + x1] - arr[y1 * w + x0]);
  return a + fy * (b - a);
}

/**
 * Aplica el ajuste tonal y de color a una franja (sRGB in/out) cuya primera fila es `yOff`
 * en una imagen de salida de W×H. `sx` = escala salida/entrada (para la máscara de rostros).
 */
export function applyTone(strip: Img, yOff: number, W: number, H: number, ctx: ToneCtx, sx: number): void {
  const { w, h, d } = strip;
  const n = w * h;
  const p = ctx.p;
  const rgb = [0, 0, 0];
  const lab = [0, 0, 0];
  const kx = ctx.pw / W, ky = ctx.ph / H;
  const sc = 1 / Math.max(0.2, p.whitePoint - p.blackPoint);
  for (let y = 0; y < h; y++) {
    const Y = yOff + y;
    const py = (Y + 0.5) * ky - 0.5;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      rgb[0] = toLinear(d[i]);
      rgb[1] = toLinear(d[n + i]);
      rgb[2] = toLinear(d[2 * n + i]);
      preTone(p, rgb);
      void sc;
      const yl = lumLin(rgb[0], rgb[1], rgb[2]);
      const l = log2(yl + EPS);
      const px = (x + 0.5) * kx - 0.5;
      const lb = bilinear(ctx.coarseA, ctx.pw, ctx.ph, px, py) * l + bilinear(ctx.coarseB, ctx.pw, ctx.ph, px, py);
      const lm = bilinear(ctx.midA, ctx.pw, ctx.ph, px, py) * l + bilinear(ctx.midB, ctx.pw, ctx.ph, px, py);
      // capa base: compresión de rango + sombras + luces
      let b = ctx.anchor + (lb - ctx.anchor) * ctx.compress;
      if (b < ctx.shadowKnee) b += p.shadowLift * 0.6 * (ctx.shadowKnee - b) * Math.min(1, (ctx.shadowKnee - b) / 2);
      if (b > ctx.highlightKnee) b = ctx.highlightKnee + (b - ctx.highlightKnee) * (1 - 0.5 * p.highlightRecover);
      const face = ctx.faces.length ? faceMaskAt(ctx.faces, x, Y, sx) : 0;
      const cm = p.clarityMid * (1 - 0.6 * face);
      const cf = p.clarityFine * (1 - 0.8 * face);
      // las sombras muy profundas reciben menos claridad (evita amplificar ruido)
      const shadowAtt = Math.min(1, Math.max(0, (l + 9) / 3));
      const lOut = b + (lm - lb) * (1 + cm * shadowAtt) + (l - lm) * (1 + cf * shadowAtt);
      let ratio = (Math.pow(2, lOut) - EPS) / Math.max(yl, EPS);
      if (!(ratio > 0)) ratio = 0;
      if (yl < 1e-5) ratio = 1;
      ratio = Math.min(ratio, 16);
      let r = rgb[0] * ratio, g = rgb[1] * ratio, bb = rgb[2] * ratio;
      // curva S suave en dominio perceptual
      let ylin = lumLin(r, g, bb);
      if (p.contrast > 0 && ylin > 0) {
        const v = toSrgb(Math.min(1, ylin));
        const v2 = v + p.contrast * 4 * (v - 0.5) * v * (1 - v) * 0.5;
        const target = toLinear(Math.min(1, Math.max(0, v2)));
        const k = target / ylin;
        r *= k; g *= k; bb *= k;
        ylin = target;
      }
      // vibrance en OKLab con protección de piel y rostros
      if (p.vibrance > 0) {
        linToOklab(Math.max(0, r), Math.max(0, g), Math.max(0, bb), lab);
        const C = Math.hypot(lab[1], lab[2]);
        if (C > 1e-4) {
          const skin = skinWeight(lab[0], lab[1], lab[2]);
          const prot = 1 - 0.75 * Math.max(skin, face * 0.6);
          const k = 1 + p.vibrance * prot * Math.max(0, 1 - C / 0.22);
          oklabToLin(lab[0], lab[1] * k, lab[2] * k, rgb);
          r = rgb[0]; g = rgb[1]; bb = rgb[2];
        }
      }
      // recorte suave de luces: desatura hacia la luminancia en vez de cortar canales
      const mx = Math.max(r, g, bb);
      if (mx > 1) {
        const yy = Math.min(1, lumLin(Math.max(0, r), Math.max(0, g), Math.max(0, bb)));
        const t = (mx - 1) / Math.max(mx - yy, 1e-6);
        r = r + (yy - r) * t;
        g = g + (yy - g) * t;
        bb = bb + (yy - bb) * t;
      }
      d[i] = toSrgb(Math.max(0, r));
      d[n + i] = toSrgb(Math.max(0, g));
      d[2 * n + i] = toSrgb(Math.max(0, bb));
    }
  }
}
