// Restauración de rostros con CodeFormer (opcional, licencia no comercial).
// 1. Con los 5 puntos de YuNet se calcula una similitud (rotación + escala + traslación) que lleva la cara a la
//    plantilla FFHQ de 512×512 que espera el modelo.
// 2. Se recorta la cara alineada de la entrada, se restaura y se ajusta su color al del recorte original
//    (el modelo tiende a "neutralizar" la luz de la escena: la luz de color de una fiesta tiene que quedar).
// 3. Se pega en la imagen de salida con la transformación inversa y una máscara de bordes suaves.
import type { FaceBox, Img } from './types';
import type { ModelRunner } from '../ml/models';
import { gaussian } from './filters';

export const FACE_SIZE = 512;
const LUMA_SIGMA = Number((globalThis as { process?: { env?: Record<string, string> } }).process?.env?.FACE_LS ?? 6);
const CHROMA_SIGMA = Number((globalThis as { process?: { env?: Record<string, string> } }).process?.env?.FACE_CS ?? 2);
/** Plantilla de 5 puntos para caras de 512×512 (la misma que usan GFPGAN/CodeFormer vía facexlib). */
const TEMPLATE = [192.98138, 239.94708, 318.90277, 240.1936, 256.63416, 314.01935, 201.26117, 371.41043, 313.08905, 371.15118];

/** Transformación de similitud: x' = a·x − b·y + tx ; y' = b·x + a·y + ty. */
export interface Sim {
  a: number;
  b: number;
  tx: number;
  ty: number;
}

/** Ajuste por mínimos cuadrados de una similitud que lleva `src` a `dst` (pares x,y). */
export function fitSimilarity(src: number[], dst: number[]): Sim {
  const n = src.length / 2;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    sx += src[2 * i]; sy += src[2 * i + 1]; dx += dst[2 * i]; dy += dst[2 * i + 1];
  }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let num1 = 0, num2 = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const x = src[2 * i] - sx, y = src[2 * i + 1] - sy;
    const u = dst[2 * i] - dx, v = dst[2 * i + 1] - dy;
    num1 += x * u + y * v;
    num2 += x * v - y * u;
    den += x * x + y * y;
  }
  const a = num1 / den, b = num2 / den;
  return { a, b, tx: dx - (a * sx - b * sy), ty: dy - (b * sx + a * sy) };
}

export function invertSim(s: Sim): Sim {
  const d = s.a * s.a + s.b * s.b;
  const a = s.a / d, b = -s.b / d;
  return { a, b, tx: -(a * s.tx - b * s.ty), ty: -(b * s.tx + a * s.ty) };
}

const apply = (s: Sim, x: number, y: number): [number, number] => [s.a * x - s.b * y + s.tx, s.b * x + s.a * y + s.ty];

/** Muestreo bilineal de un plano con borde replicado. */
function bilinear(p: Float32Array, w: number, h: number, x: number, y: number): number {
  x = Math.min(w - 1, Math.max(0, x));
  y = Math.min(h - 1, Math.max(0, y));
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const fx = x - x0, fy = y - y0;
  const r0 = y0 * w, r1 = y1 * w;
  return (p[r0 + x0] * (1 - fx) + p[r0 + x1] * fx) * (1 - fy) + (p[r1 + x0] * (1 - fx) + p[r1 + x1] * fx) * fy;
}

/** Reduce un plano a la mitad (promedio 2×2), para no generar aliasing al achicar mucho. */
function half(p: Float32Array, w: number, h: number): Float32Array {
  const W = w >> 1, H = h >> 1;
  const o = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const i = 2 * y * w + 2 * x;
      o[y * W + x] = (p[i] + p[i + 1] + p[i + w] + p[i + w + 1]) * 0.25;
    }
  return o;
}

export interface RestoredFace {
  /** imagen → plantilla (en px de la entrada) */
  toTpl: Sim;
  /** cara restaurada (planar RGB 0..1, 512×512) y versiones reducidas (pirámide) para pegar caras chicas */
  pyr: { d: Float32Array; size: number }[];
  /** tamaño aproximado de la cara en la entrada (distancia entre ojos ×2,5) */
  size: number;
}

/** Recorta la cara alineada (planar RGB 0..1) desde la entrada. Muestrea con un prefiltro si la cara es más grande que 512. */
export function alignedCrop(img: Img, toTpl: Sim): Float32Array {
  const S = FACE_SIZE, n = img.w * img.h;
  const inv = invertSim(toTpl);
  const out = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++)
    for (let x = 0; x < S; x++) {
      const [ix, iy] = apply(inv, x + 0.5, y + 0.5);
      for (let c = 0; c < 3; c++) out[c * S * S + y * S + x] = bilinear(img.d.subarray(c * n, (c + 1) * n), img.w, img.h, ix - 0.5, iy - 0.5);
    }
  return out;
}

/**
 * Combina: luminancia (detalle) del modelo + color del original.
 * El modelo tiende a inventar color (labios pintados, piel "de estudio") y a neutralizar la luz de la escena;
 * el color sale del recorte original suavizado (el color no necesita detalle fino), la nitidez sale del modelo.
 * La luminancia de baja frecuencia (sombreado, brillo de cada zona) también sale del original.
 */
function keepOriginalColor(res: Float32Array, ref: Float32Array) {
  const S = FACE_SIZE, N = S * S;
  const Yr = new Float32Array(N), Yo = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    Yr[i] = 0.299 * res[i] + 0.587 * res[N + i] + 0.114 * res[2 * N + i];
    Yo[i] = 0.299 * ref[i] + 0.587 * ref[N + i] + 0.114 * ref[2 * N + i];
  }
  // luminancia: detalle fino del modelo + sombreado/brillo del original (así no oscurece un iris claro ni
  // cambia la luz de la cara); σ en px de la plantilla de 512
  const bR = gaussian(Yr, S, S, LUMA_SIGMA), bO = gaussian(Yo, S, S, LUMA_SIGMA);
  for (let i = 0; i < N; i++) Yr[i] = Yr[i] - bR[i] + bO[i];
  // color: del original, apenas suavizado (conserva el color de ojos y labios tal como eran)
  for (let c = 0; c < 3; c++) {
    const chroma = new Float32Array(N);
    for (let i = 0; i < N; i++) chroma[i] = ref[c * N + i] - Yo[i];
    const cb = gaussian(chroma, S, S, CHROMA_SIGMA);
    for (let i = 0; i < N; i++) res[c * N + i] = Math.min(1, Math.max(0, Yr[i] + cb[i]));
  }
}

/**
 * Restaura las caras con landmarks. `fidelity` (0..1): más alto = más parecido a la foto, menos inventado.
 * Devuelve una entrada por cara restaurada (las que no tienen landmarks o son diminutas se saltean).
 */
export async function restoreFaces(img: Img, faces: FaceBox[], runner: ModelRunner, fidelity: number, onFace?: (k: number, n: number) => void): Promise<RestoredFace[]> {
  const out: RestoredFace[] = [];
  const list = faces.filter((f) => f.lm && Math.max(f.w, f.h) >= 24);
  const S = FACE_SIZE, N = S * S;
  for (let k = 0; k < list.length; k++) {
    const f = list[k];
    const toTpl = fitSimilarity(f.lm!, TEMPLATE);
    const crop = alignedCrop(img, toTpl);
    const x = new Float32Array(3 * N);
    for (let i = 0; i < x.length; i++) x[i] = crop[i] * 2 - 1;
    const r = await runner.run('codeformer', x, [1, 3, S, S], { w: new Float32Array([fidelity]) });
    const res = new Float32Array(3 * N);
    for (let i = 0; i < res.length; i++) res[i] = Math.min(1, Math.max(0, (r.data[i] + 1) / 2));
    keepOriginalColor(res, crop);
    const pyr = [{ d: res, size: S }];
    while (pyr[pyr.length - 1].size > 32) {
      const p = pyr[pyr.length - 1], h = p.size >> 1, nd = new Float32Array(3 * h * h);
      for (let c = 0; c < 3; c++) nd.set(half(p.d.subarray(c * p.size * p.size, (c + 1) * p.size * p.size), p.size, p.size), c * h * h);
      pyr.push({ d: nd, size: h });
    }
    const eye = Math.hypot(f.lm![2] - f.lm![0], f.lm![3] - f.lm![1]);
    out.push({ toTpl, pyr, size: eye * 2.5 });
    onFace?.(k + 1, list.length);
  }
  return out;
}

/**
 * Máscara en coordenadas de plantilla: óvalo ajustado a la cara (frente a mentón, sin orejas ni fondo) con borde suave.
 * Afuera del óvalo el modelo inventa fondo y pelo; eso no se usa.
 */
function tplMask(x: number, y: number): number {
  const d = Math.hypot((x - 256) / 150, (y - 282) / 192);
  return d < 0.72 ? 1 : d > 1 ? 0 : 0.5 + 0.5 * Math.cos(((d - 0.72) / 0.28) * Math.PI);
}

/**
 * Pega las caras restauradas en una franja de la salida (S: planar W×rows que empieza en la fila y0).
 * `sx` = escala salida/entrada. `amount` 0..1 = cuánto de la cara restaurada se usa.
 */
export function pasteFaces(S: Img, y0: number, faces: RestoredFace[], sx: number, amount: number) {
  const W = S.w, rows = S.h, NS = W * rows;
  for (const f of faces) {
    // salida → plantilla: primero salida → entrada (÷sx), después entrada → plantilla
    const t = f.toTpl;
    const scaleTpl = Math.hypot(t.a, t.b) / sx; // px de plantilla por px de salida
    // nivel de pirámide: que un px de salida cubra ~1 px del nivel
    let lvl = 0;
    while (lvl + 1 < f.pyr.length && scaleTpl / 2 ** (lvl + 1) >= 1) lvl++;
    const P = f.pyr[lvl], ps = P.size, k = ps / FACE_SIZE, PN = ps * ps;
    // caja de la cara en la salida
    const inv = invertSim(t);
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const [u, v] of [[0, 0], [512, 0], [0, 512], [512, 512]]) {
      const [ix, iy] = apply(inv, u, v);
      minX = Math.min(minX, ix * sx); maxX = Math.max(maxX, ix * sx); minY = Math.min(minY, iy * sx); maxY = Math.max(maxY, iy * sx);
    }
    const xa = Math.max(0, Math.floor(minX)), xb = Math.min(W - 1, Math.ceil(maxX));
    const ya = Math.max(y0, Math.floor(minY)), yb = Math.min(y0 + rows - 1, Math.ceil(maxY));
    for (let Y = ya; Y <= yb; Y++)
      for (let X = xa; X <= xb; X++) {
        const [u, v] = apply(t, (X + 0.5) / sx, (Y + 0.5) / sx);
        const m = tplMask(u, v) * amount;
        if (m <= 0) continue;
        const i = (Y - y0) * W + X;
        for (let c = 0; c < 3; c++) {
          const val = bilinear(P.d.subarray(c * PN, (c + 1) * PN), ps, ps, u * k - 0.5, v * k - 0.5);
          S.d[c * NS + i] += m * (val - S.d[c * NS + i]);
        }
      }
  }
}
