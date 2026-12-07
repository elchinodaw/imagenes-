import type { Img, Plane, RGBA8 } from './types';

export function newImg(w: number, h: number): Img {
  return { w, h, d: new Float32Array(3 * w * h) };
}
export function newPlane(w: number, h: number): Plane {
  return { w, h, d: new Float32Array(w * h) };
}
export function channel(img: Img, c: number): Float32Array {
  const n = img.w * img.h;
  return img.d.subarray(c * n, (c + 1) * n);
}

/** RGBA8 (sRGB) -> planar float sRGB [0,1]. */
export function fromRGBA(src: RGBA8): Img {
  const { w, h, data } = src;
  const out = newImg(w, h);
  const n = w * h;
  const d = out.d;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    d[i] = data[j] / 255;
    d[n + i] = data[j + 1] / 255;
    d[2 * n + i] = data[j + 2] / 255;
  }
  return out;
}

/** Planar float sRGB -> RGBA8, con tramado (dither) triangular para evitar bandas en cielos. */
export function toRGBA(img: Img, dither = true, seed = 0): RGBA8 {
  const { w, h, d } = img;
  const n = w * h;
  const data = new Uint8ClampedArray(4 * n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const j = 4 * i;
      const t = dither ? tpdf(x, y + seed) : 0;
      data[j] = d[i] * 255 + t;
      data[j + 1] = d[n + i] * 255 + t;
      data[j + 2] = d[2 * n + i] * 255 + t;
      data[j + 3] = 255;
    }
  }
  return { w, h, data };
}

/** Hash entero -> [0,1). Determinista por coordenada: el resultado no depende de la tesela/franja. */
export function hash01(x: number, y: number, s = 0): number {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(s | 0, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
/** Ruido triangular en [-1,1) * 0.5 LSB. */
function tpdf(x: number, y: number): number {
  return (hash01(x, y, 7) + hash01(x, y, 13) - 1) * 0.5;
}

/** Recorte con relleno por reflexión para coordenadas fuera de la imagen. */
export function cropReflect(img: Img, x0: number, y0: number, w: number, h: number): Img {
  const out = newImg(w, h);
  const n = img.w * img.h;
  const m = w * h;
  for (let y = 0; y < h; y++) {
    const sy = reflect(y0 + y, img.h);
    for (let x = 0; x < w; x++) {
      const sx = reflect(x0 + x, img.w);
      const si = sy * img.w + sx;
      const di = y * w + x;
      out.d[di] = img.d[si];
      out.d[m + di] = img.d[n + si];
      out.d[2 * m + di] = img.d[2 * n + si];
    }
  }
  return out;
}
export function reflect(i: number, n: number): number {
  if (n === 1) return 0;
  const p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return i < n ? i : p - i;
}

// ---------------- Remuestreo separable de alta calidad ----------------

export type Kernel = 'cubic' | 'lanczos3';
function kernelFn(k: Kernel): { f: (x: number) => number; support: number } {
  if (k === 'cubic') {
    // Catmull-Rom (a = -0.5): la "bicúbica" estándar
    return {
      support: 2,
      f: (x) => {
        x = Math.abs(x);
        if (x < 1) return 1.5 * x * x * x - 2.5 * x * x + 1;
        if (x < 2) return -0.5 * x * x * x + 2.5 * x * x - 4 * x + 2;
        return 0;
      },
    };
  }
  return {
    support: 3,
    f: (x) => {
      x = Math.abs(x);
      if (x < 1e-8) return 1;
      if (x >= 3) return 0;
      const px = Math.PI * x;
      return (3 * Math.sin(px) * Math.sin(px / 3)) / (px * px);
    },
  };
}

interface Weights {
  start: Int32Array;
  len: number;
  w: Float32Array; // dst * len
}
/** Pesos de remuestreo 1D. Al reducir, el núcleo se ensancha (antialias). `offset` desplaza el origen en el destino. */
function weights1D(srcN: number, dstN: number, scale: number, k: Kernel, dstOffset = 0, dstCount = dstN): Weights {
  const { f, support } = kernelFn(k);
  const fs = scale < 1 ? 1 / scale : 1;
  const sup = support * fs;
  const len = Math.ceil(sup) * 2 + 1;
  const start = new Int32Array(dstCount);
  const w = new Float32Array(dstCount * len);
  for (let i = 0; i < dstCount; i++) {
    const center = (dstOffset + i + 0.5) / scale - 0.5;
    const s0 = Math.floor(center - sup) + 1;
    start[i] = s0;
    let sum = 0;
    for (let j = 0; j < len; j++) {
      const v = f((s0 + j - center) / fs);
      w[i * len + j] = v;
      sum += v;
    }
    const inv = sum !== 0 ? 1 / sum : 0;
    for (let j = 0; j < len; j++) w[i * len + j] *= inv;
  }
  void srcN;
  return { start, len, w };
}

/** Remuestrea un plano a (dw, dh). Bordes por reflexión. */
export function resamplePlane(src: Float32Array, sw: number, sh: number, dw: number, dh: number, k: Kernel, dst?: Float32Array): Float32Array {
  const sx = dw / sw;
  const sy = dh / sh;
  const wx = weights1D(sw, dw, sx, k);
  const wy = weights1D(sh, dh, sy, k);
  const tmp = new Float32Array(dw * sh);
  for (let y = 0; y < sh; y++) {
    const row = y * sw;
    for (let x = 0; x < dw; x++) {
      const s0 = wx.start[x];
      const base = x * wx.len;
      let acc = 0;
      for (let j = 0; j < wx.len; j++) acc += wx.w[base + j] * src[row + reflect(s0 + j, sw)];
      tmp[y * dw + x] = acc;
    }
  }
  const out = dst ?? new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const s0 = wy.start[y];
    const base = y * wy.len;
    const o = y * dw;
    for (let x = 0; x < dw; x++) out[o + x] = 0;
    for (let j = 0; j < wy.len; j++) {
      const wgt = wy.w[base + j];
      if (wgt === 0) continue;
      const r = reflect(s0 + j, sh) * dw;
      for (let x = 0; x < dw; x++) out[o + x] += wgt * tmp[r + x];
    }
  }
  return out;
}

export function resize(img: Img, dw: number, dh: number, k: Kernel = 'lanczos3'): Img {
  const out = newImg(dw, dh);
  const n = img.w * img.h;
  const m = dw * dh;
  for (let c = 0; c < 3; c++) {
    resamplePlane(img.d.subarray(c * n, (c + 1) * n), img.w, img.h, dw, dh, k, out.d.subarray(c * m, (c + 1) * m));
  }
  return out;
}

/**
 * Remuestrea una región de la imagen destino: filas [y0, y0+rows) y columnas [x0, x0+cols)
 * de una imagen destino de tamaño (DW, DH), leyendo de la fuente `src` cuyo origen está en (ox, oy)
 * del espacio fuente completo de tamaño (SW, SH). Permite remuestrear teselas sin costuras.
 */
export function resampleRegion(
  src: Img, ox: number, oy: number, SW: number, SH: number,
  DW: number, DH: number, x0: number, y0: number, cols: number, rows: number, k: Kernel,
): Img {
  const sx = DW / SW;
  const sy = DH / SH;
  const wx = weights1D(SW, DW, sx, k, x0, cols);
  const wy = weights1D(SH, DH, sy, k, y0, rows);
  const out = newImg(cols, rows);
  const n = src.w * src.h;
  const m = cols * rows;
  const clampX = (i: number) => Math.min(src.w - 1, Math.max(0, reflect(i, SW) - ox));
  const clampY = (i: number) => Math.min(src.h - 1, Math.max(0, reflect(i, SH) - oy));
  // índices de fuente precalculados
  const ix = new Int32Array(cols * wx.len);
  for (let x = 0; x < cols; x++) for (let j = 0; j < wx.len; j++) ix[x * wx.len + j] = clampX(wx.start[x] + j);
  const tmp = new Float32Array(cols * src.h);
  let yLo = src.h, yHi = -1;
  for (let y = 0; y < rows; y++)
    for (let j = 0; j < wy.len; j++) {
      if (wy.w[y * wy.len + j] === 0) continue;
      const r = clampY(wy.start[y] + j);
      if (r < yLo) yLo = r;
      if (r > yHi) yHi = r;
    }
  for (let c = 0; c < 3; c++) {
    const S = src.d.subarray(c * n, (c + 1) * n);
    // solo las filas fuente necesarias (con reflexión en los bordes el orden se invierte: se recorre todo)
    for (let y = yLo; y <= yHi; y++) {
      const row = y * src.w;
      for (let x = 0; x < cols; x++) {
        let acc = 0;
        const b = x * wx.len;
        for (let j = 0; j < wx.len; j++) acc += wx.w[b + j] * S[row + ix[b + j]];
        tmp[y * cols + x] = acc;
      }
    }
    const O = out.d.subarray(c * m, (c + 1) * m);
    for (let y = 0; y < rows; y++) {
      const b = y * wy.len;
      for (let j = 0; j < wy.len; j++) {
        const wgt = wy.w[b + j];
        if (wgt === 0) continue;
        const r = clampY(wy.start[y] + j) * cols;
        const o = y * cols;
        for (let x = 0; x < cols; x++) O[o + x] += wgt * tmp[r + x];
      }
    }
  }
  return out;
}

export function clamp01(img: Img): Img {
  const d = img.d;
  for (let i = 0; i < d.length; i++) d[i] = d[i] < 0 ? 0 : d[i] > 1 ? 1 : d[i];
  return img;
}

/** Luma Rec.709 sobre valores sRGB (aprox. perceptual, para diagnóstico y detalle). */
export function luma(img: Img): Plane {
  const n = img.w * img.h;
  const out = new Float32Array(n);
  const d = img.d;
  for (let i = 0; i < n; i++) out[i] = 0.2126 * d[i] + 0.7152 * d[n + i] + 0.0722 * d[2 * n + i];
  return { w: img.w, h: img.h, d: out };
}

/** Copia filas [y0, y0+rows) de src a dst en la fila dy. Ambos con el mismo ancho. */
export function copyRows(src: Img, y0: number, rows: number, dst: Img, dy: number): void {
  const w = src.w;
  const n = src.w * src.h;
  const m = dst.w * dst.h;
  for (let c = 0; c < 3; c++) {
    dst.d.set(src.d.subarray(c * n + y0 * w, c * n + (y0 + rows) * w), c * m + dy * w);
  }
}
