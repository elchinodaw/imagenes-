// Filtros sobre planos Float32: caja O(1), gaussiano por cajas, filtro guiado (He et al.) y Sobel.

/** Filtro de caja de radio r (ventana 2r+1), bordes por réplica, O(1) por píxel. */
export function boxFilter(src: Float32Array, w: number, h: number, r: number, out?: Float32Array): Float32Array {
  const dst = out ?? new Float32Array(w * h);
  if (r <= 0) {
    dst.set(src);
    return dst;
  }
  const tmp = new Float32Array(w * h);
  const inv = 1 / (2 * r + 1);
  // horizontal
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let acc = 0;
    for (let k = -r; k <= r; k++) acc += src[o + Math.min(w - 1, Math.max(0, k))];
    for (let x = 0; x < w; x++) {
      tmp[o + x] = acc * inv;
      const add = Math.min(w - 1, x + r + 1);
      const sub = Math.max(0, x - r);
      acc += src[o + add] - src[o + sub];
    }
  }
  // vertical
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let k = -r; k <= r; k++) acc += tmp[Math.min(h - 1, Math.max(0, k)) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = acc * inv;
      const add = Math.min(h - 1, y + r + 1);
      const sub = Math.max(0, y - r);
      acc += tmp[add * w + x] - tmp[sub * w + x];
    }
  }
  return dst;
}

/** Gaussiano exacto separable (para sigmas chicos, <= 4). */
export function gaussian(src: Float32Array, w: number, h: number, sigma: number, out?: Float32Array): Float32Array {
  const dst = out ?? new Float32Array(w * h);
  if (sigma <= 0) {
    dst.set(src);
    return dst;
  }
  const r = Math.max(1, Math.ceil(sigma * 3));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) s += k[i + r] = Math.exp((-i * i) / (2 * sigma * sigma));
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      let a = 0;
      for (let i = -r; i <= r; i++) {
        const xx = x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i;
        a += k[i + r] * src[o + xx];
      }
      tmp[o + x] = a;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) dst[y * w + x] = 0;
    for (let i = -r; i <= r; i++) {
      const yy = y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i;
      const kk = k[i + r];
      const o = yy * w;
      const d = y * w;
      for (let x = 0; x < w; x++) dst[d + x] += kk * tmp[o + x];
    }
  }
  return dst;
}

/** Aproximación gaussiana por 3 cajas (para sigmas grandes). */
export function gaussianBox(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const r = Math.max(1, Math.round(Math.sqrt((12 * sigma * sigma) / 3 + 1) / 2 - 0.5));
  let a = boxFilter(src, w, h, r);
  a = boxFilter(a, w, h, r);
  return boxFilter(a, w, h, r);
}

/**
 * Coeficientes del filtro guiado auto-guiado (guía = entrada): q = a*I + b.
 * Devolver (a, b) suavizados permite aplicarlos a otra resolución ("fast guided filter"):
 * se calculan en un proxy chico y se aplican a la imagen grande sin halos.
 */
export function guidedCoefs(I: Float32Array, w: number, h: number, r: number, eps: number): { a: Float32Array; b: Float32Array } {
  const n = w * h;
  const II = new Float32Array(n);
  for (let i = 0; i < n; i++) II[i] = I[i] * I[i];
  const mI = boxFilter(I, w, h, r);
  const mII = boxFilter(II, w, h, r);
  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = mII[i] - mI[i] * mI[i];
    a[i] = v / (v + eps);
    b[i] = mI[i] - a[i] * mI[i];
  }
  return { a: boxFilter(a, w, h, r), b: boxFilter(b, w, h, r) };
}

/** Filtro guiado con guía distinta de la entrada. */
export function guidedFilter(I: Float32Array, p: Float32Array, w: number, h: number, r: number, eps: number): Float32Array {
  const n = w * h;
  const Ip = new Float32Array(n);
  const II = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    Ip[i] = I[i] * p[i];
    II[i] = I[i] * I[i];
  }
  const mI = boxFilter(I, w, h, r);
  const mp = boxFilter(p, w, h, r);
  const mIp = boxFilter(Ip, w, h, r);
  const mII = boxFilter(II, w, h, r);
  const a = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const cov = mIp[i] - mI[i] * mp[i];
    const v = mII[i] - mI[i] * mI[i];
    a[i] = cov / (v + eps);
    b[i] = mp[i] - a[i] * mI[i];
  }
  const ma = boxFilter(a, w, h, r);
  const mb = boxFilter(b, w, h, r);
  const q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = ma[i] * I[i] + mb[i];
  return q;
}

/** Magnitud del gradiente Sobel. */
export function sobelMag(src: Float32Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1) * w;
    const y1 = y * w;
    const y2 = Math.min(h - 1, y + 1) * w;
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1);
      const x2 = Math.min(w - 1, x + 1);
      const gx = src[y0 + x2] + 2 * src[y1 + x2] + src[y2 + x2] - src[y0 + x0] - 2 * src[y1 + x0] - src[y2 + x0];
      const gy = src[y2 + x0] + 2 * src[y2 + x] + src[y2 + x2] - src[y0 + x0] - 2 * src[y0 + x] - src[y0 + x2];
      out[y1 + x] = Math.hypot(gx, gy) * 0.125;
    }
  }
  return out;
}

/** Percentil aproximado mediante histograma (valores en [lo, hi]). */
export function percentiles(v: Float32Array, ps: number[], lo = 0, hi = 1, bins = 4096, mask?: (i: number) => boolean): number[] {
  const hist = new Uint32Array(bins);
  let n = 0;
  const scale = (bins - 1) / (hi - lo);
  for (let i = 0; i < v.length; i++) {
    if (mask && !mask(i)) continue;
    let b = Math.round((v[i] - lo) * scale);
    b = b < 0 ? 0 : b >= bins ? bins - 1 : b;
    hist[b]++;
    n++;
  }
  return ps.map((p) => {
    const target = p * (n - 1);
    let acc = 0;
    for (let b = 0; b < bins; b++) {
      acc += hist[b];
      if (acc > target) return lo + b / scale;
    }
    return hi;
  });
}
