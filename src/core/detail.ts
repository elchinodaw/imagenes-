import type { FaceBox, Img } from './types';
import { gaussian, gaussianBox, sobelMag } from './filters';
import { hash01 } from './image';
import { smooth } from './color';
import { faceMaskAt } from './faces';

function lumaOf(img: Img): Float32Array {
  const n = img.w * img.h;
  const d = img.d;
  const Y = new Float32Array(n);
  for (let i = 0; i < n; i++) Y[i] = 0.2126 * d[i] + 0.7152 * d[n + i] + 0.0722 * d[2 * n + i];
  return Y;
}
function addLuma(img: Img, delta: Float32Array): void {
  const n = img.w * img.h;
  const d = img.d;
  for (let i = 0; i < n; i++) {
    const v = delta[i];
    d[i] += v;
    d[n + i] += v;
    d[2 * n + i] += v;
  }
}

/**
 * Anclaje de bajas frecuencias: S ← S − LP(S) + LP(ref) en cada canal.
 * Los modelos de SR desplazan levemente color y luminancia locales (Real-ESRGAN tiende a enfriar y aclarar).
 * Con esto el modelo solo aporta el detalle fino; tonos y colores quedan fieles a la entrada.
 */
export function anchorLowFreq(S: Img, ref: Img, sigma: number): void {
  const { w, h } = S;
  const n = w * h;
  for (let c = 0; c < 3; c++) {
    const s = S.d.subarray(c * n, (c + 1) * n);
    const r = ref.d.subarray(c * n, (c + 1) * n);
    const ls = gaussianBox(s, w, h, sigma), lr = gaussianBox(r, w, h, sigma);
    for (let i = 0; i < n; i++) s[i] += lr[i] - ls[i];
  }
}

export interface TextureParams {
  amount: number; // 0..1
  noiseSigma: number; // ruido de la entrada en 0..1, ya escalado a la salida
  hpSigma: number; // escala de la banda de textura (px de salida)
}

/**
 * Reinyección de textura (protección de microtextura).
 * Los modelos de denoise/SR tienden a aplanar pasto, piedra y piel. Se compara la energía de alta frecuencia
 * del resultado (S) con la del original ampliado (O) en ventanas locales: donde O tiene más textura que S,
 * se devuelve la textura original, previamente "coreada" (umbral suave ~ nivel de ruido) para no reinyectar ruido.
 * En bordes fuertes no se reinyecta (allí el modelo corrigió desenfoque/artefactos y habría doble borde).
 * Nunca resta detalle generado por el modelo: solo agrega donde falta.
 */
export function reinjectTexture(S: Img, O: Img, p: TextureParams): void {
  if (p.amount <= 0) return;
  const { w, h } = S;
  const n = w * h;
  const Ys = lumaOf(S), Yo = lumaOf(O);
  const bs = gaussian(Ys, w, h, p.hpSigma), bo = gaussian(Yo, w, h, p.hpSigma);
  const hs = new Float32Array(n), ho = new Float32Array(n), es = new Float32Array(n), eo = new Float32Array(n);
  const tau = 1.3 * p.noiseSigma;
  for (let i = 0; i < n; i++) {
    hs[i] = Ys[i] - bs[i];
    const x = Yo[i] - bo[i];
    const ax = Math.abs(x) - tau;
    ho[i] = ax > 0 ? Math.sign(x) * ax : 0;
    es[i] = hs[i] * hs[i];
    eo[i] = ho[i] * ho[i];
  }
  const Es = gaussian(es, w, h, 2), Eo = gaussian(eo, w, h, 2);
  const edge = sobelMag(gaussian(Ys, w, h, 1), w, h);
  const delta = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const wgt = Math.max(0, Math.min(1, (Eo[i] - Es[i]) / (Eo[i] + 1e-7)));
    const texMask = 1 - smooth(0.05, 0.14, edge[i]);
    const v = p.amount * wgt * texMask * (ho[i] - hs[i]);
    delta[i] = Math.max(-0.08, Math.min(0.08, v));
  }
  addLuma(S, delta);
}

/** Mezcla conservadora en rostros: acerca el resultado a la versión sin IA generativa (bicúbica del denoise). */
export function protectFaces(S: Img, C: Img, faces: FaceBox[], yOff: number, sx: number, amount: number): void {
  if (!faces.length || amount <= 0) return;
  const { w, h } = S;
  const n = w * h;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const m = faceMaskAt(faces, x, y + yOff, sx) * amount;
      if (m <= 0) continue;
      const i = y * w + x;
      for (let c = 0; c < 3; c++) S.d[c * n + i] += m * (C.d[c * n + i] - S.d[c * n + i]);
    }
}

export interface SharpenParams {
  amount: number;
  radius: number;
  noiseSigma: number; // ruido residual estimado (0..1)
  faces: FaceBox[];
  sx: number;
  yOff: number;
}

/**
 * Nitidez final sobre la luminancia: máscara de estructura (solo donde hay bordes/texturas reales),
 * coring (umbral suave para no realzar ruido) y limitación al rango local 3×3 (sin halos ni sobreimpulsos).
 */
export function sharpen(img: Img, p: SharpenParams): void {
  if (p.amount <= 0) return;
  const { w, h } = img;
  const n = w * h;
  const Y = lumaOf(img);
  const blur = gaussian(Y, w, h, p.radius);
  const grad = sobelMag(gaussian(Y, w, h, 0.8), w, h);
  const tau = Math.max(0.0015, 1.2 * p.noiseSigma);
  const delta = new Float32Array(n);
  const os = 0.012; // sobreimpulso permitido
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1), y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const hp = Y[i] - blur[i];
      const a = Math.abs(hp) - tau;
      if (a <= 0) continue;
      const m = smooth(0.008, 0.04, grad[i]);
      if (m <= 0) continue;
      const face = p.faces.length ? faceMaskAt(p.faces, x, y + p.yOff, p.sx) : 0;
      let v = Y[i] + p.amount * m * (1 - 0.6 * face) * Math.sign(hp) * a;
      const x0 = Math.max(0, x - 1), x1 = Math.min(w - 1, x + 1);
      let mn = 1e9, mx = -1e9;
      for (let yy = y0; yy <= y1; yy++)
        for (let xx = x0; xx <= x1; xx++) {
          const q = Y[yy * w + xx];
          if (q < mn) mn = q;
          if (q > mx) mx = q;
        }
      v = Math.min(mx + os, Math.max(mn - os, v));
      delta[i] = v - Y[i];
    }
  }
  addLuma(img, delta);
}

/** Grano fino de luminancia, determinista por coordenada absoluta y más visible en tonos medios. */
export function addGrain(img: Img, amount: number, yOff: number): void {
  if (amount <= 0) return;
  const { w, h } = img;
  const n = w * h;
  const d = img.d;
  const amp = 0.012 * amount;
  for (let y = 0; y < h; y++) {
    const Y = y + yOff;
    for (let x = 0; x < w; x++) {
      // ruido levemente correlacionado (promedio 2x2 de ruido blanco) => grano más orgánico
      const g = hash01(x, Y, 3) + hash01(x + 1, Y, 3) + hash01(x, Y + 1, 3) + hash01(x + 1, Y + 1, 3) - 2;
      const i = y * w + x;
      const l = 0.2126 * d[i] + 0.7152 * d[n + i] + 0.0722 * d[2 * n + i];
      const wt = Math.sqrt(Math.max(0, 4 * l * (1 - l)));
      const v = g * amp * wt;
      d[i] += v;
      d[n + i] += v;
      d[2 * n + i] += v;
    }
  }
}
