// Conversiones de color. sRGB <-> lineal con tablas de 4096 entradas + interpolación lineal
// (error < 1e-5, ~10 veces más rápido que Math.pow por píxel).

const N = 4096;
const TO_LIN = new Float32Array(N + 2);
const TO_SRGB = new Float32Array(N + 2);
export function srgbToLinearExact(v: number): number {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}
export function linearToSrgbExact(v: number): number {
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}
for (let i = 0; i <= N + 1; i++) {
  const v = Math.min(1, i / N);
  TO_LIN[i] = srgbToLinearExact(v);
}
// La inversa se tabula sobre sqrt(lineal) para tener resolución en las sombras.
for (let i = 0; i <= N + 1; i++) {
  const s = Math.min(1, i / N);
  TO_SRGB[i] = linearToSrgbExact(s * s);
}

export function toLinear(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return v === 1 ? 1 : srgbToLinearExact(v);
  const f = v * N;
  const i = f | 0;
  const t = f - i;
  return TO_LIN[i] + t * (TO_LIN[i + 1] - TO_LIN[i]);
}
export function toSrgb(v: number): number {
  if (v <= 0) return 0;
  if (v >= 1) return v === 1 ? 1 : linearToSrgbExact(v);
  if (v < 0.0031308) return v * 12.92;
  const f = Math.sqrt(v) * N;
  const i = f | 0;
  const t = f - i;
  return TO_SRGB[i] + t * (TO_SRGB[i + 1] - TO_SRGB[i]);
}

export function imgToLinear(d: Float32Array): void {
  for (let i = 0; i < d.length; i++) d[i] = toLinear(d[i]);
}
export function imgToSrgb(d: Float32Array): void {
  for (let i = 0; i < d.length; i++) d[i] = toSrgb(d[i]);
}

/** Luminancia relativa (lineal, Rec.709/sRGB). */
export function lumLin(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

// ---------------- OKLab (Björn Ottosson, 2020) ----------------
export function linToOklab(r: number, g: number, b: number, out: Float32Array | number[]): void {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  out[0] = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
  out[1] = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  out[2] = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
}
export function oklabToLin(L: number, a: number, b: number, out: Float32Array | number[]): void {
  const l = L + 0.3963377774 * a + 0.2158037573 * b;
  const m = L - 0.1055613458 * a - 0.0638541728 * b;
  const s = L - 0.0894841775 * a - 1.291485548 * b;
  const l3 = l * l * l;
  const m3 = m * m * m;
  const s3 = s * s * s;
  out[0] = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
  out[1] = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
  out[2] = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.707614701 * s3;
}

/**
 * Peso de "piel" en OKLCh: tonos anaranjados (hue ~ 25°–85°) con croma moderado.
 * Sirve para proteger la piel de la saturación (vibrance) y del enfoque.
 */
export function skinWeight(L: number, a: number, b: number): number {
  const C = Math.hypot(a, b);
  if (C < 0.02 || C > 0.2 || L < 0.25 || L > 0.95) return 0;
  const h = (Math.atan2(b, a) * 180) / Math.PI;
  const dh = Math.abs(h - 55);
  if (dh > 40) return 0;
  const wh = 1 - smooth(25, 40, dh);
  const wc = 1 - smooth(0.12, 0.2, C);
  return wh * wc;
}
export function smooth(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}
