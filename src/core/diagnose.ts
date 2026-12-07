import type { Diagnosis, FaceBox, Img } from './types';
import { luma, resize } from './image';
import { linToOklab, lumLin, toLinear } from './color';
import { sobelMag, percentiles } from './filters';
import { blockiness } from './jpeg';

/** Reduce 2x por promedio de 2x2 (sin desplazamiento de fase relevante para estadísticas). */
function half(Y: Float32Array, w: number, h: number): { d: Float32Array; w: number; h: number } {
  const w2 = w >> 1, h2 = h >> 1;
  const d = new Float32Array(w2 * h2);
  for (let y = 0; y < h2; y++)
    for (let x = 0; x < w2; x++) {
      const i = 2 * y * w + 2 * x;
      d[y * w2 + x] = 0.25 * (Y[i] + Y[i + 1] + Y[i + w] + Y[i + w + 1]);
    }
  return { d, w: w2, h: h2 };
}

/** Respuesta absoluta media del operador de Immerkaer por bloque, y media de luminancia del bloque. */
function immerkaerBlocks(Y: Float32Array, w: number, h: number, B: number) {
  const bw = Math.floor((w - 2) / B), bh = Math.floor((h - 2) / B);
  const sig = new Float32Array(bw * bh);
  const mean = new Float32Array(bw * bh);
  const c = Math.sqrt(Math.PI / 2) / 6;
  for (let by = 0; by < bh; by++)
    for (let bx = 0; bx < bw; bx++) {
      let acc = 0, m = 0;
      for (let y = by * B + 1; y < by * B + 1 + B; y++) {
        const o = y * w;
        for (let x = bx * B + 1; x < bx * B + 1 + B; x++) {
          const i = o + x;
          const v =
            Y[i - w - 1] - 2 * Y[i - w] + Y[i - w + 1] - 2 * Y[i - 1] + 4 * Y[i] - 2 * Y[i + 1] + Y[i + w - 1] - 2 * Y[i + w] + Y[i + w + 1];
          acc += Math.abs(v);
          m += Y[i];
        }
      }
      sig[by * bw + bx] = (c * acc) / (B * B);
      mean[by * bw + bx] = m / (B * B);
    }
  return { sig, mean, bw, bh };
}

function blockPercentile(Y: Float32Array, w: number, h: number, B: number, p: number): number {
  const F = immerkaerBlocks(Y, w, h, B);
  const v: number[] = [];
  for (let i = 0; i < F.sig.length; i++) if (F.mean[i] > 0.04 && F.mean[i] < 0.96) v.push(F.sig[i]);
  if (v.length < 4) return 0;
  v.sort((x, y) => x - y);
  return v[Math.floor(v.length * p)];
}

/**
 * Estimación del ruido de luminancia (unidades 0–255), robusta a ruido correlacionado (demosaico, JPEG).
 *  f = Immerkaer (percentil 10 de bloques) a resolución completa: mide bien el ruido blanco.
 *  h = 2 × Immerkaer a media resolución: detecta también ruido correlacionado, pero incluye textura.
 * Calibrado con imágenes limpias y ruido sintético: en imágenes limpias h ≈ 2,3·f (línea base de textura),
 * así que el ruido correlacionado se estima como sqrt(h² − (2,3·f)²). Resultado: max(f, eso).
 */
export function estimateNoise(Y: Float32Array, w: number, h: number): number {
  const f = blockPercentile(Y, w, h, 32, 0.1);
  const H = half(Y, w, h);
  const hh = 2 * blockPercentile(H.d, H.w, H.h, 16, 0.1);
  const corr = Math.sqrt(Math.max(0, hh * hh - (2.3 * f) ** 2));
  return 255 * Math.max(f, corr);
}

/** Ruido cromático (0–255) con el mismo método sobre los canales de diferencia de color. */
export function estimateChromaNoise(img: Img): number {
  const n = img.w * img.h;
  const d = img.d;
  const cb = new Float32Array(n), cr = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const yv = 0.2126 * d[i] + 0.7152 * d[n + i] + 0.0722 * d[2 * n + i];
    cb[i] = 0.5 + 0.5 * (d[2 * n + i] - yv);
    cr[i] = 0.5 + 0.5 * (d[i] - yv);
  }
  return Math.max(estimateNoise(cb, img.w, img.h), estimateNoise(cr, img.w, img.h)) * 2;
}

/** Nitidez: relación entre los gradientes más fuertes a escala completa y a media escala (∈ ~[0.5, 1]). */
export function estimateSharpness(Y: Float32Array, w: number, h: number, noiseSigma: number): { score: number; ratio: number } {
  const G = sobelMag(Y, w, h);
  const Hh = half(Y, w, h);
  const G2 = sobelMag(Hh.d, Hh.w, Hh.h);
  const top = (g: Float32Array) => {
    const [p] = percentiles(g, [0.985], 0, 0.5);
    let s = 0, n = 0;
    for (let i = 0; i < g.length; i++)
      if (g[i] >= p) {
        s += g[i];
        n++;
      }
    return n ? s / n : 0;
  };
  // El ruido infla el gradiente a escala completa: se descuenta su aporte esperado.
  const nz = (noiseSigma / 255) * 0.9;
  const gf = Math.sqrt(Math.max(0, top(G) ** 2 - nz * nz));
  const gh = top(G2);
  const ratio = gh > 1e-4 ? gf / gh : 1;
  const score = Math.min(1, Math.max(0, (ratio - 0.5) / (0.85 - 0.5)));
  return { score, ratio };
}

export function diagnose(img: Img, opts: { jpegQuality: number | null; faces: FaceBox[] }): Diagnosis {
  const { w, h } = img;
  const Yp = luma(img);
  const Y = Yp.d;
  const sigma = estimateNoise(Y, w, h);
  const chromaSigma = estimateChromaNoise(img);
  const sharp = estimateSharpness(Y, w, h, sigma);
  const block = blockiness(Y, w, h);

  // Estadísticas de exposición y color sobre un proxy de <= 0.5 MP
  const s = Math.min(1, Math.sqrt(500000 / (w * h)));
  const P = s < 1 ? resize(img, Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)), 'lanczos3') : img;
  const n = P.w * P.h;
  const R = P.d.subarray(0, n), Gc = P.d.subarray(n, 2 * n), Bc = P.d.subarray(2 * n, 3 * n);
  const YL = new Float32Array(n); // luminancia lineal
  const Yg = new Float32Array(n); // luma sRGB
  let clipLow = 0, clipHigh = 0, sum = 0;
  const lab = [0, 0, 0];
  const chroma = new Float32Array(n);
  const hue = new Float32Array(n);
  const lin = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const r = toLinear(R[i]), g = toLinear(Gc[i]), b = toLinear(Bc[i]);
    lin[i] = r;
    lin[n + i] = g;
    lin[2 * n + i] = b;
    YL[i] = lumLin(r, g, b);
    Yg[i] = 0.2126 * R[i] + 0.7152 * Gc[i] + 0.0722 * Bc[i];
    sum += Yg[i];
    if (Math.max(R[i], Gc[i], Bc[i]) >= 0.995) clipHigh++;
    if (Math.max(R[i], Gc[i], Bc[i]) <= 0.01) clipLow++;
    linToOklab(r, g, b, lab);
    chroma[i] = Math.hypot(lab[1], lab[2]);
    hue[i] = Math.atan2(lab[2], lab[1]);
  }
  const [p005, p01, p05, p50, p95, p99, p995] = percentiles(Yg, [0.005, 0.01, 0.05, 0.5, 0.95, 0.99, 0.995]);
  const [l005, l50, l995] = percentiles(YL, [0.005, 0.5, 0.995], 0, 1, 16384);
  const stops = Math.log2(Math.max(l995, 1e-3) / Math.max(l005, 1 / 1024));
  const key = Math.log2(Math.max(l50, 1e-4) / 0.18);
  const spread = p95 - p05;
  const lowContrast = Math.min(1, Math.max(0, (0.62 - spread) / 0.3)) * Math.min(1, Math.max(0, (p05 - 0.04) / 0.1) + 0.3);

  // Exposición: corrección sugerida en EV hacia una mediana razonable, atenuada en escenas nocturnas/claves bajas legítimas.
  // Escena nocturna/clave baja legítima: mediana muy oscura con luces puntuales mucho más brillantes.
  const night = l50 < 0.04 && l995 / Math.max(l50, 1e-4) > 25;
  let ev = Math.log2(0.12 / Math.max(l50, 1e-3));
  ev = Math.max(-1.2, Math.min(1.6, ev));
  if (night) ev *= 0.5;
  // Oscurecer solo si hay luces recortadas: una mediana alta (nieve, cielo) suele ser legítima.
  if (ev < 0) ev = clipHigh / n > 0.03 ? ev * 0.5 : 0;
  // zona muerta: no tocar exposiciones razonables
  ev = Math.sign(ev) * Math.max(0, Math.abs(ev) - 0.45);

  // Color: gris-mundo sobre píxeles medianamente saturados + parche blanco robusto.
  let sr = 0, sg = 0, sb = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    if (YL[i] < 0.02 || YL[i] > 0.9 || chroma[i] > 0.12) continue;
    sr += lin[i];
    sg += lin[n + i];
    sb += lin[2 * n + i];
    cnt++;
  }
  let gains: [number, number, number] = [1, 1, 1];
  let castStrength = 0, dominantLegit = 0, neutralFraction = 0;
  if (cnt > n * 0.05) {
    const [wr] = percentiles(lin.subarray(0, n), [0.995]);
    const [wg] = percentiles(lin.subarray(n, 2 * n), [0.995]);
    const [wb] = percentiles(lin.subarray(2 * n), [0.995]);
    const gw = [sr / cnt, sg / cnt, sb / cnt];
    // combinación geométrica gris-mundo / parche blanco
    const e = [Math.sqrt(gw[0] * Math.max(wr, 1e-3)), Math.sqrt(gw[1] * Math.max(wg, 1e-3)), Math.sqrt(gw[2] * Math.max(wb, 1e-3))];
    const lr = Math.log(e[0] / e[1]), lb = Math.log(e[2] / e[1]);
    castStrength = Math.hypot(lr, lb);
    // Dirección de la dominante en OKLab y fracción de píxeles saturados alineados con ella
    const ce = [0, 0, 0];
    linToOklab(e[0] / e[1], 1, e[2] / e[1], ce);
    const castHue = Math.atan2(ce[2], ce[1]);
    let aligned = 0, sat = 0, neutralBefore = 0, neutralAfter = 0;
    const gr = e[1] / e[0], gb = e[1] / e[2];
    for (let i = 0; i < n; i++) {
      if (chroma[i] < 0.03) neutralBefore++;
      if (chroma[i] > 0.08) {
        sat++;
        let dh = Math.abs(hue[i] - castHue);
        if (dh > Math.PI) dh = 2 * Math.PI - dh;
        if (dh < Math.PI / 4) aligned++;
      }
      linToOklab(lin[i] * gr, lin[n + i], lin[2 * n + i] * gb, lab);
      if (Math.hypot(lab[1], lab[2]) < 0.03) neutralAfter++;
    }
    // Escena con color dominante legítimo (bosque, atardecer): muchos píxeles saturados en la dirección de la dominante.
    dominantLegit = Math.min(1, Math.max(0, ((aligned / n) - 0.05) / 0.2));
    neutralFraction = neutralAfter / n;
    // Si corregir no produce más neutros, la "dominante" probablemente es el contenido de la escena.
    const evidence = Math.min(1, Math.max(0, (neutralAfter - neutralBefore) / (0.05 * n) + 0.2));
    // Corrección moderada: como máximo el 60% de la dominante estimada y ±20% por canal.
    const k = 0.6 * Math.min(1, castStrength / 0.12) * (1 - 0.9 * dominantLegit) * evidence;
    const lim = (g: number) => Math.min(1.2, Math.max(0.8, g));
    gains = [lim(1 + k * (gr - 1)), 1, lim(1 + k * (gb - 1))];
    // conservar luminancia
    const norm = lumLin(gains[0], gains[1], gains[2]);
    gains = [gains[0] / norm, gains[1] / norm, gains[2] / norm];
    if (sat === 0) dominantLegit = 0;
  }

  // Severidad: combinación de problemas (0 = excelente)
  const sNoise = Math.min(1, Math.max(0, (Math.max(sigma, chromaSigma * 0.6) - 3) / 9));
  const sBlur = Math.min(1, Math.max(0, (0.8 - sharp.score) / 0.7));
  const q = opts.jpegQuality;
  const sJpeg = Math.max(q !== null ? Math.min(1, Math.max(0, (75 - q) / 55)) : 0, Math.min(1, Math.max(0, (block - 1.15) / 0.6)));
  const mp = (w * h) / 1e6;
  const sRes = Math.min(1, Math.max(0, (0.8 - mp) / 0.7));
  const sExp = Math.min(1, Math.abs(ev) / 1.2);
  const sCon = lowContrast;
  const gDev = Math.max(Math.abs(gains[0] - 1), Math.abs(gains[2] - 1));
  const sCast = Math.min(1, gDev / 0.15);
  const parts = [sNoise, sBlur * 0.9, sJpeg, sRes * 0.6, sExp * 0.6, sCon * 0.7, sCast * 0.5];
  const severity = 1 - parts.reduce((a, v) => a * (1 - v), 1);

  const labels: Diagnosis['labels'] = [];
  const pct = (v: number) => `${Math.round(v * 100)}%`;
  if (ev > 0.2) labels.push({ text: night ? 'Escena nocturna (se aclara con moderación)' : 'Subexpuesta', level: 'warn' });
  else if (ev < -0.2) labels.push({ text: 'Sobreexpuesta', level: 'warn' });
  else labels.push({ text: 'Exposición correcta', level: 'ok' });
  if (clipHigh / n > 0.02) labels.push({ text: `Luces quemadas (${pct(clipHigh / n)})`, level: 'info' });
  const nl = Math.max(sigma, chromaSigma * 0.6);
  if (nl > 8) labels.push({ text: 'Ruido alto', level: 'warn' });
  else if (nl > 4.5) labels.push({ text: 'Ruido moderado', level: 'info' });
  else labels.push({ text: 'Ruido bajo', level: 'ok' });
  if (sharp.score < 0.45) labels.push({ text: 'Poca nitidez', level: 'warn' });
  else if (sharp.score < 0.75) labels.push({ text: 'Nitidez mejorable', level: 'info' });
  else labels.push({ text: 'Nítida', level: 'ok' });
  if (mp < 1) labels.push({ text: `Resolución baja (${mp.toFixed(2).replace('.', ',')} MP)`, level: 'warn' });
  if (q !== null && q < 50) labels.push({ text: `Compresión JPEG fuerte (calidad ≈ ${q})`, level: 'warn' });
  else if (block > 1.35) labels.push({ text: 'Artefactos de compresión', level: 'warn' });
  if (lowContrast > 0.4) labels.push({ text: 'Bajo contraste / bruma', level: 'info' });
  if (stops > 9) labels.push({ text: 'Alto rango dinámico', level: 'info' });
  if (castStrength > 0.08) {
    if (gDev < 0.025 && dominantLegit > 0.4) labels.push({ text: 'Color dominante natural (se respeta)', level: 'ok' });
    else if (gDev >= 0.025) labels.push({ text: castName(gains), level: 'info' });
  }
  if (opts.faces.length) labels.push({ text: opts.faces.length === 1 ? '1 rostro detectado (proceso conservador)' : `${opts.faces.length} rostros detectados (proceso conservador)`, level: 'info' });
  if (severity < 0.2) labels.push({ text: 'Foto en buen estado: mejora sutil', level: 'ok' });

  return {
    width: w,
    height: h,
    megapixels: mp,
    exposure: { p01, p50, p99, mean: sum / n, clipLow: clipLow / n, clipHigh: clipHigh / n, evOffset: ev },
    noise: { sigma, chroma: chromaSigma },
    sharpness: sharp,
    jpeg: { quality: q, blockiness: block },
    faces: opts.faces,
    color: { gains, castStrength, dominantLegit, neutralFraction },
    dynamicRange: { stops, key, lowContrast },
    severity,
    labels,
  };
  void p005;
  void p995;
}

function castName(g: [number, number, number]): string {
  // ganancias > 1 compensan falta de ese canal
  const dr = g[0] - 1, db = g[2] - 1;
  if (db > 0.03 && dr < 0) return 'Dominante cálida (se corrige con moderación)';
  if (dr > 0.03 && db < 0) return 'Dominante fría (se corrige con moderación)';
  if (dr > 0 && db > 0) return 'Dominante verde (se corrige con moderación)';
  return 'Dominante magenta (se corrige con moderación)';
}
