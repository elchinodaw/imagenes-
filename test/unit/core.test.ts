import { describe, it, expect } from 'vitest';
import { newImg, toRGBA, fromRGBA } from '../../src/core/image';
import { toLinear, toSrgb, srgbToLinearExact, linearToSrgbExact, linToOklab, oklabToLin } from '../../src/core/color';
import { boxFilter, guidedFilter } from '../../src/core/filters';
import { estimateNoise } from '../../src/core/diagnose';
import { estimateQuality, parseJpeg } from '../../src/core/jpeg';
import { blendLinear } from '../../src/core/pipeline';
import { makePlan } from '../../src/core/plan';
import type { Diagnosis } from '../../src/core/types';

function lcg(seed: number) { let s = seed; return () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff); }
function gauss(r: () => number) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

describe('color', () => {
  it('sRGB ↔ lineal por tabla coincide con la fórmula exacta', () => {
    for (let v = 0; v <= 1; v += 0.0137) {
      expect(Math.abs(toLinear(v) - srgbToLinearExact(v))).toBeLessThan(2e-5);
      expect(Math.abs(toSrgb(v) - linearToSrgbExact(v))).toBeLessThan(2e-4);
    }
  });
  it('OKLab ida y vuelta', () => {
    const a = [0, 0, 0], b = [0, 0, 0];
    for (const rgb of [[0.2, 0.5, 0.8], [1, 0, 0], [0.01, 0.02, 0.03]]) {
      linToOklab(rgb[0], rgb[1], rgb[2], a);
      oklabToLin(a[0], a[1], a[2], b);
      for (let c = 0; c < 3; c++) expect(Math.abs(b[c] - rgb[c])).toBeLessThan(1e-5);
    }
  });
});

describe('filtros', () => {
  it('filtro de caja preserva la media de una constante', () => {
    const a = new Float32Array(50 * 40).fill(0.3);
    const b = boxFilter(a, 50, 40, 5);
    expect(Math.max(...b.map((v) => Math.abs(v - 0.3)))).toBeLessThan(1e-5);
  });
  it('filtro guiado preserva un escalón y suaviza el ruido', () => {
    const w = 64, h = 32, r = lcg(3);
    const I = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) I[y * w + x] = (x < 32 ? 0.2 : 0.8) + 0.02 * gauss(r);
    const q = guidedFilter(I, I, w, h, 3, 0.002);
    expect(q[16 * w + 10]).toBeCloseTo(0.2, 1);
    expect(q[16 * w + 54]).toBeCloseTo(0.8, 1);
    // el salto se conserva (>0.5 en 2 píxeles)
    expect(q[16 * w + 33] - q[16 * w + 30]).toBeGreaterThan(0.5);
  });
});

describe('estimador de ruido', () => {
  it('estima σ de ruido blanco con error < 25%', () => {
    for (const sigma of [3, 6, 12]) {
      const w = 512, h = 384, r = lcg(sigma);
      const Y = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) Y[y * w + x] = 0.4 + 0.2 * Math.sin(x / 40) * Math.cos(y / 50) + (sigma / 255) * gauss(r);
      const est = estimateNoise(Y, w, h);
      expect(Math.abs(est - sigma) / sigma).toBeLessThan(0.25);
    }
  });
  it('una imagen suave sin ruido da σ bajo', () => {
    const w = 256, h = 256;
    const Y = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) Y[y * w + x] = 0.5 + 0.3 * Math.sin(x / 30 + y / 45);
    expect(estimateNoise(Y, w, h)).toBeLessThan(0.8);
  });
});

describe('JPEG', () => {
  it('estimación de calidad IJG a partir de la tabla escalada', () => {
    const std = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99];
    for (const q of [20, 50, 75, 90]) {
      const sc = q < 50 ? 5000 / q : 200 - 2 * q;
      const t = std.map((v) => Math.max(1, Math.min(255, Math.floor((v * sc + 50) / 100))));
      expect(Math.abs(estimateQuality(t) - q)).toBeLessThanOrEqual(2);
    }
  });
  it('archivo no JPEG', () => {
    expect(parseJpeg(new Uint8Array([0x89, 0x50, 0x4e, 0x47])).isJpeg).toBe(false);
  });
});

describe('mezcla de intensidad', () => {
  it('0% = original, 100% = resultado, mezcla en luz lineal', () => {
    const o = { w: 2, h: 1, data: new Uint8ClampedArray([0, 0, 0, 255, 255, 255, 255, 255]) };
    const r = { w: 2, h: 1, data: new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]) };
    expect([...blendLinear(o, r, 0).data]).toEqual([...o.data]);
    expect([...blendLinear(o, r, 1).data]).toEqual([...r.data]);
    // 50% lineal entre negro y blanco = 0.5 lineal ≈ 188 en sRGB (no 128)
    expect(blendLinear(o, r, 0.5).data[0]).toBeGreaterThan(185);
  });
  it('ida y vuelta RGBA ↔ float sin dither', () => {
    const im = newImg(3, 2);
    im.d.set([0, 0.5, 1, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 0, 0.33, 0.66]);
    const back = fromRGBA(toRGBA(im, false));
    for (let i = 0; i < im.d.length; i++) expect(Math.abs(back.d[i] - im.d[i])).toBeLessThan(0.5 / 255 + 1e-6);
  });
});

function fakeDiag(w: number, h: number, extra: Partial<Diagnosis> = {}): Diagnosis {
  return {
    width: w, height: h, megapixels: (w * h) / 1e6,
    exposure: { p01: 0.02, p50: 0.4, p99: 0.95, mean: 0.4, clipLow: 0, clipHigh: 0, evOffset: 0 },
    noise: { sigma: 1, chroma: 1 }, sharpness: { score: 1, ratio: 0.9 }, jpeg: { quality: 95, blockiness: 1 }, faces: [],
    color: { gains: [1, 1, 1], castStrength: 0, dominantLegit: 0, neutralFraction: 0.1 },
    dynamicRange: { stops: 7, key: 0, lowContrast: 0 }, severity: 0.05, labels: [], ...extra,
  };
}
const fine = { noise: 1, detail: 1, clarity: 1, color: 1, grain: 1 };

describe('plan', () => {
  it('x4 solo hasta ~2 MP; la salida nunca supera 36 MP', () => {
    expect(makePlan(fakeDiag(640, 480), { preset: 'equilibrado', scale: 'auto', fine }, { backend: 'webgpu' }).outScale).toBe(4);
    const p = makePlan(fakeDiag(2000, 1500), { preset: 'equilibrado', scale: 4, fine }, { backend: 'webgpu' });
    expect(p.outScale).toBeLessThanOrEqual(2);
    const big = makePlan(fakeDiag(4000, 3000), { preset: 'equilibrado', scale: 2, fine }, { backend: 'webgpu' });
    expect((big.outW * big.outH) / 1e6).toBeLessThanOrEqual(36.1);
    const huge = makePlan(fakeDiag(8000, 6000), { preset: 'equilibrado', scale: 1, fine }, { backend: 'webgpu' });
    expect((huge.outW * huge.outH) / 1e6).toBeLessThanOrEqual(36.1);
    expect(huge.warnings.length).toBeGreaterThan(0);
  });
  it('12 MP a x1 usa prescala 0,5 (el modelo trabaja a media resolución)', () => {
    const p = makePlan(fakeDiag(4000, 3000), { preset: 'equilibrado', scale: 1, fine }, { backend: 'wasm' });
    expect(p.preScale).toBe(0.5);
    expect(p.outW).toBe(4000);
  });
  it('foto ya buena: intensidad sugerida baja y poca IA a x1; foto mala: alta', () => {
    const good = makePlan(fakeDiag(1200, 800), { preset: 'equilibrado', scale: 1, fine }, { backend: 'webgpu' });
    const bad = makePlan(fakeDiag(1200, 800, { severity: 0.9, noise: { sigma: 12, chroma: 10 }, sharpness: { score: 0.2, ratio: 0.6 } }), { preset: 'equilibrado', scale: 1, fine }, { backend: 'webgpu' });
    expect(good.suggestedIntensity).toBeLessThan(0.65);
    expect(bad.suggestedIntensity).toBeGreaterThan(0.9);
    expect(good.srMix).toBeLessThan(0.5);
    expect(bad.srMix).toBe(1);
    expect(good.denoise.kind).toBe('none');
    expect(bad.denoise.kind).toBe('scunet');
  });
  it('sin WebGPU, fotos grandes y ruidosas no usan SCUNet', () => {
    const p = makePlan(fakeDiag(4000, 3000, { noise: { sigma: 12, chroma: 10 } }), { preset: 'equilibrado', scale: 1, fine }, { backend: 'wasm' });
    expect(p.denoise.kind).toBe('classic');
    expect(p.models).not.toContain('scunet-real');
  });
});
