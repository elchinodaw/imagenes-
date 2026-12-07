import { describe, it, expect } from 'vitest';
import { newImg, resize } from '../../src/core/image';
import { enhance, makePlan } from '../../src/core/pipeline';
import type { ModelRunner } from '../../src/ml/models';
import type { Diagnosis, Img } from '../../src/core/types';

/** "Modelo" de prueba determinista y local (x4 bicúbico): permite comprobar que el teselado no deja costuras. */
const fakeRunner: ModelRunner = {
  backend: 'wasm',
  async run(_id, input, dims) {
    const [, , h, w] = dims;
    const im: Img = { w, h, d: input };
    const o = resize(im, w * 4, h * 4, 'cubic');
    return { data: o.d, dims: [1, 3, h * 4, w * 4] };
  },
  async runAll() { return {}; },
  async release() {},
};

function synth(w: number, h: number): Img {
  const im = newImg(w, h);
  const n = w * h;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    im.d[i] = 0.5 + 0.4 * Math.sin(x * 0.21) * Math.cos(y * 0.17);
    im.d[n + i] = 0.5 + 0.3 * Math.sin((x + y) * 0.05);
    im.d[2 * n + i] = (x ^ y) & 16 ? 0.8 : 0.2;
  }
  return im;
}
const diag = (w: number, h: number): Diagnosis => ({
  width: w, height: h, megapixels: (w * h) / 1e6,
  exposure: { p01: 0.02, p50: 0.4, p99: 0.95, mean: 0.4, clipLow: 0, clipHigh: 0, evOffset: 0 },
  noise: { sigma: 1, chroma: 1 }, sharpness: { score: 0.5, ratio: 0.7 }, jpeg: { quality: null, blockiness: 1 }, faces: [],
  color: { gains: [1, 1, 1], castStrength: 0, dominantLegit: 0, neutralFraction: 0.1 },
  dynamicRange: { stops: 7, key: 0, lowContrast: 0 }, severity: 0.3, labels: [],
});
const ctx = { runner: fakeRunner, progress: () => {}, cancelled: () => false };
const fine = { noise: 1, detail: 1, clarity: 1, color: 1, grain: 0 };

describe('pipeline por teselas y franjas', () => {
  it('el resultado no depende del tamaño de tesela (sin costuras) a x2 y x1', async () => {
    const img = synth(300, 220);
    for (const scale of [2, 1] as const) {
      const d = diag(img.w, img.h);
      const base = makePlan(d, { preset: 'equilibrado', scale, fine, noTone: true }, { backend: 'wasm' });
      const a = await enhance(img, d, { ...base, sr: { ...base.sr, tile: 96, margin: 16 }, grain: 0 }, ctx);
      const b = await enhance(img, d, { ...base, sr: { ...base.sr, tile: 256, margin: 16 }, grain: 0 }, ctx);
      let maxd = 0;
      for (let i = 0; i < a.rgba.data.length; i++) maxd = Math.max(maxd, Math.abs(a.rgba.data[i] - b.rgba.data[i]));
      // diferencias de 1-2 niveles por el tramado/redondeo son aceptables; costuras darían saltos grandes
      expect(maxd).toBeLessThanOrEqual(3);
    }
  });
  it('cancelar detiene el proceso con CancelledError', async () => {
    const img = synth(200, 200);
    const d = diag(img.w, img.h);
    const p = makePlan(d, { preset: 'equilibrado', scale: 2, fine }, { backend: 'wasm' });
    await expect(enhance(img, d, p, { ...ctx, cancelled: () => true })).rejects.toThrow('cancelado');
  });
  it('produce el tamaño pedido y valores válidos', async () => {
    const img = synth(123, 77);
    const d = diag(img.w, img.h);
    const p = makePlan(d, { preset: 'maximo', scale: 2, fine }, { backend: 'wasm' });
    const r = await enhance(img, d, p, ctx);
    expect(r.rgba.w).toBe(246);
    expect(r.rgba.h).toBe(154);
    expect(r.rgba.data.length).toBe(246 * 154 * 4);
  });
});
