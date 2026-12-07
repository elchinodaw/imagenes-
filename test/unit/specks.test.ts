import { describe, it, expect } from 'vitest';
import { removeSpecks, hasDust } from '../../src/core/specks';
import type { Img } from '../../src/core/types';

/** Imagen plana RGB (planar, 0..1) con valor v y ruido determinista pequeño. */
function flat(w: number, h: number, v: number, seed = 1): Img {
  const d = new Float32Array(w * h * 3);
  let s = seed;
  for (let i = 0; i < d.length; i++) {
    s = (s * 1103515245 + 12345) >>> 0;
    d[i] = v + ((s >>> 8) / 2 ** 24 - 0.5) * 0.01;
  }
  return { w, h, d };
}
function dot(img: Img, x: number, y: number, r: number, v: number) {
  const n = img.w * img.h;
  for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) {
    if (i * i + j * j > r * r) continue;
    const p = (y + j) * img.w + x + i;
    for (let c = 0; c < 3; c++) img.d[c * n + p] = v;
  }
}
const lum = (img: Img, x: number, y: number) => img.d[y * img.w + x];

describe('motas de polvo', () => {
  it('quita motas claras y oscuras sobre fondo liso cuando hay muchas', () => {
    const img = flat(400, 400, 0.5);
    const pts: [number, number, number][] = [];
    for (let k = 0; k < 60; k++) pts.push([20 + (k % 10) * 36, 20 + Math.floor(k / 10) * 60, k % 2 ? 0.95 : 0.1]);
    for (const [x, y, v] of pts) dot(img, x, y, 1, v);
    const r = removeSpecks(img, { noiseSigma: 1 });
    expect(r.applied).toBe(true);
    expect(r.count).toBeGreaterThanOrEqual(55);
    for (const [x, y] of pts) expect(Math.abs(lum(r.img, x, y) - 0.5)).toBeLessThan(0.05);
  });

  it('con pocas motas no actúa (puede ser contenido real), salvo forzado', () => {
    const img = flat(400, 400, 0.5);
    for (let k = 0; k < 5; k++) dot(img, 50 + k * 60, 200, 1, 0.95);
    expect(removeSpecks(img, { noiseSigma: 1 }).applied).toBe(false);
    expect(removeSpecks(img, { noiseSigma: 1, force: true }).applied).toBe(true);
  });

  it('no toca estrellas sobre fondo oscuro', () => {
    const img = flat(400, 400, 0.04);
    for (let k = 0; k < 80; k++) dot(img, 20 + (k % 10) * 36, 20 + Math.floor(k / 10) * 45, 1, 0.9);
    const r = removeSpecks(img, { noiseSigma: 1 });
    expect(r.count).toBe(0);
    expect(r.applied).toBe(false);
  });

  it('no toca puntos sobre textura (entorno no liso)', () => {
    const img = flat(300, 300, 0.5);
    const n = 300 * 300;
    for (let y = 0; y < 300; y++) for (let x = 0; x < 300; x++) {
      const t = 0.5 + 0.2 * Math.sin(x * 1.3) * Math.cos(y * 1.7);
      for (let c = 0; c < 3; c++) img.d[c * n + y * 300 + x] = t;
    }
    for (let k = 0; k < 60; k++) dot(img, 15 + (k % 10) * 28, 15 + Math.floor(k / 10) * 45, 1, 0.98);
    const r = removeSpecks(img, { noiseSigma: 1 });
    expect(r.applied).toBe(false);
  });

  it('umbral de densidad', () => {
    expect(hasDust(11, 0.4)).toBe(false);
    expect(hasDust(30, 0.5)).toBe(true);
    expect(hasDust(30, 4)).toBe(false);
    expect(hasDust(90, 12)).toBe(true);
  });
});
