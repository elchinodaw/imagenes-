import { describe, it, expect } from 'vitest';
import { newImg, resize, resampleRegion, cropReflect, reflect } from '../../src/core/image';

function rnd(w: number, h: number, seed = 1) {
  const im = newImg(w, h);
  let s = seed;
  for (let i = 0; i < im.d.length; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; im.d[i] = (s % 1000) / 1000; }
  return im;
}

describe('remuestreo', () => {
  it('resampleRegion por franjas coincide con resize completo (incluidos los bordes)', () => {
    const src = rnd(37, 29);
    for (const [W, H, k] of [[74, 58, 'cubic'], [148, 116, 'cubic'], [19, 15, 'lanczos3'], [50, 40, 'lanczos3']] as const) {
      const full = resize(src, W, H, k);
      const n = W * H;
      for (const [y0, rows] of [[0, 3], [5, 7], [H - 4, 4], [0, H]]) {
        const part = resampleRegion(src, 0, 0, src.w, src.h, W, H, 0, y0, W, rows, k);
        for (let c = 0; c < 3; c++)
          for (let y = 0; y < rows; y++)
            for (let x = 0; x < W; x++)
              expect(Math.abs(part.d[c * W * rows + y * W + x] - full.d[c * n + (y0 + y) * W + x])).toBeLessThan(1e-5);
      }
    }
  });
  it('resize de factor 1 es identidad', () => {
    const src = rnd(16, 12);
    const r = resize(src, 16, 12, 'cubic');
    for (let i = 0; i < src.d.length; i++) expect(Math.abs(r.d[i] - src.d[i])).toBeLessThan(1e-6);
  });
  it('reflect y cropReflect', () => {
    expect([-2, -1, 0, 4, 5, 6].map((i) => reflect(i, 5))).toEqual([2, 1, 0, 4, 3, 2]);
    const src = rnd(8, 8);
    const c = cropReflect(src, -2, -2, 12, 12);
    expect(c.d[2 * 12 + 2]).toBe(src.d[0]);
  });
});
