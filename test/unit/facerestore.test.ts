import { describe, it, expect } from 'vitest';
import { fitSimilarity, invertSim, alignedCrop, FACE_SIZE } from '../../src/core/facerestore';
import type { Img } from '../../src/core/types';

describe('restauración de caras: alineación', () => {
  it('recupera una similitud exacta (rotación + escala + traslación)', () => {
    const ang = 0.3, sc = 1.7, tx = 40, ty = -12;
    const a = sc * Math.cos(ang), b = sc * Math.sin(ang);
    const src = [10, 20, 80, 25, 45, 60, 20, 90, 75, 95];
    const dst = src.map((_, i) => (i % 2 === 0 ? a * src[i] - b * src[i + 1] + tx : b * src[i - 1] + a * src[i] + ty));
    const s = fitSimilarity(src, dst);
    expect(s.a).toBeCloseTo(a, 6);
    expect(s.b).toBeCloseTo(b, 6);
    expect(s.tx).toBeCloseTo(tx, 6);
    expect(s.ty).toBeCloseTo(ty, 6);
    const inv = invertSim(s);
    const [x, y] = [inv.a * dst[0] - inv.b * dst[1] + inv.tx, inv.b * dst[0] + inv.a * dst[1] + inv.ty];
    expect(x).toBeCloseTo(src[0], 6);
    expect(y).toBeCloseTo(src[1], 6);
  });

  it('el recorte alineado con la identidad copia la imagen', () => {
    const w = FACE_SIZE, h = FACE_SIZE, n = w * h;
    const d = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { d[i] = (i % w) / w; d[n + i] = Math.floor(i / w) / h; d[2 * n + i] = 0.5; }
    const img: Img = { w, h, d };
    const c = alignedCrop(img, { a: 1, b: 0, tx: 0, ty: 0 });
    let max = 0;
    for (let i = 0; i < d.length; i++) max = Math.max(max, Math.abs(c[i] - d[i]));
    expect(max).toBeLessThan(1e-5);
  });
});
