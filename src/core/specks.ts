// Quitado conservador de motas de polvo (típicas de fotos escaneadas).
// Una "mota" es una manchita pequeña y compacta, mucho más clara u oscura que su entorno, rodeada de una
// zona lisa. No se tocan:
//   - manchitas sobre textura (pasto, grava, pelo): el entorno no es liso;
//   - puntos claros sobre fondo oscuro (estrellas, luces lejanas): el entorno es oscuro;
//   - rostros (brillos de los ojos, lunares).
// Y solo se actúa si hay muchas (densidad típica de un escaneo con polvo): con pocas puede ser contenido real.
import type { FaceBox, Img } from './types';
import { boxFilter } from './filters';

export interface SpeckResult {
  img: Img;
  count: number;
  applied: boolean;
}

/** Para considerar que la foto tiene polvo: al menos 25 motas y 30 por MP, o 80 en total (escaneos grandes). */
export const hasDust = (count: number, mp: number): boolean => count >= 25 && (count / Math.max(0.05, mp) >= 30 || count >= 80);

export function removeSpecks(img: Img, opts: { noiseSigma: number; faces?: FaceBox[]; force?: boolean }): SpeckResult {
  const { w, h } = img;
  const n = w * h;
  const R = img.d.subarray(0, n), G = img.d.subarray(n, 2 * n), B = img.d.subarray(2 * n, 3 * n);
  const Y = new Float32Array(n);
  for (let i = 0; i < n; i++) Y[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
  const M = boxFilter(Y, w, h, 3);
  const s = opts.noiseSigma / 255;
  const thr = Math.max(0.08, 4.5 * s);
  const mp = n / 1e6;
  const maxArea = Math.min(64, Math.round(14 * Math.max(1, Math.sqrt(mp))));
  const maxSide = Math.ceil(2 * Math.sqrt(maxArea)) + 1;
  const flat = Math.max(0.025, 2 * s);
  const minCon = Math.max(0.15, 8 * s);

  // candidatos: +1 más claro, -1 más oscuro que la media local 7x7
  const cand = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    const d = Y[i] - M[i];
    cand[i] = d > thr ? 1 : d < -thr ? -1 : 0;
  }
  const inFace = (x: number, y: number) => (opts.faces ?? []).some((f) => x >= f.x - 0.1 * f.w && x <= f.x + 1.1 * f.w && y >= f.y - 0.1 * f.h && y <= f.y + 1.1 * f.h);

  const label = new Int32Array(n);
  const stack: number[] = [];
  const specks: { px: number[]; x0: number; y0: number; x1: number; y1: number }[] = [];
  let next = 1;
  for (let i = 0; i < n; i++) {
    if (!cand[i] || label[i]) continue;
    const sign = cand[i];
    const px: number[] = [];
    let x0 = w, y0 = h, x1 = 0, y1 = 0;
    let big = false;
    stack.push(i);
    label[i] = next;
    while (stack.length) {
      const p = stack.pop()!;
      if (px.length <= maxArea) px.push(p);
      else big = true;
      const x = p % w, y = (p / w) | 0;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      const nb = [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, y > 0 ? p - w : -1, y < h - 1 ? p + w : -1];
      for (const q of nb) if (q >= 0 && cand[q] === sign && !label[q]) { label[q] = next; stack.push(q); }
    }
    next++;
    if (big || x1 - x0 + 1 > maxSide || y1 - y0 + 1 > maxSide) continue;
    if (x0 < 3 || y0 < 3 || x1 > w - 4 || y1 > h - 4) continue;
    if (inFace((x0 + x1) / 2, (y0 + y1) / 2)) continue;
    specks.push({ px, x0, y0, x1, y1 });
  }

  // verificación con el anillo que rodea a cada candidato
  const mask = new Uint8Array(n);
  const accepted: { core: number[]; ring: number[] }[] = [];
  for (const sp of specks) {
    for (const p of sp.px) mask[p] = 1;
    const core: number[] = [];
    const ring: number[] = [];
    for (let y = sp.y0 - 3; y <= sp.y1 + 3; y++)
      for (let x = sp.x0 - 3; x <= sp.x1 + 3; x++) {
        const p = y * w + x;
        // núcleo = mota dilatada 1 px (incluye el halo de JPEG); anillo = lo demás del recuadro ampliado
        let nearSpeck = false;
        for (let dy = -1; dy <= 1 && !nearSpeck; dy++) for (let dx = -1; dx <= 1; dx++) if (mask[p + dy * w + dx]) { nearSpeck = true; break; }
        (nearSpeck ? core : ring).push(p);
      }
    for (const p of sp.px) mask[p] = 0;
    let m = 0, m2 = 0;
    for (const p of ring) { m += Y[p]; m2 += Y[p] * Y[p]; }
    m /= ring.length;
    const sd = Math.sqrt(Math.max(0, m2 / ring.length - m * m));
    let c = 0;
    for (const p of sp.px) c += Y[p];
    c /= sp.px.length;
    const con = Math.abs(c - m);
    if (sd > flat) continue; // entorno con textura
    if (con < minCon) continue; // poco contraste real con el entorno
    if (con < 6 * sd) continue; // no se distingue lo suficiente del entorno
    if (m < 0.15) continue; // fondo oscuro: estrellas / luces
    accepted.push({ core, ring });
  }

  const count = accepted.length;
  const applied = count > 0 && (opts.force || hasDust(count, mp));
  if (!applied) return { img, count, applied: false };

  // relleno: promedio del anillo ponderado por la inversa de la distancia (sin inventar estructura)
  const out: Img = { w, h, d: img.d.slice() };
  for (const { core, ring } of accepted) {
    for (const p of core) {
      const x = p % w, y = (p / w) | 0;
      let sw = 0, r = 0, g = 0, b = 0;
      for (const q of ring) {
        const dx = (q % w) - x, dy = ((q / w) | 0) - y;
        const wt = 1 / (dx * dx + dy * dy);
        sw += wt;
        r += wt * R[q];
        g += wt * G[q];
        b += wt * B[q];
      }
      out.d[p] = r / sw;
      out.d[n + p] = g / sw;
      out.d[2 * n + p] = b / sw;
    }
  }
  return { img: out, count, applied: true };
}
