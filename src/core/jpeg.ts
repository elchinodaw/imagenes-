// Lectura mínima de la estructura JPEG: tablas de cuantización (calidad estimada) y segmento EXIF.

const STD_LUMA = [
  16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100,
  103, 99,
];

export interface JpegInfo {
  isJpeg: boolean;
  quality: number | null;
  exif: Uint8Array | null; // segmento APP1 completo (incluye marcador), para reinsertar al exportar
  orientation: number;
}

export function parseJpeg(buf: Uint8Array): JpegInfo {
  const info: JpegInfo = { isJpeg: false, quality: null, exif: null, orientation: 1 };
  if (buf.length < 4 || buf[0] !== 0xff || buf[1] !== 0xd8) return info;
  info.isJpeg = true;
  let p = 2;
  while (p + 4 <= buf.length) {
    if (buf[p] !== 0xff) {
      p++;
      continue;
    }
    const marker = buf[p + 1];
    if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      p += 2;
      continue;
    }
    if (marker === 0xda || marker === 0xd9) break; // inicio de datos de imagen
    const len = (buf[p + 2] << 8) | buf[p + 3];
    const seg = p + 4;
    if (marker === 0xdb) {
      let q = seg;
      while (q < p + 2 + len) {
        const pq = buf[q] >> 4;
        const tq = buf[q] & 15;
        q++;
        const table: number[] = [];
        for (let i = 0; i < 64; i++) {
          table.push(pq ? (buf[q] << 8) | buf[q + 1] : buf[q]);
          q += pq ? 2 : 1;
        }
        if (tq === 0 && info.quality === null) info.quality = estimateQuality(table);
      }
    } else if (marker === 0xe1 && info.exif === null) {
      const hdr = String.fromCharCode(...buf.subarray(seg, seg + 4));
      if (hdr === 'Exif') {
        info.exif = buf.slice(p, p + 2 + len);
        info.orientation = readOrientation(buf.subarray(seg + 6, p + 2 + len));
      }
    }
    p += 2 + len;
  }
  return info;
}

/** Calidad IJG equivalente a partir de la tabla de luminancia (el orden zigzag no altera la suma). */
export function estimateQuality(table: number[]): number {
  let s = 0;
  let sStd = 0;
  for (let i = 0; i < 64; i++) {
    s += table[i];
    sStd += STD_LUMA[i];
  }
  const scale = (s * 100) / sStd;
  const q = scale <= 100 ? (200 - scale) / 2 : 5000 / scale;
  return Math.max(1, Math.min(100, Math.round(q)));
}

function readOrientation(tiff: Uint8Array): number {
  if (tiff.length < 8) return 1;
  const le = tiff[0] === 0x49;
  const u16 = (o: number) => (le ? tiff[o] | (tiff[o + 1] << 8) : (tiff[o] << 8) | tiff[o + 1]);
  const u32 = (o: number) => (le ? (tiff[o] | (tiff[o + 1] << 8) | (tiff[o + 2] << 16) | (tiff[o + 3] << 24)) >>> 0 : ((tiff[o] << 24) | (tiff[o + 1] << 16) | (tiff[o + 2] << 8) | tiff[o + 3]) >>> 0);
  const ifd = u32(4);
  if (ifd + 2 > tiff.length) return 1;
  const n = u16(ifd);
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12;
    if (e + 12 > tiff.length) break;
    if (u16(e) === 0x0112) return u16(e + 8) || 1;
  }
  return 1;
}

/**
 * Bloqueo JPEG medido en la imagen: relación entre la diferencia media en los bordes de bloque 8x8
 * y dentro de los bloques. ~1 = sin bloques; >1.3 = artefactos visibles.
 */
export function blockiness(Y: Float32Array, w: number, h: number): number {
  let edge = 0, inner = 0, ne = 0, ni = 0;
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 1; x < w; x++) {
      const d = Math.abs(Y[o + x] - Y[o + x - 1]);
      if (x % 8 === 0) {
        edge += d;
        ne++;
      } else if (x % 8 === 4) {
        inner += d;
        ni++;
      }
    }
  }
  for (let y = 1; y < h; y++) {
    const o = y * w;
    const m = y % 8;
    if (m !== 0 && m !== 4) continue;
    for (let x = 0; x < w; x++) {
      const d = Math.abs(Y[o + x] - Y[o - w + x]);
      if (m === 0) {
        edge += d;
        ne++;
      } else {
        inner += d;
        ni++;
      }
    }
  }
  if (ne === 0 || ni === 0) return 1;
  return edge / ne / (inner / ni + 1e-4);
}
