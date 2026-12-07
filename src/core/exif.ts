// Metadatos EXIF: extracción desde JPEG/PNG/WebP, saneado y reinserción en el archivo exportado.
// La imagen exportada ya tiene la orientación aplicada y otro tamaño, así que el EXIF se ajusta:
// Orientation = 1, se quita la miniatura (IFD1, quedaría desactualizada) y, si se pide, la ubicación GPS.

const TAG_ORIENTATION = 0x0112;
const TAG_GPS = 0x8825;
const TAG_EXIF_IFD = 0x8769;
const TAG_PIXEL_X = 0xa002;
const TAG_PIXEL_Y = 0xa003;
const TYPE_SIZE = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

/** Devuelve el bloque TIFF ("II*\0…" o "MM\0*…") del EXIF de la foto original, o null. */
export function extractExif(buf: Uint8Array): Uint8Array | null {
  if (buf.length < 12) return null;
  // JPEG: segmento APP1 "Exif\0\0"
  if (buf[0] === 0xff && buf[1] === 0xd8) {
    let p = 2;
    while (p + 4 <= buf.length && buf[p] === 0xff) {
      const m = buf[p + 1];
      if (m === 0xda || m === 0xd9) break;
      const len = (buf[p + 2] << 8) | buf[p + 3];
      if (m === 0xe1 && buf[p + 4] === 0x45 && buf[p + 5] === 0x78 && buf[p + 6] === 0x69 && buf[p + 7] === 0x66) return buf.slice(p + 10, p + 2 + len);
      p += 2 + len;
    }
    return null;
  }
  // PNG: fragmento eXIf
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    let p = 8;
    while (p + 12 <= buf.length) {
      const len = u32be(buf, p);
      const type = String.fromCharCode(buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7]);
      if (type === 'eXIf') return buf.slice(p + 8, p + 8 + len);
      if (type === 'IDAT' || type === 'IEND') break;
      p += 12 + len;
    }
    return null;
  }
  // WebP: fragmento EXIF del contenedor RIFF
  if (str(buf, 0, 4) === 'RIFF' && str(buf, 8, 4) === 'WEBP') {
    let p = 12;
    while (p + 8 <= buf.length) {
      const id = str(buf, p, 4);
      const len = u32le(buf, p + 4);
      if (id === 'EXIF') {
        let d = buf.slice(p + 8, p + 8 + len);
        if (str(d, 0, 6) === 'Exif\0\0') d = d.slice(6);
        return d;
      }
      p += 8 + len + (len & 1);
    }
  }
  return null;
}

/**
 * Sanea un bloque TIFF/EXIF para la foto exportada. Devuelve una copia nueva:
 * Orientation=1, sin IFD1 (miniatura), dimensiones de píxel actualizadas y, con stripGps, sin GPS
 * (se borra el puntero y se ponen a cero los bytes de ese IFD y sus valores).
 */
export function sanitizeExif(tiffIn: Uint8Array, o: { width: number; height: number; stripGps: boolean }): Uint8Array | null {
  const t = tiffIn.slice();
  if (t.length < 8) return null;
  const le = t[0] === 0x49 && t[1] === 0x49;
  if (!le && !(t[0] === 0x4d && t[1] === 0x4d)) return null;
  const r16 = (p: number) => (le ? t[p] | (t[p + 1] << 8) : (t[p] << 8) | t[p + 1]);
  const r32 = (p: number) => (le ? (t[p] | (t[p + 1] << 8) | (t[p + 2] << 16) | (t[p + 3] << 24)) >>> 0 : ((t[p] << 24) | (t[p + 1] << 16) | (t[p + 2] << 8) | t[p + 3]) >>> 0);
  const w16 = (p: number, v: number) => {
    if (le) { t[p] = v & 255; t[p + 1] = (v >> 8) & 255; } else { t[p] = (v >> 8) & 255; t[p + 1] = v & 255; }
  };
  const w32 = (p: number, v: number) => {
    if (le) { t[p] = v & 255; t[p + 1] = (v >>> 8) & 255; t[p + 2] = (v >>> 16) & 255; t[p + 3] = (v >>> 24) & 255; } else { t[p] = (v >>> 24) & 255; t[p + 1] = (v >>> 16) & 255; t[p + 2] = (v >>> 8) & 255; t[p + 3] = v & 255; }
  };
  const ok = (p: number, n: number) => p >= 8 && p + n <= t.length;
  const ifd0 = r32(4);
  if (!ok(ifd0, 2)) return null;
  const n0 = r16(ifd0);
  if (!ok(ifd0 + 2, n0 * 12 + 4)) return null;

  const setSize = (e: number, v: number) => {
    const type = r16(e + 2);
    if (type === 3) w16(e + 8, Math.min(65535, v));
    else if (type === 4) w32(e + 8, v);
  };
  /** Pone a cero un IFD completo (entradas y valores fuera de línea). */
  const zeroIfd = (off: number) => {
    if (!ok(off, 2)) return;
    const n = r16(off);
    if (!ok(off + 2, n * 12 + 4)) return;
    for (let i = 0; i < n; i++) {
      const e = off + 2 + i * 12;
      const size = (TYPE_SIZE[r16(e + 2)] ?? 1) * r32(e + 4);
      if (size > 4) {
        const vo = r32(e + 8);
        if (ok(vo, size)) t.fill(0, vo, vo + size);
      }
    }
    t.fill(0, off, off + 2 + n * 12 + 4);
  };

  const keep: number[] = [];
  for (let i = 0; i < n0; i++) {
    const e = ifd0 + 2 + i * 12;
    const tag = r16(e);
    if (tag === TAG_ORIENTATION) w16(e + 8, 1);
    if (tag === TAG_GPS && o.stripGps) {
      zeroIfd(r32(e + 8));
      continue;
    }
    if (tag === TAG_EXIF_IFD) {
      const sub = r32(e + 8);
      if (ok(sub, 2)) {
        const ns = r16(sub);
        for (let j = 0; j < ns && ok(sub + 2 + j * 12, 12); j++) {
          const se = sub + 2 + j * 12;
          const st = r16(se);
          if (st === TAG_PIXEL_X) setSize(se, o.width);
          if (st === TAG_PIXEL_Y) setSize(se, o.height);
        }
      }
    }
    keep.push(e);
  }
  // reescribe las entradas de IFD0 (sin las quitadas) y corta el enlace a IFD1 (miniatura)
  const entries = keep.map((e) => t.slice(e, e + 12));
  const next = ifd0 + 2 + n0 * 12;
  const ifd1 = r32(next);
  let cut = t.length;
  if (ifd1 && ok(ifd1, 2)) {
    // datos de la miniatura JPEG (JPEGInterchangeFormat 0x0201 / Length 0x0202)
    const n1 = r16(ifd1);
    let jo = 0, jl = 0;
    for (let i = 0; i < n1 && ok(ifd1 + 2 + i * 12, 12); i++) {
      const e = ifd1 + 2 + i * 12;
      if (r16(e) === 0x0201) jo = r32(e + 8);
      if (r16(e) === 0x0202) jl = r32(e + 8);
    }
    if (jo && jl && ok(jo, jl)) {
      t.fill(0, jo, jo + jl);
      if (jo + jl >= t.length - 4 && jo > ifd1) cut = jo; // la miniatura está al final: se recorta
    }
    zeroIfd(ifd1);
  }
  t.fill(0, ifd0 + 2, next + 4);
  w16(ifd0, entries.length);
  entries.forEach((b, i) => t.set(b, ifd0 + 2 + i * 12));
  w32(ifd0 + 2 + entries.length * 12, 0);
  return cut < t.length ? t.slice(0, cut) : t;
}

/** Lee Orientation y si tiene GPS (para tests e interfaz). */
export function exifSummary(tiff: Uint8Array): { orientation: number; hasGps: boolean; gpsBytesNonZero: boolean; hasThumb: boolean; make: string | null } {
  const le = tiff[0] === 0x49;
  const r16 = (p: number) => (le ? tiff[p] | (tiff[p + 1] << 8) : (tiff[p] << 8) | tiff[p + 1]);
  const r32 = (p: number) => (le ? (tiff[p] | (tiff[p + 1] << 8) | (tiff[p + 2] << 16) | (tiff[p + 3] << 24)) >>> 0 : ((tiff[p] << 24) | (tiff[p + 1] << 16) | (tiff[p + 2] << 8) | tiff[p + 3]) >>> 0);
  const ifd0 = r32(4);
  const n = r16(ifd0);
  const s = { orientation: 1, hasGps: false, gpsBytesNonZero: false, hasThumb: r32(ifd0 + 2 + n * 12) !== 0, make: null as string | null };
  for (let i = 0; i < n; i++) {
    const e = ifd0 + 2 + i * 12;
    const tag = r16(e);
    if (tag === TAG_ORIENTATION) s.orientation = r16(e + 8);
    if (tag === TAG_GPS) s.hasGps = true;
    if (tag === 0x010f) {
      const cnt = r32(e + 4);
      const off = cnt > 4 ? r32(e + 8) : e + 8;
      s.make = str(tiff, off, cnt).replace(/\0+$/, '');
    }
  }
  return s;
}

// ---------- inserción en los formatos de salida ----------

export function injectJpeg(jpeg: Uint8Array, tiff: Uint8Array): Uint8Array {
  if (tiff.length + 8 > 65535) return jpeg; // EXIF demasiado grande para un segmento APP1
  // se inserta tras SOI y tras un posible APP0 (JFIF), quitando cualquier APP1 EXIF previo
  let p = 2;
  const parts: Uint8Array[] = [jpeg.subarray(0, 2)];
  if (jpeg[2] === 0xff && jpeg[3] === 0xe0) {
    const len = (jpeg[4] << 8) | jpeg[5];
    parts.push(jpeg.subarray(2, 4 + len));
    p = 4 + len;
  }
  const seg = new Uint8Array(10 + tiff.length);
  const len = 8 + tiff.length;
  seg.set([0xff, 0xe1, len >> 8, len & 255, 0x45, 0x78, 0x69, 0x66, 0, 0]);
  seg.set(tiff, 10);
  parts.push(seg, jpeg.subarray(p));
  return cat(parts);
}

export function injectPng(png: Uint8Array, tiff: Uint8Array): Uint8Array {
  // eXIf debe ir antes del primer IDAT: se inserta justo después de IHDR
  const ihdrEnd = 8 + 12 + u32be(png, 8);
  return cat([png.subarray(0, ihdrEnd), pngChunk('eXIf', tiff), png.subarray(ihdrEnd)]);
}

export function injectWebp(webp: Uint8Array, tiff: Uint8Array, width: number, height: number): Uint8Array {
  if (str(webp, 0, 4) !== 'RIFF' || str(webp, 8, 4) !== 'WEBP') return webp;
  const chunks: Uint8Array[] = [];
  let p = 12;
  let flags = 0;
  let hasVP8X = false;
  while (p + 8 <= webp.length) {
    const id = str(webp, p, 4);
    const len = u32le(webp, p + 4);
    const total = 8 + len + (len & 1);
    if (id === 'VP8X') {
      hasVP8X = true;
      flags = webp[p + 8];
    } else if (id !== 'EXIF') chunks.push(webp.subarray(p, p + total));
    if (id === 'ALPH' || (id === 'VP8L' && hasAlphaVP8L(webp, p + 8))) flags |= 0x10;
    p += total;
  }
  void hasVP8X;
  const x = new Uint8Array(18);
  x.set([0x56, 0x50, 0x38, 0x58, 10, 0, 0, 0]);
  x[8] = flags | 0x08; // bit EXIF
  const w1 = width - 1, h1 = height - 1;
  x.set([w1 & 255, (w1 >> 8) & 255, (w1 >> 16) & 255, h1 & 255, (h1 >> 8) & 255, (h1 >> 16) & 255], 12);
  const ex = new Uint8Array(8 + tiff.length + (tiff.length & 1));
  ex.set([0x45, 0x58, 0x49, 0x46]);
  wle32(ex, 4, tiff.length);
  ex.set(tiff, 8);
  const body = cat([x, ...chunks, ex]);
  const head = new Uint8Array(12);
  head.set([0x52, 0x49, 0x46, 0x46]);
  wle32(head, 4, body.length + 4);
  head.set([0x57, 0x45, 0x42, 0x50], 8);
  return cat([head, body]);
}

function hasAlphaVP8L(b: Uint8Array, p: number): boolean {
  // cabecera VP8L: firma 0x2f + 14 bits ancho + 14 bits alto + 1 bit alpha
  if (b[p] !== 0x2f) return false;
  return ((b[p + 4] >> 4) & 1) === 1;
}

// ---------- utilidades ----------
export function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  wbe32(out, 0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  wbe32(out, 8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

let CRC_TABLE: Uint32Array | null = null;
export function crc32(d: Uint8Array, crc = 0): number {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let c = ~crc >>> 0;
  for (let i = 0; i < d.length; i++) c = CRC_TABLE[(c ^ d[i]) & 255] ^ (c >>> 8);
  return ~c >>> 0;
}

export function cat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}
const str = (b: Uint8Array, p: number, n: number) => String.fromCharCode(...b.subarray(p, p + n));
const u32be = (b: Uint8Array, p: number) => ((b[p] << 24) | (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3]) >>> 0;
const u32le = (b: Uint8Array, p: number) => (b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)) >>> 0;
export const wbe32 = (b: Uint8Array, p: number, v: number) => {
  b[p] = (v >>> 24) & 255;
  b[p + 1] = (v >>> 16) & 255;
  b[p + 2] = (v >>> 8) & 255;
  b[p + 3] = v & 255;
};
export const wle32 = (b: Uint8Array, p: number, v: number) => {
  b[p] = v & 255;
  b[p + 1] = (v >>> 8) & 255;
  b[p + 2] = (v >>> 16) & 255;
  b[p + 3] = (v >>> 24) & 255;
};
