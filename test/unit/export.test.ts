import { describe, it, expect } from 'vitest';
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { crc32, extractExif, sanitizeExif, exifSummary, injectJpeg, injectPng, injectWebp } from '../../src/core/exif';
import { encodePng, zipStore } from '../../src/core/encode';

/** TIFF/EXIF sintético (little endian): IFD0 {Make, Orientation=6, ExifIFD, GPS}, ExifIFD {PixelX, PixelY}, GPS {Lat}, IFD1 con miniatura al final. */
function makeTiff(): { tiff: Uint8Array; latBytes: number[] } {
  const b: number[] = [];
  const u16 = (v: number) => b.push(v & 255, (v >> 8) & 255);
  const u32 = (v: number) => b.push(v & 255, (v >> 8) & 255, (v >> 16) & 255, (v >>> 24) & 255);
  const entry = (tag: number, type: number, count: number, value: number) => { u16(tag); u16(type); u32(count); u32(value); };
  // offsets
  const ifd0 = 8, n0 = 4;
  const makeOff = ifd0 + 2 + n0 * 12 + 4; // "Canon\0" (6 bytes)
  const exifOff = makeOff + 6;
  const nE = 2;
  const gpsOff = exifOff + 2 + nE * 12 + 4;
  const nG = 1;
  const latOff = gpsOff + 2 + nG * 12 + 4; // 3 rationales = 24 bytes
  const ifd1 = latOff + 24;
  const n1 = 2;
  const thumbOff = ifd1 + 2 + n1 * 12 + 4;
  const thumb = Array.from({ length: 40 }, (_, i) => 0xd0 + (i % 7));
  b.push(0x49, 0x49); u16(42); u32(ifd0);
  u16(n0);
  entry(0x010f, 2, 6, makeOff);
  entry(0x0112, 3, 1, 6);
  entry(0x8769, 4, 1, exifOff);
  entry(0x8825, 4, 1, gpsOff);
  u32(ifd1);
  for (const c of 'Canon\0') b.push(c.charCodeAt(0));
  u16(nE); entry(0xa002, 4, 1, 4000); entry(0xa003, 4, 1, 3000); u32(0);
  u16(nG); entry(0x0002, 5, 3, latOff); u32(0);
  const latBytes: number[] = [];
  for (const v of [34, 1, 36, 1, 1234, 100]) { const s = b.length; u32(v); latBytes.push(...b.slice(s)); }
  u16(n1); entry(0x0201, 4, 1, thumbOff); entry(0x0202, 4, 1, thumb.length); u32(0);
  b.push(...thumb);
  return { tiff: new Uint8Array(b), latBytes };
}
const has = (hay: Uint8Array, needle: number[]) => {
  outer: for (let i = 0; i + needle.length <= hay.length; i++) {
    for (let j = 0; j < needle.length; j++) if (hay[i + j] !== needle[j]) continue outer;
    return true;
  }
  return false;
};

describe('EXIF', () => {
  it('sanea: orientación 1, sin GPS (bytes a cero), sin miniatura, tamaño actualizado', () => {
    const { tiff, latBytes } = makeTiff();
    const before = exifSummary(tiff);
    expect(before).toMatchObject({ orientation: 6, hasGps: true, hasThumb: true, make: 'Canon' });
    const s = sanitizeExif(tiff, { width: 8000, height: 6000, stripGps: true })!;
    const after = exifSummary(s);
    expect(after).toMatchObject({ orientation: 1, hasGps: false, hasThumb: false, make: 'Canon' });
    expect(has(s, latBytes.slice(0, 8))).toBe(false); // la latitud ya no está en el archivo
    expect(s.length).toBeLessThan(tiff.length); // miniatura recortada
    expect(has(s, [0x40, 0x1f, 0, 0])).toBe(true); // 8000 en PixelXDimension
    const keep = sanitizeExif(tiff, { width: 10, height: 10, stripGps: false })!;
    expect(exifSummary(keep).hasGps).toBe(true);
  });

  it('se inserta y se vuelve a leer en JPEG, PNG y WebP', async () => {
    const { tiff } = makeTiff();
    const s = sanitizeExif(tiff, { width: 3, height: 2, stripGps: true })!;
    const rgba = new Uint8Array(3 * 2 * 4).fill(128);
    const j = new Uint8Array(jpeg.encode({ data: Buffer.from(rgba), width: 3, height: 2 }, 95).data);
    const j2 = injectJpeg(j, s);
    expect(extractExif(j2)).toEqual(s);
    expect(jpeg.decode(Buffer.from(j2)).width).toBe(3);
    const p = await encodePng(rgba, 3, 2);
    const p2 = injectPng(p, s);
    expect(extractExif(p2)).toEqual(s);
    expect(PNG.sync.read(Buffer.from(p2)).width).toBe(3);
    for (const hex of [
      '524946461e000000574542505650384c110000002f0240000007508f2217a5ff8188e87f0000',
      '524946463c000000574542505650382030000000d001009d012a0300020000c01225a00274ba01f80003b000fef936cfff3b06c4bb5e39fffb8f2fdc797ee3cbff714000',
    ]) {
      const w = Uint8Array.from(hex.match(/../g)!.map((h) => parseInt(h, 16)));
      const w2 = injectWebp(w, s, 3, 2);
      expect(extractExif(w2)).toEqual(s);
      const riffLen = w2[4] | (w2[5] << 8) | (w2[6] << 16) | (w2[7] << 24);
      expect(riffLen + 8).toBe(w2.length);
      if (process.platform === 'linux') {
        const d = mkdtempSync(join(tmpdir(), 'webp-'));
        writeFileSync(join(d, 'x.webp'), w2);
        // ImageMagick debe poder decodificarlo (contenedor VP8X válido)
        try {
          expect(execFileSync('identify', ['-format', '%wx%h', join(d, 'x.webp')]).toString()).toBe('3x2');
        } finally {
          rmSync(d, { recursive: true, force: true });
        }
      }
    }
  });
});

describe('codificadores', () => {
  it('crc32 estándar', () => {
    expect(crc32(new TextEncoder().encode('123456789'))).toBe(0xcbf43926);
  });

  it('PNG propio: ida y vuelta exacta', async () => {
    const w = 61, h = 37;
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = (i * 7) & 255;
      rgba[i * 4 + 1] = ((i % w) * 4) & 255;
      rgba[i * 4 + 2] = (Math.sin(i) * 127 + 128) & 255;
      rgba[i * 4 + 3] = 255;
    }
    const png = PNG.sync.read(Buffer.from(await encodePng(rgba, w, h)));
    expect([png.width, png.height]).toEqual([w, h]);
    expect(Buffer.compare(png.data, Buffer.from(rgba))).toBe(0);
  });

  it('ZIP sin compresión válido', () => {
    const z = zipStore([
      { name: 'foto-mejorada.jpg', data: new Uint8Array([1, 2, 3]) },
      { name: 'año ñandú.png', data: new Uint8Array(1000).fill(7) },
    ]);
    const d = mkdtempSync(join(tmpdir(), 'zip-'));
    writeFileSync(join(d, 'a.zip'), z);
    let out: string;
    try {
      out = execFileSync('unzip', ['-t', join(d, 'a.zip')]).toString();
    } finally {
      rmSync(d, { recursive: true, force: true });
    }
    expect(out).toMatch(/No errors detected/);
    expect(out).toMatch(/ñandú/);
  });
});
