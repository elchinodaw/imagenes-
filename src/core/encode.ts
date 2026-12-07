// Codificadores propios que no dependen de <canvas> (sin límites de tamaño de Safari):
// PNG (RGB 8 bits, filtro adaptativo, zlib vía CompressionStream) y ZIP sin compresión para el modo lote.
import { cat, crc32, pngChunk, wbe32 } from './exif';

/** Codifica RGBA (alfa ignorado: la salida es opaca) como PNG RGB de 8 bits con fragmento sRGB. */
export async function encodePng(rgba: Uint8Array | Uint8ClampedArray, w: number, h: number, onProgress?: (f: number) => void): Promise<Uint8Array> {
  const cs = new CompressionStream('deflate');
  const writer = cs.writable.getWriter();
  const compressed = new Response(cs.readable).arrayBuffer();
  const stride = w * 3;
  let prev = new Uint8Array(stride);
  let cur = new Uint8Array(stride);
  const cand = [new Uint8Array(stride + 1), new Uint8Array(stride + 1), new Uint8Array(stride + 1), new Uint8Array(stride + 1), new Uint8Array(stride + 1)];
  const rowsPerChunk = Math.max(1, Math.floor((1 << 20) / (stride + 1)));
  let chunk: Uint8Array[] = [];
  for (let y = 0; y < h; y++) {
    const o = y * w * 4;
    for (let x = 0, i = o, j = 0; x < w; x++, i += 4, j += 3) {
      cur[j] = rgba[i];
      cur[j + 1] = rgba[i + 1];
      cur[j + 2] = rgba[i + 2];
    }
    chunk.push(filterRow(cur, prev, cand).slice());
    [prev, cur] = [cur, prev];
    if (chunk.length >= rowsPerChunk || y === h - 1) {
      await writer.write(cat(chunk) as Uint8Array<ArrayBuffer>);
      chunk = [];
      onProgress?.((y + 1) / h);
    }
  }
  await writer.close();
  const z = new Uint8Array(await compressed);
  const ihdr = new Uint8Array(13);
  wbe32(ihdr, 0, w);
  wbe32(ihdr, 4, h);
  ihdr.set([8, 2, 0, 0, 0], 8); // 8 bits, RGB, deflate, filtro adaptativo, sin entrelazado
  const parts = [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), pngChunk('IHDR', ihdr), pngChunk('sRGB', new Uint8Array([0]))];
  const IDAT = 1 << 20;
  for (let p = 0; p < z.length; p += IDAT) parts.push(pngChunk('IDAT', z.subarray(p, Math.min(z.length, p + IDAT))));
  parts.push(pngChunk('IEND', new Uint8Array(0)));
  return cat(parts);
}

/** Elige por fila el filtro PNG (0–4) con menor suma de valores absolutos (heurística estándar). */
function filterRow(cur: Uint8Array, prev: Uint8Array, cand: Uint8Array[]): Uint8Array {
  const n = cur.length;
  let best = 0;
  let bestSum = Infinity;
  for (let f = 0; f < 5; f++) {
    const out = cand[f];
    out[0] = f;
    let s = 0;
    for (let i = 0; i < n; i++) {
      const a = i >= 3 ? cur[i - 3] : 0;
      const b = prev[i];
      const c = i >= 3 ? prev[i - 3] : 0;
      let v: number;
      if (f === 0) v = cur[i];
      else if (f === 1) v = cur[i] - a;
      else if (f === 2) v = cur[i] - b;
      else if (f === 3) v = cur[i] - ((a + b) >> 1);
      else {
        const p = a + b - c;
        const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        v = cur[i] - (pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
      }
      v &= 255;
      out[i + 1] = v;
      s += v < 128 ? v : 256 - v;
      if (s >= bestSum) break;
    }
    if (s < bestSum) {
      bestSum = s;
      best = f;
    }
  }
  // el candidato elegido pudo cortarse antes por "s >= bestSum" solo si no era el mejor: está completo
  return cand[best];
}

/** Archivo ZIP sin compresión (las imágenes ya están comprimidas). Nombres en UTF-8. */
export function zipStore(files: { name: string; data: Uint8Array; date?: Date }[]): Uint8Array {
  const enc = new TextEncoder();
  const locals: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const f of files) {
    const name = enc.encode(f.name);
    const crc = crc32(f.data);
    const d = f.date ?? new Date();
    const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
    const date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true);
    lh.setUint16(4, 20, true);
    lh.setUint16(6, 0x0800, true); // UTF-8
    lh.setUint16(8, 0, true); // store
    lh.setUint16(10, time, true);
    lh.setUint16(12, date, true);
    lh.setUint32(14, crc, true);
    lh.setUint32(18, f.data.length, true);
    lh.setUint32(22, f.data.length, true);
    lh.setUint16(26, name.length, true);
    locals.push(new Uint8Array(lh.buffer), name, f.data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true);
    ch.setUint16(4, 20, true);
    ch.setUint16(6, 20, true);
    ch.setUint16(8, 0x0800, true);
    ch.setUint16(10, 0, true);
    ch.setUint16(12, time, true);
    ch.setUint16(14, date, true);
    ch.setUint32(16, crc, true);
    ch.setUint32(20, f.data.length, true);
    ch.setUint32(24, f.data.length, true);
    ch.setUint16(28, name.length, true);
    ch.setUint32(42, offset, true);
    central.push(new Uint8Array(ch.buffer), name);
    offset += 30 + name.length + f.data.length;
  }
  const cd = cat(central);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, files.length, true);
  end.setUint16(10, files.length, true);
  end.setUint32(12, cd.length, true);
  end.setUint32(16, offset, true);
  return cat([...locals, cd, new Uint8Array(end.buffer)]);
}
