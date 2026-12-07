import { readFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import jpeg from 'jpeg-js';
import type { RGBA8 } from '../../src/core/types';
export function loadRGBA(path: string): RGBA8 {
  const buf = readFileSync(path);
  if (path.endsWith('.png')) {
    const p = PNG.sync.read(buf);
    return { w: p.width, h: p.height, data: new Uint8ClampedArray(p.data.buffer, p.data.byteOffset, p.data.length) };
  }
  const j = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 2048 });
  return { w: j.width, h: j.height, data: new Uint8ClampedArray(j.data.buffer) };
}
