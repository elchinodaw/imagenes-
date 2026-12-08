// Prueba de restauración de caras: guarda recorte alineado y resultado de CodeFormer por cara.
// Uso: OUT=dir KIND=w16|fp16 W=0.5 npx tsx scripts/dev/face-test.ts foto.jpg
import { writeFileSync, mkdirSync, readFileSync } from 'node:fs';
import { PNG } from 'pngjs';
import { loadRGBA } from './load';
import { NodeRunner } from './node-runner';
import { fromRGBA } from '../../src/core/image';
import { parseJpeg } from '../../src/core/jpeg';
import { analyze } from '../../src/core/pipeline';
import { restoreFaces, alignedCrop, FACE_SIZE } from '../../src/core/facerestore';

const out = process.env.OUT || 'test/out/faces';
mkdirSync(out, { recursive: true });
const savePlanar = (p: string, d: Float32Array, s: number) => {
  const png = new PNG({ width: s, height: s });
  for (let i = 0; i < s * s; i++) for (let c = 0; c < 3; c++) png.data[4 * i + c] = Math.round(Math.min(1, Math.max(0, d[c * s * s + i])) * 255);
  for (let i = 0; i < s * s; i++) png.data[4 * i + 3] = 255;
  writeFileSync(p, PNG.sync.write(png));
};
const file = process.argv[2];
const img = fromRGBA(loadRGBA(file));
const runner = new NodeRunner('public/models', (process.env.KIND as 'w16' | 'fp16') || 'w16');
const ctx = { runner, progress: () => {}, cancelled: () => false };
const diag = await analyze(img, parseJpeg(new Uint8Array(readFileSync(file))).quality, ctx);
console.log('caras', diag.faces.map((f) => ({ x: Math.round(f.x), y: Math.round(f.y), w: Math.round(f.w), lm: f.lm?.map(Math.round) })));
const t = performance.now();
const r = await restoreFaces(img, diag.faces, runner, Number(process.env.W ?? 0.5));
console.log('ms', Math.round(performance.now() - t));
r.forEach((f, k) => {
  savePlanar(`${out}/cara${k}_recorte.png`, alignedCrop(img, f.toTpl), FACE_SIZE);
  savePlanar(`${out}/cara${k}_restaurada.png`, f.pyr[0].d, FACE_SIZE);
});
