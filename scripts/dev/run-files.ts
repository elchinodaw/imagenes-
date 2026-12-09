// Procesa archivos sueltos (por ejemplo, fotos del usuario) y guarda original ampliado + resultado.
// Uso: OUT=dir PRESET=maximo SCALE=4 npx tsx scripts/dev/run-files.ts foto1.jpg foto2.jpg
// Modo Ultra sin red: CLOUD=salida_x4_de_la_nube.png (una sola foto); NOFACES=1 omite el restaurador de caras.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { basename } from 'node:path';
import { PNG } from 'pngjs';
import { loadRGBA } from './load';
import { NodeRunner } from './node-runner';
import { fromRGBA } from '../../src/core/image';
import { parseJpeg } from '../../src/core/jpeg';
import { analyze, enhance, makePlan, upscaleOriginal } from '../../src/core/pipeline';
import type { EnhanceOptions, RGBA8 } from '../../src/core/types';

const save = (p: string, im: RGBA8) => { const png = new PNG({ width: im.w, height: im.h }); png.data = Buffer.from(im.data.buffer); writeFileSync(p, PNG.sync.write(png)); };
const outDir = process.env.OUT || 'test/out/files';
mkdirSync(outDir, { recursive: true });
const runner = new NodeRunner();
const scaleEnv = process.env.SCALE || 'auto';
for (const p of process.argv.slice(2)) {
  const name = basename(p).replace(/\.\w+$/, '');
  const img = fromRGBA(loadRGBA(p));
  const jq = parseJpeg(new Uint8Array(readFileSync(p))).quality;
  const ctx = { runner, progress: () => {}, cancelled: () => false };
  const diag = await analyze(img, jq, ctx);
  const opts: EnhanceOptions = { preset: (process.env.PRESET as EnhanceOptions['preset']) || 'equilibrado', scale: scaleEnv === 'auto' ? 'auto' : (Number(scaleEnv) as 1 | 2 | 4), fine: { noise: 1, detail: 1, clarity: 1, color: 1, grain: 1 } };
  if (process.env.CLOUD) opts.ultra = true;
  if (process.env.NOFACES) opts.faceRestore = false;
  const plan = makePlan(diag, opts, { backend: 'webgpu' });
  if (process.env.SCU) { plan.denoise = { kind: 'scunet', strength: Number(process.env.SCU) }; if (!plan.models.includes('scunet-real')) plan.models.unshift('scunet-real'); }
  if (process.env.SRMIX) plan.srMix = Number(process.env.SRMIX);
  if (process.env.FACEP) plan.faceProtect = Number(process.env.FACEP);
  const t = performance.now();
  const r = await enhance(img, diag, plan, ctx, process.env.CLOUD ? fromRGBA(loadRGBA(process.env.CLOUD)) : undefined);
  save(`${outDir}/${name}_ia.png`, r.rgba);
  save(`${outDir}/${name}_orig.png`, upscaleOriginal(img, plan.outW, plan.outH));
  console.log(name, JSON.stringify({ jq, labels: diag.labels.map((l) => l.text), faces: diag.faces.length, noise: diag.noise, out: `${plan.outW}x${plan.outH}`, denoise: plan.denoise, sr: plan.sr.model, srMix: plan.srMix, intensity: plan.suggestedIntensity, ms: Math.round(performance.now() - t) }));
}
