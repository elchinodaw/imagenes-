// Procesa casos del set de prueba en Node y guarda: IA, clásico (bicúbica + ajuste) y original ampliado.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { PNG } from 'pngjs';
import { loadRGBA } from './load';
import { NodeRunner } from './node-runner';
import { fromRGBA } from '../../src/core/image';
import { parseJpeg } from '../../src/core/jpeg';
import { analyze, enhance, makePlan, upscaleOriginal } from '../../src/core/pipeline';
import type { EnhanceOptions, RGBA8 } from '../../src/core/types';

const save = (p: string, im: RGBA8) => { const png = new PNG({ width: im.w, height: im.h }); png.data = Buffer.from(im.data.buffer); writeFileSync(p, PNG.sync.write(png)); };
const cases = JSON.parse(readFileSync('test/images/cases.json', 'utf8'));
const only = process.argv.slice(2);
const backend = (process.env.BACKEND as 'webgpu' | 'wasm') || 'webgpu'; // planifica como si hubiera WebGPU (SCUNet), salvo BACKEND=wasm
const outDir = process.env.OUT || 'test/out/node';
mkdirSync(outDir, { recursive: true });
const runner = new NodeRunner();
const log: Record<string, unknown> = {};
for (const [name, c] of Object.entries<any>(cases)) {
  if (only.length && !only.some((o) => name.startsWith(o))) continue;
  const p = 'test/images/' + c.input;
  const img = fromRGBA(loadRGBA(p));
  const jq = parseJpeg(new Uint8Array(readFileSync(p))).quality;
  const ctx = { runner, progress: () => {}, cancelled: () => false };
  const diag = await analyze(img, jq, ctx);
  const scale = c.ref && c.refScale > 1 ? c.refScale : c.ref ? 1 : 'auto';
  const opts: EnhanceOptions = { preset: (process.env.PRESET as any) || 'equilibrado', scale, fine: { noise: 1, detail: 1, clarity: 1, color: 1, grain: 1 }, despeckle: process.env.DESPECKLE !== '0' };
  const ov = (p: any) => {
    if (process.env.SCU_S) p.denoise.strength *= Number(process.env.SCU_S);
    return p;
  };
  const plan = ov(makePlan(diag, opts, { backend }));
  const t = performance.now();
  const ai = await enhance(img, diag, plan, ctx);
  const tAI = performance.now() - t;
  const cplan = makePlan(diag, { ...opts, classicOnly: true }, { backend });
  const cl = await enhance(img, diag, { ...cplan, outW: plan.outW, outH: plan.outH, outScale: plan.outScale }, { ...ctx, runner: null });
  // versiones "solo restauración" (sin ajuste tonal) para métricas justas contra la referencia
  if (c.ref) {
    const rp = ov(makePlan(diag, { ...opts, noTone: true }, { backend }));
    const rpg = { ...rp, grain: 0 };
    save(`${outDir}/${name}_ia_rest.png`, (await enhance(img, diag, rpg, ctx)).rgba);
    const rc = makePlan(diag, { ...opts, noTone: true, classicOnly: true }, { backend });
    save(`${outDir}/${name}_clasico_rest.png`, (await enhance(img, diag, { ...rc, grain: 0, outW: rp.outW, outH: rp.outH, outScale: rp.outScale }, { ...ctx, runner: null })).rgba);
  }
  save(`${outDir}/${name}_ia.png`, ai.rgba);
  save(`${outDir}/${name}_clasico.png`, cl.rgba);
  save(`${outDir}/${name}_original.png`, upscaleOriginal(img, plan.outW, plan.outH));
  log[name] = { labels: diag.labels.map((l) => l.text), faces: diag.faces.length, plan: { out: `${plan.outW}x${plan.outH}`, scale: plan.outScale, pre: plan.preScale, denoise: plan.denoise, sr: plan.sr.model, texture: +plan.texture.toFixed(2), sharpen: plan.sharpen, grain: plan.grain, faceProtect: plan.faceProtect, intensity: plan.suggestedIntensity }, ms: Math.round(tAI), timings: ai.timings, specks: ai.specks };
  console.log(name, JSON.stringify(log[name]));
}
writeFileSync(`${outDir}/log.json`, JSON.stringify(log, null, 1));
