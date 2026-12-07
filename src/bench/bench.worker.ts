/// <reference lib="webworker" />
import { detectCaps, ModelStore, OrtRunner } from '../ml/models';
import { newImg } from '../core/image';
import { diagnose } from '../core/diagnose';
import { makePlan } from '../core/plan';
import { enhance } from '../core/pipeline';
import type { Img, Preset } from '../core/types';
declare const self: DedicatedWorkerGlobalScope;
const post = (m: unknown) => self.postMessage(m);

/** Imagen sintética determinista con bordes, texturas, degradados y algo de ruido. */
function synth(w: number, h: number): Img {
  const im = newImg(w, h);
  const n = w * h;
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const u = x / w, v = y / h;
      const bars = Math.sin(x * 0.05) * Math.sin(y * 0.031) > 0 ? 0.15 : 0;
      const tex = 0.06 * Math.sin(x * 0.9 + Math.sin(y * 0.7) * 3);
      const nz = (rnd() - 0.5) * 0.04;
      im.d[i] = Math.min(1, Math.max(0, 0.2 + 0.6 * u + bars + tex + nz));
      im.d[n + i] = Math.min(1, Math.max(0, 0.3 + 0.4 * v + bars * 0.5 + tex + nz));
      im.d[2 * n + i] = Math.min(1, Math.max(0, 0.6 - 0.4 * u * v + tex + nz));
    }
  return im;
}
const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

self.onmessage = async (e) => {
  const { base, forceWasm, full } = e.data;
  try {
    const caps = await detectCaps(forceWasm);
    post({ type: 'caps', caps });
    const store = new ModelStore(base);
    const runner = new OrtRunner(caps, store, (id, l, t) => post({ type: 'status', text: `Descargando ${id}: ${(l / 1048576).toFixed(1)} / ${(t / 1048576).toFixed(1)} MB` }));
    await runner.init();
    const tests: [string, number, number][] = [
      ['compact-dn0', 128, 4], ['compact-dn0', 192, 4], ['compact-dn0', 256, 4],
      ['esrgan-x2plus', 128, 2], ['esrgan-x4plus', 128, 4], ['scunet-real', 256, 1],
    ];
    const reps = caps.backend === 'webgpu' ? 5 : 2;
    for (const [id, T, sc] of tests) {
      if (caps.backend === 'wasm' && id.startsWith('esrgan')) { post({ type: 'row', name: `${id} ${T}px`, note: 'omitido en WASM (solo se usa con WebGPU)' }); continue; }
      post({ type: 'status', text: `Midiendo ${id} con teselas de ${T}px…` });
      const x = synth(T, T);
      const t0 = performance.now();
      await runner.run(id, x.d, [1, 3, T, T]);
      const first = performance.now() - t0;
      const ts: number[] = [];
      for (let r = 0; r < reps; r++) { const t = performance.now(); await runner.run(id, x.d, [1, 3, T, T]); ts.push(performance.now() - t); }
      const med = median(ts);
      post({ type: 'row', name: `${id} · tesela ${T}px → ${T * sc}px`, first, med, spm: med / 1000 / ((T * sc) ** 2 / 1e6) });
    }
    if (full) {
      const cases: [string, number, number, Preset, 1 | 2][] = [['Foto 12 MP a x1 (Equilibrado)', 4000, 3000, 'equilibrado', 1], ['Foto 1 MP a x2 (Equilibrado)', 1224, 816, 'equilibrado', 2], ['Foto 2 MP a x2 (Máximo)', 1632, 1224, 'maximo', 2]];
      for (const [name, w, h, preset, scale] of cases) {
        post({ type: 'status', text: `Pipeline completo: ${name}…` });
        const img = synth(w, h);
        const t0 = performance.now();
        const diag = diagnose(img, { jpegQuality: null, faces: [] });
        const plan = makePlan(diag, { preset, scale, fine: { noise: 1.6, detail: 1, clarity: 1, color: 1, grain: 1 } }, { backend: caps.backend });
        const res = await enhance(img, diag, plan, { runner, cancelled: () => false, progress: (st, f) => post({ type: 'status', text: `${name}: ${st} ${Math.round(f * 100)}%` }) });
        const wall = performance.now() - t0;
        const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        post({ type: 'row', name: `Pipeline: ${name}`, first: wall, med: wall, spm: wall / 1000 / ((plan.outW * plan.outH) / 1e6), note: `salida ${plan.outW}×${plan.outH}, denoise ${plan.denoise.kind}, SR ${plan.sr.model}; denoise ${(res.timings.denoise / 1000).toFixed(1)} s, SR+post ${(res.timings.srAndPost / 1000).toFixed(1)} s${mem ? `, heap ${(mem.usedJSHeapSize / 1048576).toFixed(0)} MB` : ''}` });
      }
    }
    post({ type: 'done' });
  } catch (err) {
    post({ type: 'error', message: String((err as Error)?.message ?? err) });
  }
};
