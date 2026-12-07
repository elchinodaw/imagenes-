// Prueba de extremo a extremo en Chromium real (Playwright): procesa casos del set con el pipeline del navegador,
// en WebGPU y/o WASM, guarda los PNG y registra errores de consola y tiempos.
// Uso: node scripts/eval/run_eval.mjs [--backend webgpu|wasm|both] [--url http://localhost:5173] [casos...]
import { createRequire } from 'node:module';
// Playwright preinstalado en el sistema (no se agrega como dependencia: se resuelve vía NODE_PATH/global).
const { chromium } = createRequire(import.meta.url)('playwright');
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args.splice(i, 2)[1] : d; };
const backend = opt('--backend', 'both');
const base = opt('--url', 'http://localhost:5173');
const preset = opt('--preset', 'equilibrado');
const outDir = opt('--out', 'test/out/browser');
const only = args;
const cases = JSON.parse(readFileSync('test/images/cases.json', 'utf8'));
mkdirSync(outDir, { recursive: true });
const summary = {};
for (const be of backend === 'both' ? ['webgpu', 'wasm'] : [backend]) {
  const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errors.push(`[${m.type()}] ${m.text()}`); });
  page.on('pageerror', (e) => errors.push(`[pageerror] ${e.message}`));
  await page.goto(`${base}/proto.html${be === 'wasm' ? '?wasm' : ''}`);
  await page.evaluate(() => window.__fm.ready);
  const caps = await page.textContent('#caps');
  console.log(`== ${be}: ${caps}`);
  for (const [name, c] of Object.entries(cases)) {
    if (only.length && !only.some((o) => name.startsWith(o))) continue;
    const scale = c.ref && c.refScale > 1 ? c.refScale : c.ref ? 1 : 'auto';
    const t0 = Date.now();
    const tick = setInterval(async () => { try { console.log(`   … ${await page.textContent('#stage')}`); } catch {} }, 15000);
    let r;
    try {
      r = await page.evaluate(async ([u, s, p]) => window.__fm.run(u, { scale: s, preset: p, intensity: 1 }), [`/test/images/${c.input}`, scale, preset]);
    } finally { clearInterval(tick); }
    const png = Buffer.from(r.png.split(',')[1], 'base64');
    writeFileSync(`${outDir}/${name}_${be}.png`, png);
    summary[`${name}_${be}`] = { backend: r.backend, wall: Math.round(r.wall), timings: r.timings, out: `${r.plan.outW}x${r.plan.outH}`, plan: { denoise: r.plan.denoise.kind, sr: r.plan.sr.model, srMix: r.plan.srMix }, labels: r.diag.labels.map((l) => l.text) };
    console.log(`${name} [${be}] ${r.plan.outW}x${r.plan.outH} ${(r.wall / 1000).toFixed(1)} s  (denoise ${r.plan.denoise.kind}, SR ${r.plan.sr.model}) total ${(Date.now() - t0) / 1000}s`);
  }
  summary[`errors_${be}`] = errors;
  console.log(`errores de consola [${be}]:`, errors.length ? errors : 'ninguno');
  await browser.close();
}
writeFileSync(`${outDir}/summary.json`, JSON.stringify(summary, null, 1));
