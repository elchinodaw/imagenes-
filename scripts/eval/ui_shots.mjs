// Capturas de la interfaz en escritorio y celular (inicio, foto cargada, resultado) para revisar el diseño.
// Uso: node scripts/eval/ui_shots.mjs --base http://localhost:4173 [salida_dir] [tema: light|dark]
import { createRequire } from 'node:module';
import { mkdirSync } from 'node:fs';
const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');

const args = process.argv.slice(2);
const BASE = args.includes('--base') ? args[args.indexOf('--base') + 1] : 'http://localhost:5173';
const rest = args.filter((a, i) => a !== '--base' && args[i - 1] !== '--base');
const OUT = rest[0] || 'test/out/shots';
const THEME = rest[1] || 'light';
mkdirSync(OUT, { recursive: true });
const IMG = 'test/images/_fixtures/exif_gps.jpg';
const browser = await chromium.launch();
const errors = [];

async function run(name, ctxOpts) {
  const ctx = await browser.newContext({ ...ctxOpts, colorScheme: THEME });
  await ctx.addInitScript(() => { localStorage.setItem('fm-wasm', '1'); });
  const page = await ctx.newPage();
  page.on('pageerror', (e) => errors.push(`[${name}] ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(`[${name}] ${m.text()}`); });
  await page.goto(BASE + '/');
  await page.evaluate(() => window.__app.ready);
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${OUT}/${name}_1_inicio.png` });
  await page.setInputFiles('#file', IMG);
  await page.waitForSelector('#secPlan:not([hidden])');
  await page.waitForFunction(() => !window.__app.state().busy);
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${OUT}/${name}_2_cargada.png` });
  await page.screenshot({ path: `${OUT}/${name}_2b_cargada_completa.png`, fullPage: true });
  await page.click('#go');
  for (let i = 0; i < 400; i++) {
    if (await page.$('#dl[open]')) await page.click('#dl button[value="ok"]');
    if (await page.$('#secResult:not([hidden])')) break;
    await page.waitForTimeout(500);
  }
  await page.waitForFunction(() => !window.__app.state().busy, null, { timeout: 600000 });
  await page.waitForTimeout(500);
  await page.screenshot({ path: `${OUT}/${name}_3_resultado.png` });
  await page.screenshot({ path: `${OUT}/${name}_3b_resultado_completa.png`, fullPage: true });
  await ctx.close();
}
await run('escritorio', { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
await run('celular', { ...devices['iPhone 13'] });
await run('chico', { ...devices['Galaxy S9+'] });
await browser.close();
console.log(errors.length ? errors : 'sin errores');
