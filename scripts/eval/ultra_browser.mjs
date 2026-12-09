// Prueba real del modo Ultra en Chromium: sube la foto a la demo de InvSR (Hugging Face), pega las caras locales y
// guarda capturas + el resultado. Necesita internet hasta *.hf.space. La foto SALE del equipo: usar solo fotos con permiso.
// Uso: node scripts/eval/ultra_browser.mjs --base http://localhost:4173 foto.jpg [salida_dir]
//      --mock salida_x4.png: no sale a internet; simula la demo (cola de Gradio) y devuelve ese archivo como resultado.
//      --mock-error: simula la demo devolviendo "cupo agotado" (para ver el mensaje).
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const args = process.argv.slice(2);
const BASE = args.includes('--base') ? args[args.indexOf('--base') + 1] : 'http://localhost:5173';
const MOCK = args.includes('--mock') ? args[args.indexOf('--mock') + 1] : null;
const MOCK_ERR = args.includes('--mock-error');
const rest = args.filter((a, i) => !['--base', '--mock', '--mock-error'].includes(a) && !['--base', '--mock'].includes(args[i - 1]));
const [IMG, OUT = 'test/out/ultra'] = rest;
mkdirSync(OUT, { recursive: true });
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const browser = await chromium.launch(proxy ? { proxy: { server: proxy, bypass: 'localhost,127.0.0.1' } } : {});
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1, acceptDownloads: true });
if (MOCK || MOCK_ERR) {
  const { readFileSync } = await import('node:fs');
  const H = 'https://oaoa-invsr.hf.space';
  const cors = { 'access-control-allow-origin': BASE, 'access-control-allow-headers': '*', 'access-control-allow-methods': '*' };
  const done = MOCK_ERR
    ? { msg: 'process_completed', success: false, output: { error: 'You have exceeded your ZeroGPU quota (60s requested vs. 0s left). Try again in 3:12:00.' } }
    : { msg: 'process_completed', success: true, output: { data: [{ url: `${H}/gradio_api/file=/tmp/x.webp` }, { url: `${H}/gradio_api/file=/tmp/x.png` }] } };
  await ctx.route(`${H}/**`, async (route) => {
    const u = route.request().url();
    if (route.request().method() === 'OPTIONS') return route.fulfill({ status: 200, headers: cors });
    if (u.endsWith('/gradio_api/upload')) return route.fulfill({ headers: cors, json: ['/tmp/in.png'] });
    if (u.endsWith('/config')) return route.fulfill({ headers: cors, json: { dependencies: [{ id: 2, api_name: 'predict', targets: [[16, 'click']] }] } });
    if (u.endsWith('/queue/join')) return route.fulfill({ headers: cors, json: { event_id: 'e' } });
    if (u.includes('/queue/data')) {
      await new Promise((r) => setTimeout(r, 3000));
      const ev = [{ msg: 'estimation', rank: 1 }, { msg: 'process_starts' }, done].map((m) => `data: ${JSON.stringify(m)}\n\n`).join('');
      return route.fulfill({ headers: { ...cors, 'content-type': 'text/event-stream' }, body: ev });
    }
    if (u.endsWith('/tmp/x.png')) return route.fulfill({ headers: { ...cors, 'content-type': 'image/png' }, body: readFileSync(MOCK) });
    return route.fulfill({ status: 404, headers: cors });
  });
}
const page = await ctx.newPage();
const errors = [];
const hosts = new Set();
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('pageerror', (e) => errors.push(e.message));
page.on('request', (r) => hosts.add(new URL(r.url()).host));
await page.goto(BASE + '/');
await page.evaluate(() => window.__app.ready);
await page.setInputFiles('#file', IMG);
await page.waitForSelector('#secPlan:not([hidden])');
await page.waitForFunction(() => !window.__app.state().busy);
await page.click('label:has(> #ultra)');
await page.waitForTimeout(500);
await page.screenshot({ path: `${OUT}/01_ultra_activado.png` });
console.log('plan:', (await page.textContent('#planSteps')).replace(/\s+/g, ' '));
const t0 = Date.now();
await page.click('#go');
// aceptar cada aviso de descarga de modelos locales (motor, detector, caras) hasta que haya resultado o error
let done = null, shot = false;
const tEnd = Date.now() + 1500000;
while (!done && Date.now() < tEnd) {
  if (await page.$('#dl[open]')) await page.click('#dl button[value="ok"]');
  if (await page.$('#secResult:not([hidden])')) done = 'ok';
  else if (await page.$('#error:not([hidden])')) done = 'error';
  if (!shot && Date.now() - t0 > 20000 && (await page.$('#prog:not([hidden])'))) {
    await page.screenshot({ path: `${OUT}/02_progreso_nube.png` });
    shot = true;
  }
  await page.waitForTimeout(1000);
}
await page.waitForFunction(() => !window.__app.state().busy, null, { timeout: 600000 });
await page.waitForTimeout(600);
const info = done === 'ok' ? await page.textContent('#resultInfo') : await page.evaluate(() => document.querySelector('#error')?.textContent);
console.log(done, info, `${Math.round((Date.now() - t0) / 1000)} s`);
await page.screenshot({ path: `${OUT}/03_resultado.png` });
if (done === 'ok') {
  const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#save')]);
  await dl.saveAs(`${OUT}/resultado.jpg`);
  await page.waitForFunction(() => !window.__app.state().busy);
  const [wa] = await Promise.all([page.waitForEvent('download'), page.click('#saveWa')]);
  await wa.saveAs(`${OUT}/${wa.suggestedFilename()}`);
  console.log('WhatsApp:', wa.suggestedFilename(), (await page.textContent('#saveInfo')).trim());
}
writeFileSync(`${OUT}/resumen.json`, JSON.stringify({ done, info, errors, hosts: [...hosts] }, null, 2));
console.log('errores:', errors.length ? errors : 'ninguno', '| hosts:', [...hosts].join(', '));
await browser.close();
