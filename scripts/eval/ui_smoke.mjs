// Prueba rápida de la interfaz: abre una foto, la procesa (WASM) y guarda una captura. Muestra errores de consola.
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const OUT = process.env.OUT || 'test/out/ui';
const img = process.argv[2] || 'test/images/_fixtures/exif_gps.jpg';
require('node:fs').mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[${m.type()}]`, m.text()); });
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
await page.addInitScript(() => localStorage.setItem('fm-wasm', '1'));
await page.goto('http://localhost:5173/');
await page.evaluate(() => window.__app.ready);
await page.screenshot({ path: `${OUT}/smoke_0_inicio.png` });
await page.setInputFiles('#file', img);
await page.waitForSelector('#secRun:not([hidden])');
await page.waitForFunction(() => !window.__app.state().busy);
await page.screenshot({ path: `${OUT}/smoke_1_cargada.png` });
await page.click('#go');
await page.waitForSelector('#dl[open]', { timeout: 10000 }).then(async () => {
  await page.screenshot({ path: `${OUT}/smoke_2_dialogo.png` });
  await page.click('#dl button[value="ok"]');
}).catch(() => console.log('(sin diálogo de descarga)'));
await page.waitForSelector('#secResult:not([hidden])', { timeout: 600000 });
await page.waitForTimeout(500);
await page.screenshot({ path: `${OUT}/smoke_3_resultado.png` });
console.log(JSON.stringify(await page.evaluate(() => { const s = window.__app.state(); return { photo: s.photo, out: s.result && [s.result.w, s.result.h] }; })));
await browser.close();
