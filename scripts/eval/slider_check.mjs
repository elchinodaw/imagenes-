// Verifica en el navegador que el slider de intensidad mezcla original↔IA (WASM), y guarda capturas de la UI.
import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const OUT = 'test/out/slider';
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1400, height: 900 }, deviceScaleFactor: 1 });
page.on('console', (m) => { if (m.type() === 'error') console.log('[consola error]', m.text()); });
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
await page.goto('http://localhost:5173/proto.html?wasm');
await page.evaluate(() => window.__fm.ready);
const r = await page.evaluate(() => window.__fm.run('/test/images/06_retrato/input.jpg', { preset: 'equilibrado' }));
console.log('sugerida', await page.$eval('#intensity', (e) => e.value), r.backend);
const grab = () => page.$eval('#cRes', (c) => c.toDataURL('image/png'));
const grabOrig = () => page.$eval('#cOrig', (c) => c.toDataURL('image/png'));
const save = (name, d) => writeFileSync(`${OUT}/${name}.png`, Buffer.from(d.split(',')[1], 'base64'));
save('orig', await grabOrig());
for (const v of [0, 30, 60, 100]) {
  await page.$eval('#intensity', (e, v) => { e.value = String(v); e.dispatchEvent(new Event('input', { bubbles: true })); }, v);
  await page.waitForTimeout(300);
  save(`res_${v}`, await grab());
  console.log('slider', v, 'etiqueta', await page.$eval('#ival', (e) => e.textContent));
}
await page.$eval('#intensity', (e) => { e.value = '92'; e.dispatchEvent(new Event('input', { bubbles: true })); });
await page.waitForTimeout(300);
await page.screenshot({ path: `${OUT}/ui.png` });
await browser.close();
