// Prueba de extremo a extremo de la interfaz (Chromium + Playwright), modo procesador (WASM).
// Verifica: cero peticiones externas, diálogo de descarga con tamaños, runtime desde caché .wasm.gz, resultado,
// deslizador de intensidad, modos del comparador, zoom por teclado, tema oscuro, exportación JPEG/PNG/WebP con
// EXIF, modo lote + ZIP, accesibilidad (axe-core) y vista móvil. Guarda capturas y un resumen JSON.
// Uso: node scripts/eval/ui_e2e.mjs [--base http://localhost:5173]
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
const require = createRequire(import.meta.url);
const { chromium, devices } = require('playwright');

const BASE = process.argv.includes('--base') ? process.argv[process.argv.indexOf('--base') + 1] : 'http://localhost:5173';
const OUT = process.env.OUT || 'test/out/ui';
rmSync(OUT, { recursive: true, force: true });
mkdirSync(`${OUT}/descargas`, { recursive: true });
const IMG = 'test/images/_fixtures/exif_gps.jpg';
const summary = { checks: [], errors: [], external: [], axe: {} };
const check = (name, ok, detail = '') => {
  summary.checks.push({ name, ok: !!ok, detail });
  console.log(`${ok ? '✔' : '✘'} ${name}${detail ? ` — ${detail}` : ''}`);
};
const AXE = readFileSync('node_modules/axe-core/axe.min.js', 'utf8');
async function axe(page, label) {
  await page.addScriptTag({ content: AXE });
  const r = await page.evaluate(async () => {
    const res = await window.axe.run(document, { runOnly: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'best-practice'] });
    return res.violations.map((v) => ({ id: v.id, impact: v.impact, help: v.help, nodes: v.nodes.length, targets: v.nodes.slice(0, 3).map((n) => n.target.join(' ')) }));
  });
  summary.axe[label] = r;
  check(`Accesibilidad axe (${label}): sin violaciones`, r.length === 0, r.map((v) => `${v.id}[${v.impact}]×${v.nodes} ${v.targets.join(', ')}`).join(' | '));
}
function watch(page, tag) {
  page.on('console', (m) => { if (m.type() === 'error') summary.errors.push(`[${tag}] ${m.text()}`); });
  page.on('pageerror', (e) => summary.errors.push(`[${tag}] pageerror ${e.message}`));
  page.on('request', (r) => {
    const u = new URL(r.url());
    if (!['localhost', '127.0.0.1'].includes(u.hostname) && !u.protocol.startsWith('data') && !u.protocol.startsWith('blob')) summary.external.push(r.url());
  });
}
const idle = (page) => page.waitForFunction(() => !window.__app.state().busy, null, { timeout: 900000 });

const browser = await chromium.launch();
// ---------------------------------------------------------------- escritorio
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, acceptDownloads: true });
await ctx.addInitScript(() => { if (!localStorage.getItem('fm-init')) { localStorage.setItem('fm-init', '1'); localStorage.setItem('fm-wasm', '1'); } });
const page = await ctx.newPage();
watch(page, 'escritorio');
const reqs = [];
page.on('request', (r) => reqs.push(r.url()));
await page.goto(BASE + '/');
await page.evaluate(() => window.__app.ready);
await page.screenshot({ path: `${OUT}/01_inicio_claro.png` });
await axe(page, 'inicio');

await page.setInputFiles('#file', IMG);
await page.waitForSelector('#secPlan:not([hidden])');
await idle(page);
const st0 = await page.evaluate(() => window.__app.state());
check('Orientación EXIF aplicada al abrir (384×256 acostada → 256×384)', st0.photo.w === 256 && st0.photo.h === 384, `${st0.photo.w}×${st0.photo.h}`);
const diagText = await page.textContent('#diagText');
check('Diagnóstico en palabras', diagText.length > 20, diagText);
await page.screenshot({ path: `${OUT}/02_foto_cargada.png` });

await page.click('#go');
await page.waitForSelector('#dl[open]', { timeout: 15000 });
const dlText = await page.textContent('#dlList');
check('Diálogo muestra peso de cada descarga antes de bajar', /Motor de IA.*MB/.test(dlText) && /MB/.test(await page.textContent('#dlTotal')), dlText.replace(/\s+/g, ' '));
await page.screenshot({ path: `${OUT}/03_dialogo_descarga.png` });
await page.click('#dl button[value="ok"]');
// la foto tiene una cara: tras detectarla, la app avisa el peso del restaurador de caras antes de bajarlo
await page.waitForSelector('#dl[open]', { timeout: 120000 });
const dl2 = await page.textContent('#dlList');
check('Cara detectada: se avisa el peso del restaurador de caras antes de bajarlo', /caras/i.test(dl2) && /MB/.test(dl2) && !/Motor de IA/.test(dl2), dl2.replace(/\s+/g, ' '));
await page.screenshot({ path: `${OUT}/03b_dialogo_caras.png` });
await page.click('#dl button[value="ok"]');
await page.waitForSelector('#prog:not([hidden])');
await page.waitForTimeout(400);
await page.screenshot({ path: `${OUT}/04_progreso.png` });
await page.waitForSelector('#secResult:not([hidden])', { timeout: 900000 });
await idle(page);
await page.waitForTimeout(400);
await page.screenshot({ path: `${OUT}/05_resultado_cortina.png` });
const rplan = await page.evaluate(() => window.__app.state().result.plan);
check('Restauración de caras aplicada (CodeFormer)', !!rplan.faceRestore && rplan.models.includes('codeformer'), JSON.stringify(rplan.faceRestore));
check("Vista acercada a la cara al terminar", await page.evaluate(() => !document.getElementById("zoomFace").hidden && /cara/.test(document.getElementById("resultInfo").textContent)), await page.evaluate(() => document.getElementById("resultInfo").textContent));
check('Runtime ORT bajado comprimido (.wasm.gz) y no el .wasm crudo', reqs.some((u) => u.endsWith('.wasm.gz')) && !reqs.some((u) => /\.wasm(\?|$)/.test(u)), reqs.filter((u) => /wasm/.test(u)).map((u) => u.split('/').pop()).join(', '));
const cache = await page.textContent('#cacheInfo');
check('Modelos en caché informados', /MB/.test(cache), cache);

// deslizador de intensidad: a 0 % el resultado es idéntico al original
const px = await page.evaluate(async () => {
  const v = window.__app.viewer;
  const fr = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  v.setSplit(0);
  const set = (x) => { const i = document.getElementById('intensity'); i.value = String(x); i.dispatchEvent(new Event('input')); };
  const c = v.canvas;
  const pts = [[0.5, 0.35], [0.45, 0.6], [0.55, 0.5]].map(([a, b]) => [Math.round(c.width * a), Math.round(c.height * b)]);
  set(0); await fr();
  const r0 = pts.map(([x, y]) => v.readPixel(x, y));
  v.setHoldOriginal(true); await fr();
  const ro = pts.map(([x, y]) => v.readPixel(x, y));
  v.setHoldOriginal(false);
  set(100); await fr();
  const r1 = pts.map(([x, y]) => v.readPixel(x, y));
  set(50); await fr();
  const r5 = pts.map(([x, y]) => v.readPixel(x, y));
  v.setSplit(0.5);
  return { r0, ro, r1, r5 };
});
const diff = (a, b) => Math.max(...a.flatMap((p, i) => p.slice(0, 3).map((x, k) => Math.abs(x - b[i][k]))));
check('Intensidad 0 % = original exacto en pantalla', diff(px.r0, px.ro) <= 1, `dif. máx ${diff(px.r0, px.ro)}`);
check('Intensidad 100 % ≠ original', diff(px.r1, px.ro) > 3, `dif. máx ${diff(px.r1, px.ro)}`);
check('Intensidad 50 % queda entre ambos', diff(px.r5, px.ro) <= diff(px.r1, px.ro), `dif 50%=${diff(px.r5, px.ro)} vs 100%=${diff(px.r1, px.ro)}`);
await page.evaluate(() => { const i = document.getElementById('intensity'); i.value = document.getElementById('intReset').textContent.replace(/\D/g, ''); i.dispatchEvent(new Event('input')); });

// comparador: lado a lado al 100 % (zoom y paneo sincronizados)
await page.click('[data-mode="side"]');
await page.click('#zoom100');
await page.waitForTimeout(300);
check('Botón 100 % → zoom 100 %', (await page.textContent('#zoomVal')).trim() === '100 %', await page.textContent('#zoomVal'));
await page.evaluate(() => window.__app.viewer.panBy(-200, 260));
await page.waitForTimeout(200);
await page.screenshot({ path: `${OUT}/06_lado_a_lado_100.png` });
// teclado sobre el comparador
await page.focus('#view');
const z1 = await page.evaluate(() => window.__app.viewer.zoom);
await page.keyboard.press('+');
const z2 = await page.evaluate(() => window.__app.viewer.zoom);
await page.keyboard.press('0');
const z3 = await page.evaluate(() => window.__app.viewer.zoom);
check('Teclado: + acerca, 0 ajusta', z2 > z1 && z3 < z2, `${z1.toFixed(2)} → ${z2.toFixed(2)} → ${z3.toFixed(2)}`);
await page.click('[data-mode="split"]');
await page.click('#zoom100');
await page.evaluate(() => window.__app.viewer.panBy(0, 300));
await page.waitForTimeout(200);
await page.screenshot({ path: `${OUT}/07_cortina_100.png` });
await page.click('#zoomFit');

// tema oscuro
await page.click('#theme'); // auto → claro
await page.click('#theme'); // claro → oscuro
await page.waitForTimeout(200);
check('Tema oscuro aplicado', (await page.evaluate(() => document.documentElement.dataset.theme)) === 'dark');
await page.screenshot({ path: `${OUT}/08_resultado_oscuro.png` });
await axe(page, 'resultado (oscuro)');
await page.click('#theme'); // → auto

// exportar en los tres formatos (las opciones están en el desplegable «Formato y metadatos»)
await page.click('#secExport details.more > summary');
const exported = {};
for (const [fmt, keep] of [['jpeg', true], ['png', true], ['webp', true], ['jpeg', false]]) {
  await page.click(`label:has(> input[name="fmt"][value="${fmt}"])`);
  await page.setChecked('#keepExif', keep);
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 120000 }), page.click('#save')]);
  const name = `${keep ? '' : 'sinexif_'}${dl.suggestedFilename()}`;
  await dl.saveAs(`${OUT}/descargas/${name}`);
  exported[`${fmt}${keep ? '' : '_sinexif'}`] = name;
  await idle(page);
}
check('Descargas con nombre "<original>-mejorada.<ext>"', exported.jpeg === 'exif_gps-mejorada.jpg' && exported.png === 'exif_gps-mejorada.png' && exported.webp === 'exif_gps-mejorada.webp', JSON.stringify(exported));
await page.setChecked('#keepExif', true);
await page.click('label:has(> input[name="fmt"][value="jpeg"])');
await page.screenshot({ path: `${OUT}/09_guardado.png` });

// ---------------------------------------------------------------- lote
const batchFiles = [IMG, 'test/images/06_retrato/input.jpg', 'test/images/09b_perfecta_x2/input.jpg'];
await page.setInputFiles('#file', batchFiles);
await page.waitForSelector('#batch:not([hidden])');
await page.screenshot({ path: `${OUT}/10_lote_pendiente.png` });
await page.click('#batchGo');
const dlg = await page.waitForSelector('#dl[open]', { timeout: 60000 }).catch(() => null);
if (dlg) {
  check('Lote: el diálogo ofrece "no volver a preguntar"', await page.isVisible('#dlBatchRow'));
  await page.click('#dl button[value="ok"]');
}
await page.waitForFunction(() => !document.getElementById('batchZip').disabled && !window.__app.state().busy, null, { timeout: 1800000 });
const outs = await page.evaluate(() => window.__app.batchOutputs());
check('Lote: 3 de 3 fotos listas', outs.filter(Boolean).length === 3, JSON.stringify(outs));
await page.screenshot({ path: `${OUT}/11_lote_listo.png` });
const [zip] = await Promise.all([page.waitForEvent('download'), page.click('#batchZip')]);
await zip.saveAs(`${OUT}/descargas/${zip.suggestedFilename()}`);
check('Lote: ZIP descargado', zip.suggestedFilename() === 'fotos-mejoradas.zip');
await axe(page, 'lote');
await ctx.close();

// ---------------------------------------------------------------- móvil (emulación iPhone 13 en Chromium)
const mctx = await browser.newContext({ ...devices['iPhone 13'] });
const m = await mctx.newPage();
watch(m, 'móvil');
await m.goto(BASE + '/');
await m.evaluate(() => window.__app.ready);
check('Móvil: modo liviano activado por defecto', await m.isChecked('#lite'));
await m.screenshot({ path: `${OUT}/12_movil_inicio.png` });
await m.setInputFiles('#file', IMG);
await m.waitForSelector('#secPlan:not([hidden])');
await idle(m);
await m.evaluate(() => window.__app.setAutoConfirm(true));
await m.click('#go');
await m.waitForSelector('#secResult:not([hidden])', { timeout: 900000 });
await idle(m);
await m.waitForTimeout(400);
await m.screenshot({ path: `${OUT}/13_movil_resultado.png` });
await m.screenshot({ path: `${OUT}/14_movil_panel.png`, fullPage: true });
await axe(m, 'móvil');
await mctx.close();

// ---------------------------------------------------------------- WebGPU: solo detección (SwiftShader es demasiado lento para procesar)
const g = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader'] });
const gp = await (await g.newContext()).newPage();
await gp.goto(BASE + '/');
await gp.evaluate(() => window.__app.ready);
const acc = await gp.textContent('#accel');
check('WebGPU detectado y anunciado', /rápido/.test(acc) && /GPU/.test(await gp.getAttribute('#accel', 'title')), acc);
await g.close();
await browser.close();

check('Sin errores de consola', summary.errors.length === 0, summary.errors.slice(0, 5).join(' | '));
check('Cero peticiones a servidores externos (la foto no sale del equipo)', summary.external.length === 0, summary.external.slice(0, 5).join(', '));
summary.exported = exported;
writeFileSync(`${OUT}/summary.json`, JSON.stringify(summary, null, 1));
const bad = summary.checks.filter((c) => !c.ok);
console.log(`\n${summary.checks.length - bad.length}/${summary.checks.length} comprobaciones OK`);
process.exit(bad.length ? 1 : 0);
