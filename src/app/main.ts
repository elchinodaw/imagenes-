// FotoMejora: interfaz principal. Una foto → comparador; varias → modo lote.
import type { EnhanceOptions, FineSettings, Plan } from '../core/types';
import { zipStore } from '../core/encode';
import { Engine, CancelError, type Format, type Pending, type Result } from './engine';
import { Viewer, type ViewMode } from './viewer';
import { describeDiagnosis, describePlan, MODEL_NAMES, mb, mp, secs } from './describe';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const qa = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => [...root.querySelectorAll(sel)] as T[];
const LS = { get: (k: string) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* modo privado */ } } };

const engine = new Engine();
const viewer = new Viewer($<HTMLCanvasElement>('view'));

interface Photo { name: string; bytes: ArrayBuffer; w: number; h: number; faces: number; hasExif: boolean }
let photo: Photo | null = null;
let result: Result | null = null;
let resultKey = '';
let busy = false;
let planInfo: { plan: Plan; pending: Pending[]; estimate: number } | null = null;

// ---------------------------------------------------------------- preferencias
const isMobile = matchMedia('(pointer: coarse)').matches && (Math.min(screen.width, screen.height) < 820 || ((navigator as { deviceMemory?: number }).deviceMemory ?? 8) <= 4);
$<HTMLInputElement>('lite').checked = LS.get('fm-lite') !== null ? LS.get('fm-lite') === '1' : isMobile;
$<HTMLInputElement>('forceWasm').checked = LS.get('fm-wasm') === '1';
const savedPreset = LS.get('fm-preset');
if (savedPreset) qa<HTMLInputElement>('input[name="preset"]').forEach((r) => (r.checked = r.value === savedPreset));
const savedFmt = LS.get('fm-fmt');
if (savedFmt) qa<HTMLInputElement>('input[name="fmt"]').forEach((r) => (r.checked = r.value === savedFmt));

// ---------------------------------------------------------------- tema
const THEMES = ['auto', 'light', 'dark'] as const;
const THEME_NAMES = { auto: 'Auto', light: 'Claro', dark: 'Oscuro' };
function applyTheme(t: (typeof THEMES)[number]) {
  document.documentElement.dataset.theme = t;
  $('themeLabel').textContent = THEME_NAMES[t];
  $('theme').setAttribute('aria-label', `Tema: ${THEME_NAMES[t].toLowerCase()}. Cambiar tema`);
  LS.set('fm-theme', t);
}
applyTheme((LS.get('fm-theme') as (typeof THEMES)[number]) || 'auto');
$('theme').addEventListener('click', () => {
  const cur = (document.documentElement.dataset.theme ?? 'auto') as (typeof THEMES)[number];
  applyTheme(THEMES[(THEMES.indexOf(cur) + 1) % 3]);
});

// ---------------------------------------------------------------- opciones
function fine(): FineSettings {
  const v = (k: string) => Number($<HTMLInputElement>(`f-${k}`).value) / 100;
  return { noise: v('noise'), detail: v('detail'), clarity: v('clarity'), color: v('color'), grain: v('grain') };
}
function opts(): EnhanceOptions {
  const s = $<HTMLSelectElement>('scale').value;
  return {
    preset: (qa<HTMLInputElement>('input[name="preset"]').find((r) => r.checked)?.value ?? 'equilibrado') as EnhanceOptions['preset'],
    scale: s === 'auto' || s === 'uhd' ? s : (Number(s) as 1 | 2 | 4),
    faceRestore: $<HTMLInputElement>('faceRestore').checked,
    faceFidelity: Number($<HTMLInputElement>('faceFid').value) / 100,
    fine: fine(),
    classicOnly: $<HTMLInputElement>('classic').checked,
    lite: $<HTMLInputElement>('lite').checked,
    despeckle: $<HTMLInputElement>('despeckle').checked,
    ultra: $<HTMLInputElement>('ultra').checked,
  };
}
const hfToken = () => $<HTMLInputElement>('hfToken').value.trim() || undefined;
const fmt = (): Format => (qa<HTMLInputElement>('input[name="fmt"]').find((r) => r.checked)?.value ?? 'jpeg') as Format;
const optsKey = () => JSON.stringify(opts());

// ---------------------------------------------------------------- arranque del motor
async function startEngine() {
  const el = $('accel');
  el.textContent = 'Detectando aceleración…';
  await engine.start($<HTMLInputElement>('forceWasm').checked);
  const c = engine.caps;
  el.classList.toggle('gpu', c.backend === 'webgpu');
  // en palabras simples; el detalle técnico queda en el tooltip
  el.textContent = c.backend === 'webgpu' ? 'Modo rápido (placa de video)' : 'Modo normal (procesador)';
  el.title = c.backend === 'webgpu'
    ? `Aceleración: GPU (WebGPU${c.f16 ? ', fp16' : ''}) · ${c.adapter}`
    : `Aceleración: procesador (${c.threads} hilo${c.threads > 1 ? 's' : ''})${c.reason ? ` · ${c.reason}` : ''}. Funciona, pero más lento; Chrome o Edge recientes usan la placa de video.`;
  const webp = engine.encode.webp;
  const wr = qa<HTMLInputElement>('input[name="fmt"]').find((r) => r.value === 'webp')!;
  wr.disabled = !webp;
  $('webpNote').hidden = webp;
  if (!webp && wr.checked) qa<HTMLInputElement>('input[name="fmt"]')[0].checked = true;
  updateFormatUi();
  void refreshCache();
}
const ready = startEngine().catch((e) => showError(e));

async function refreshCache() {
  try {
    const c = await engine.cacheInfo();
    $('cacheInfo').textContent = c.files ? `${mb(c.bytes)} (${c.files} archivo${c.files > 1 ? 's' : ''})` : 'ninguno';
    $<HTMLButtonElement>('clearCache').disabled = !c.files;
  } catch { $('cacheInfo').textContent = 'no disponible'; }
}

// ---------------------------------------------------------------- entrada de fotos
async function takeFiles(files: File[]) {
  const imgs = files.filter((f) => f.type.startsWith('image/') || /\.(jpe?g|png|webp|avif|heic|heif|gif|bmp|tiff?)$/i.test(f.name));
  if (!imgs.length) return showError(new Error('Eso no parece una imagen. Probá con JPEG, PNG o WebP.'));
  if (busy) return;
  if (imgs.length === 1) {
    closeBatch();
    await openPhoto(imgs[0].name || 'foto-pegada.png', await imgs[0].arrayBuffer());
  } else openBatch(imgs);
}

const drop = $('drop');
const fileInput = $<HTMLInputElement>('file');
drop.addEventListener('click', () => fileInput.click());
$('newPhoto').addEventListener('click', () => { if (!busy) fileInput.click(); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener('change', () => { if (fileInput.files?.length) void takeFiles([...fileInput.files]); fileInput.value = ''; });
for (const t of [document.body]) {
  t.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  t.addEventListener('dragleave', (e) => { if (e.target === drop || !(e as DragEvent).relatedTarget) drop.classList.remove('over'); });
  t.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    const fs = [...((e as DragEvent).dataTransfer?.files ?? [])];
    if (fs.length) void takeFiles(fs);
  });
}
window.addEventListener('paste', (e) => {
  const fs = [...(e.clipboardData?.files ?? [])].filter((f) => f.type.startsWith('image/'));
  if (fs.length) { e.preventDefault(); void takeFiles(fs); }
});

// ---------------------------------------------------------------- una foto
async function openPhoto(name: string, bytes: ArrayBuffer) {
  await ready;
  hideError();
  result = null;
  resultKey = '';
  document.body.classList.remove('has-result');
  $('secResult').hidden = $('secExport').hidden = true;
  setBusy(true, 'Abriendo la foto…');
  try {
    const l = await engine.load(bytes, opts().lite!);
    photo = { name, bytes, w: l.w, h: l.h, faces: 0, hasExif: l.hasExif };
    facesKnown = false;
    document.body.classList.add('has-photo');
    $('viewerWrap').hidden = false;
    $('secFile').hidden = $('secDiag').hidden = $('secRun').hidden = $('secPlan').hidden = false;
    $('fileInfo').textContent = `${name} · ${l.srcW}×${l.srcH} (${mp(l.srcW, l.srcH)}) · ${mb(bytes.byteLength)}${l.hasExif ? ' · con EXIF' : ''}`;
    const warns: string[] = [];
    if (l.reduced) warns.push(`La foto es muy grande (${mp(l.srcW, l.srcH)}): se trabaja a ${mp(l.w, l.h)} para no agotar la memoria.`);
    if (l.w * l.h > 12e6) warns.push('Foto grande: el proceso puede tardar varios minutos (podés cancelarlo).');
    setWarnings(warns);
    showDiag(l.diag);
    const pv = new Uint8ClampedArray(l.preview.rgba);
    viewer.setImages(l.preview.w, l.preview.h, pv, pv);
    viewer.fit();
    $('previewNote').hidden = false;
    $('labels').hidden = true;
    await refreshPlan();
    setBusy(false);
    $<HTMLButtonElement>('go').focus();
  } catch (e) {
    setBusy(false);
    showError(e);
  }
}

function showDiag(d: import('../core/types').Diagnosis) {
  $('diagText').textContent = describeDiagnosis(d);
  const ul = $('chips');
  ul.replaceChildren(...d.labels.map((l) => Object.assign(document.createElement('li'), { className: l.level, textContent: l.text })));
  if (photo) photo.faces = d.faces.length;
}
let facesKnown = false;
engine.onDiag = (d) => { facesKnown = true; showDiag(d); void refreshPlan(); };

function setWarnings(ws: string[]) {
  $('warnings').replaceChildren(...ws.map((w) => Object.assign(document.createElement('li'), { textContent: w })));
}

let planSeq = 0;
async function refreshPlan() {
  if (!photo || batchActive()) return;
  const seq = ++planSeq;
  try {
    const o = opts();
    const pi = await engine.plan(o);
    if (seq !== planSeq) return;
    planInfo = pi;
    const p = pi.plan;
    $('planSteps').replaceChildren(...describePlan(p, photo.faces, !!o.classicOnly).map((t) => Object.assign(document.createElement('li'), { textContent: t })));
    const dl = pi.pending.reduce((s, x) => s + x.bytes, 0);
    $('planInfo').textContent = `Resultado: ${p.outW}×${p.outH} (${mp(p.outW, p.outH)}) · tiempo estimado ~${secs(pi.estimate)}${dl ? ` · requiere descargar ${mb(dl)} (una sola vez)` : ''}`;
    const extra = p.warnings.slice();
    const cur = qa('#warnings li').map((x) => x.textContent!).filter((t) => !t.startsWith('La ampliación') && !t.startsWith('La salida') && !t.startsWith('Sin WebGPU') && !t.startsWith('La foto es grande para'));
    setWarnings([...new Set([...cur, ...extra])]);
    $('go').querySelector('span')!.textContent = result ? (optsKey() === resultKey ? 'Volver a procesar' : 'Aplicar cambios') : 'Mejorar foto';
  } catch (e) {
    showError(e);
  }
}

async function confirmDownloads(pending: Pending[], batchMode = false): Promise<boolean> {
  if (!pending.length || autoConfirm) return true;
  const ul = $('dlList');
  ul.replaceChildren(...pending.map((p) => Object.assign(document.createElement('li'), { textContent: `${MODEL_NAMES[p.id] ?? p.id}: ${mb(p.bytes)}` })));
  $('dlTotal').textContent = `Total: ${mb(pending.reduce((s, p) => s + p.bytes, 0))}`;
  $('dlBatchRow').hidden = !batchMode;
  const dlg = $<HTMLDialogElement>('dl');
  dlg.returnValue = '';
  dlg.showModal();
  const ok = await new Promise<boolean>((r) => dlg.addEventListener('close', () => r(dlg.returnValue === 'ok'), { once: true }));
  if (ok && batchMode && $<HTMLInputElement>('dlAll').checked) batchAutoConfirm = true;
  return ok;
}
let autoConfirm = false;
let batchAutoConfirm = false;

async function run() {
  if (!photo || busy) return;
  hideError();
  await refreshPlan();
  if (!planInfo) return;
  if (!(await confirmDownloads(planInfo.pending))) return;
  const approved = new Set(planInfo.pending.map((p) => p.id));
  const key = optsKey();
  setBusy(true, 'Preparando…');
  try {
    // primera vez: detectar caras antes de procesar; si hace falta el restaurador de caras, avisar su peso
    if (!facesKnown && !opts().classicOnly) {
      await engine.faces();
      facesKnown = true;
      await refreshPlan();
      // solo preguntar de nuevo por lo que no se aprobó (normalmente, el restaurador de caras)
      const extra = planInfo.pending.filter((p) => !approved.has(p.id));
      if (extra.length) {
        setBusy(false);
        if (!(await confirmDownloads(extra))) return;
        setBusy(true, 'Preparando…');
      }
    }
    const t0 = performance.now();
    const r = await engine.process(opts(), hfToken());
    result = r;
    resultKey = key;
    viewer.setImages(r.w, r.h, r.orig, r.rgba);
    $('previewNote').hidden = true;
    $('labels').hidden = false;
    updateLabels();
    const sug = Math.round(r.plan.suggestedIntensity * 100);
    $('intReset').textContent = `${sug} %`;
    setIntensity(sug);
    $('secResult').hidden = $('secExport').hidden = false;
    const nf = r.plan.faceRestore ? r.diag.faces.filter((f) => f.lm && Math.max(f.w, f.h) >= 24).length : 0;
    $('resultInfo').textContent = `${r.w}×${r.h} (${mp(r.w, r.h)}) · ${r.backend === 'webgpu' ? 'GPU' : 'procesador'} · ${secs((performance.now() - t0) / 1000)}${nf ? ` · ${nf === 1 ? '1 cara mejorada' : `${nf} caras mejoradas`}` : ''}${r.specks ? ` · se quitaron ${r.specks} motas de polvo` : ''}`;
    faceIdx = 0;
    $('zoomFace').hidden = !r.diag.faces.length;
    // con la foto entera a 12 % no se ve ningún cambio: acercar a la cara más grande
    if (r.diag.faces.length) showFace();
    $('stage').textContent = `Listo en ${secs((performance.now() - t0) / 1000)}.`;
    $('saveInfo').textContent = '';
    void refreshCache();
    await refreshPlan();
    document.body.classList.add('has-result');
    $('panel').scrollTop = 0;
  } catch (e) {
    if (e instanceof CancelError) $('stage').textContent = 'Proceso cancelado.';
    else showError(e);
  } finally {
    setBusy(false);
  }
}

let faceIdx = 0;
/** Acerca la vista a la siguiente cara (de mayor a menor) para comparar antes/después. */
function showFace() {
  if (!result) return;
  const fs = [...result.diag.faces].sort((a, b) => b.w * b.h - a.w * a.h);
  if (!fs.length) return;
  const f = fs[faceIdx++ % fs.length];
  const k = result.w / (photo?.w || result.w);
  viewer.focus((f.x + f.w / 2) * k, (f.y + f.h / 2) * k, Math.max(f.w, f.h) * 1.6 * k);
  updateLabels();
}

function setBusy(b: boolean, msg?: string) {
  busy = b;
  $<HTMLButtonElement>('go').disabled = b;
  $<HTMLButtonElement>('save').disabled = b;
  $<HTMLButtonElement>('batchGo').disabled = b;
  $('prog').hidden = !b;
  document.body.classList.toggle('busy-run', b);
  $('cancel').hidden = !b;
  if (b) {
    setProgress(0);
    $('stage').textContent = msg ?? '';
    $('eta').textContent = '';
  }
}
function setProgress(f: number) {
  const pct = Math.round(f * 100);
  $('barfill').style.width = `${pct}%`;
  qa('.prog .bar')[0].setAttribute('aria-valuenow', String(pct));
}
engine.onProgress = (stage, f, detail, eta) => {
  setProgress(f);
  $('stage').textContent = `${stage}${detail ? ` (${detail})` : ''} · ${Math.round(f * 100)} %`;
  $('eta').textContent = eta !== undefined && f < 0.995 && eta > 1 ? `faltan ~${secs(eta)}` : '';
  batchProgress?.(f, stage);
};
engine.onDownload = (id, loaded, total) => {
  setProgress(loaded / total);
  $('stage').textContent = `Descargando ${MODEL_NAMES[id] ?? id}: ${mb(loaded)} de ${mb(total)}`;
  $('eta').textContent = '';
  batchProgress?.(loaded / total, `Descargando ${MODEL_NAMES[id] ?? id}`);
};

function showError(e: unknown) {
  const el = $('error');
  el.textContent = e instanceof Error ? e.message : String(e);
  el.hidden = false;
  $('secRun').hidden = false;
  console.error(e);
}
function hideError() {
  $('error').hidden = true;
  $('error').textContent = '';
}

// ---------------------------------------------------------------- intensidad y comparador
function setIntensity(v: number) {
  $<HTMLInputElement>('intensity').value = String(v);
  $('ival').textContent = `${v} %`;
  $('intensity').setAttribute('aria-valuetext', `${v} por ciento`);
  viewer.setIntensity(v / 100);
}
$('intensity').addEventListener('input', (e) => setIntensity(Number((e.target as HTMLInputElement).value)));
$('intReset').addEventListener('click', () => result && setIntensity(Math.round(result.plan.suggestedIntensity * 100)));

for (const b of qa<HTMLButtonElement>('[data-mode]')) {
  b.addEventListener('click', () => setMode(b.dataset.mode as ViewMode));
}
function setMode(m: ViewMode) {
  for (const x of qa<HTMLButtonElement>('[data-mode]')) x.setAttribute('aria-checked', String(x.dataset.mode === m));
  viewer.setMode(m);
  $('labels').dataset.mode = m;
  LS.set('fm-mode', m);
  updateLabels();
}
setMode((LS.get('fm-mode') as ViewMode) || 'split');
function updateLabels() {
  const m = viewer.mode;
  const l = qa('#labels span');
  l[0].textContent = 'Original';
  l[1].textContent = m === 'toggle' && viewer.holdOriginal ? 'Original' : 'Mejorada';
  l[0].style.display = m === 'toggle' ? 'none' : '';
  if (m === 'side') {
    l[0].style.left = '10px';
    l[1].style.right = '10px';
  }
  const dv = $('divider');
  dv.hidden = m === 'toggle' || !viewer.hasImage || !$('previewNote').hidden;
  dv.classList.toggle('plain', m === 'side');
  dv.style.left = m === 'side' ? '50%' : `${viewer.split * 100}%`;
  const z = Math.round(viewer.zoom * 100);
  $('view').setAttribute('aria-label', `${m === 'split' ? 'Cortina: original a la izquierda, mejorada a la derecha' : m === 'side' ? 'Lado a lado: original a la izquierda, mejorada a la derecha' : 'Vista de la foto mejorada'}. Zoom ${z} %.`);
}
viewer.onChange = (z) => {
  $('zoomVal').textContent = `${Math.round(z * 100)} %`;
  updateLabels();
};
const hold = $('holdOrig');
const setHold = (v: boolean) => { viewer.setHoldOriginal(v); updateLabels(); };
hold.addEventListener('pointerdown', (e) => { hold.setPointerCapture(e.pointerId); setHold(true); });
hold.addEventListener('pointerup', () => setHold(false));
hold.addEventListener('pointercancel', () => setHold(false));
hold.addEventListener('keydown', (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); setHold(true); } });
hold.addEventListener('keyup', (e) => { if (e.key === ' ' || e.key === 'Enter') setHold(false); });
$('zoomIn').addEventListener('click', () => viewer.zoomBy(1.25));
$('zoomOut').addEventListener('click', () => viewer.zoomBy(0.8));
$('zoomFit').addEventListener('click', () => viewer.fit());
$('zoom100').addEventListener('click', () => viewer.zoomTo(1));
$('zoomFace').addEventListener('click', showFace);

// ---------------------------------------------------------------- ajustes
const FACE_FID: Record<string, number> = { natural: 85, equilibrado: 70, maximo: 50 };
const setFid = (v: number) => {
  $<HTMLInputElement>('faceFid').value = String(v);
  $('v-fid').textContent = `${v} %`;
};
for (const r of qa<HTMLInputElement>('input[name="preset"]'))
  r.addEventListener('change', () => {
    LS.set('fm-preset', r.value);
    setFid(FACE_FID[r.value] ?? 70);
    void refreshPlan();
  });
setFid(FACE_FID[qa<HTMLInputElement>('input[name="preset"]').find((r) => r.checked)?.value ?? 'equilibrado'] ?? 70);
$('faceFid').addEventListener('input', () => setFid(Number($<HTMLInputElement>('faceFid').value)));
$('faceFid').addEventListener('change', () => void refreshPlan());
$('faceRestore').addEventListener('change', () => {
  $<HTMLInputElement>('faceFid').disabled = !$<HTMLInputElement>('faceRestore').checked;
  void refreshPlan();
});
$('scale').addEventListener('change', () => void refreshPlan());
$<HTMLInputElement>('hfToken').value = LS.get('fm-hftoken') ?? '';
$('hfToken').addEventListener('change', () => LS.set('fm-hftoken', $<HTMLInputElement>('hfToken').value.trim()));
$('ultra').addEventListener('change', () => {
  const on = $<HTMLInputElement>('ultra').checked;
  $('ultraWarn').hidden = !on;
  // en Ultra el tamaño lo fija la nube (x4)
  $<HTMLSelectElement>('scale').disabled = on;
  document.body.classList.toggle('ultra-on', on);
  $('privacyTag').textContent = on ? 'Modo Ultra: la foto se sube a Hugging Face para procesarla.' : 'Tus fotos no se suben a ningún servidor.';
  void refreshPlan();
});
$('classic').addEventListener('change', () => void refreshPlan());
$('despeckle').addEventListener('change', () => void refreshPlan());
for (const k of ['noise', 'detail', 'clarity', 'color', 'grain']) {
  const i = $<HTMLInputElement>(`f-${k}`);
  const out = i.nextElementSibling as HTMLOutputElement;
  const upd = () => { out.textContent = `${i.value} %`; i.setAttribute('aria-valuetext', `${i.value} por ciento`); };
  i.addEventListener('input', upd);
  i.addEventListener('change', () => void refreshPlan());
  upd();
}
$('fineReset').addEventListener('click', () => {
  for (const k of ['noise', 'detail', 'clarity', 'color', 'grain']) {
    const i = $<HTMLInputElement>(`f-${k}`);
    i.value = '100';
    i.dispatchEvent(new Event('input'));
  }
  void refreshPlan();
});
$('lite').addEventListener('change', async (e) => {
  LS.set('fm-lite', (e.target as HTMLInputElement).checked ? '1' : '0');
  if (photo && !busy) await openPhoto(photo.name, photo.bytes); // el tope de decodificación cambia
});
$('forceWasm').addEventListener('change', async (e) => {
  LS.set('fm-wasm', (e.target as HTMLInputElement).checked ? '1' : '0');
  if (busy) return;
  await startEngine();
  if (photo) await openPhoto(photo.name, photo.bytes);
});
$('clearCache').addEventListener('click', async () => {
  if (busy) return;
  const c = await engine.clearCache();
  $('cacheInfo').textContent = c.files ? mb(c.bytes) : 'ninguno';
  $<HTMLButtonElement>('clearCache').disabled = true;
  void refreshPlan();
});
$('go').addEventListener('click', () => void run());
$('cancel').addEventListener('click', () => { engine.cancel(); batchCancelled = true; });

// ---------------------------------------------------------------- exportar
function updateFormatUi() {
  const f = fmt();
  $('qualityRow').hidden = f === 'png';
  LS.set('fm-fmt', f);
}
for (const r of qa<HTMLInputElement>('input[name="fmt"]')) r.addEventListener('change', updateFormatUi);
$('quality').addEventListener('input', (e) => ($('qval').textContent = (e.target as HTMLInputElement).value));
$('keepExif').addEventListener('change', (e) => ($<HTMLInputElement>('stripGps').disabled = !(e.target as HTMLInputElement).checked));

function exportOpts(intensity: number) {
  return { intensity, format: fmt(), quality: Number($<HTMLInputElement>('quality').value) / 100, keepExif: $<HTMLInputElement>('keepExif').checked, stripGps: $<HTMLInputElement>('stripGps').checked };
}
const EXT: Record<Format, string> = { jpeg: 'jpg', png: 'png', webp: 'webp' };
const outName = (name: string, f: Format) => `${name.replace(/\.[^.]+$/, '') || 'foto'}-mejorada.${EXT[f]}`;

/** WhatsApp HD conserva hasta ~4096 px y ~11 MP; más que eso lo vuelve a comprimir (o no deja mandarla como foto). */
const WHATSAPP_FIT = { side: 4096, mp: 11 };

async function save(whatsapp = false) {
  if (!result || !photo || busy) return;
  hideError();
  setBusy(true, 'Preparando archivo…');
  try {
    const t = Number($<HTMLInputElement>('intensity').value) / 100;
    const o = whatsapp ? { ...exportOpts(t), format: 'jpeg' as Format, quality: 0.92, fit: WHATSAPP_FIT } : exportOpts(t);
    const r = await engine.export(result, o);
    result.rgba = r.rgba;
    result.orig = r.orig;
    viewer.rebind(r.orig, r.rgba);
    const name = whatsapp ? outName(photo.name, 'jpeg').replace(/\.jpg$/, '-whatsapp.jpg') : outName(photo.name, fmt());
    download(r.blob, name);
    $('saveInfo').textContent = `Guardada: ${name} · ${mb(r.blob.size)}${r.exifWritten ? ' · con metadatos' : ''}`;
    lastExport = r.blob;
  } catch (e) {
    showError(e);
  } finally {
    setBusy(false);
  }
}
let lastExport: Blob | null = null;
$('save').addEventListener('click', () => void save());
$('saveWa').addEventListener('click', () => void save(true));

function download(blob: Blob, name: string) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
}

// ---------------------------------------------------------------- lote
interface BatchItem { file: File; li: HTMLLIElement; status: 'pendiente' | 'listo' | 'error'; out?: { name: string; blob: Blob } }
let batch: BatchItem[] = [];
let batchCancelled = false;
let batchProgress: ((f: number, stage: string) => void) | null = null;
const batchActive = () => !$('batch').hidden;

function openBatch(files: File[]) {
  photo = null;
  result = null;
  document.body.classList.remove('has-result');
  document.body.classList.add('has-photo');
  $('viewerWrap').hidden = true;
  $('batch').hidden = false;
  for (const id of ['secFile', 'secDiag', 'secResult', 'secRun', 'secPlan']) $(id).hidden = true;
  $('secExport').hidden = false;
  $('save').hidden = true;
  $('saveInfo').textContent = '';
  hideError();
  $('batchCount').textContent = String(files.length);
  const list = $('batchList');
  list.replaceChildren();
  batch = files.map((file) => {
    const li = document.createElement('li');
    const img = document.createElement('img');
    img.alt = '';
    img.loading = 'lazy';
    img.src = URL.createObjectURL(file);
    img.onload = () => URL.revokeObjectURL(img.src);
    const mid = document.createElement('div');
    mid.innerHTML = `<div class="name"></div><div class="st" aria-live="polite">Pendiente · ${mb(file.size)}</div><div class="mini" aria-hidden="true"><div></div></div>`;
    mid.querySelector('.name')!.textContent = file.name;
    const act = document.createElement('div');
    li.append(img, mid, act);
    list.appendChild(li);
    return { file, li, status: 'pendiente' as const };
  });
  $<HTMLButtonElement>('batchZip').disabled = true;
  $('batchGo').focus();
}
function closeBatch() {
  $('batch').hidden = true;
  $('save').hidden = false;
  batch = [];
  if (!photo) {
    document.body.classList.remove('has-photo');
    $('secExport').hidden = true;
  }
}
$('batchClose').addEventListener('click', () => { if (!busy) closeBatch(); });

async function runBatch() {
  if (busy || !batch.length) return;
  await ready;
  hideError();
  batchCancelled = false;
  batchAutoConfirm = false;
  setBusy(true, 'Procesando lote…');
  $('secRun').hidden = false;
  $('go').hidden = true;
  const fixed = $<HTMLSelectElement>('batchIntensity').value;
  let done = 0;
  try {
    for (const it of batch) {
      if (batchCancelled) break;
      if (it.status === 'listo') { done++; continue; }
      const st = it.li.querySelector('.st')!;
      const bar = it.li.querySelector<HTMLDivElement>('.mini div')!;
      st.className = 'st';
      batchProgress = (f, stage) => { bar.style.width = `${Math.round(f * 100)}%`; st.textContent = `${stage} · ${Math.round(f * 100)} %`; };
      try {
        st.textContent = 'Abriendo…';
        const bytes = await it.file.arrayBuffer();
        await engine.load(bytes, opts().lite!);
        const pi = await engine.plan(opts());
        if (!(batchAutoConfirm || autoConfirm) && !(await confirmDownloads(pi.pending, true))) { batchCancelled = true; st.textContent = 'Pendiente'; break; }
        const r = await engine.process(opts(), hfToken());
        const t = fixed === 'auto' ? r.plan.suggestedIntensity : Number(fixed);
        st.textContent = 'Guardando…';
        const ex = await engine.export(r, exportOpts(t));
        it.out = { name: outName(it.file.name, fmt()), blob: ex.blob };
        it.status = 'listo';
        done++;
        st.className = 'st done';
        st.textContent = `Lista · ${r.w}×${r.h} · intensidad ${Math.round(t * 100)} % · ${mb(ex.blob.size)}`;
        bar.style.width = '100%';
        const a = document.createElement('button');
        a.type = 'button';
        a.className = 'btn small';
        a.textContent = 'Descargar';
        a.setAttribute('aria-label', `Descargar ${it.out.name}`);
        a.onclick = () => download(it.out!.blob, it.out!.name);
        it.li.lastElementChild!.replaceChildren(a);
      } catch (e) {
        if (e instanceof CancelError) { st.textContent = 'Cancelada'; break; }
        it.status = 'error';
        st.className = 'st err';
        st.textContent = `Error: ${e instanceof Error ? e.message : e}`;
      }
      $('stage').textContent = `Lote: ${done} de ${batch.length} listas`;
    }
  } finally {
    batchProgress = null;
    setBusy(false);
    $('go').hidden = false;
    $('secRun').hidden = batchActive() && !$('error').textContent; // el estado queda en cada fila
    $('stage').textContent = `Lote: ${done} de ${batch.length} listas`;
    $<HTMLButtonElement>('batchZip').disabled = !batch.some((b) => b.out);
  }
}
$('batchGo').addEventListener('click', () => void runBatch());
$('batchZip').addEventListener('click', async () => {
  const files = await Promise.all(batch.filter((b) => b.out).map(async (b) => ({ name: b.out!.name, data: new Uint8Array(await b.out!.blob.arrayBuffer()) })));
  // nombres repetidos: se numeran
  const seen = new Map<string, number>();
  for (const f of files) {
    const n = seen.get(f.name) ?? 0;
    seen.set(f.name, n + 1);
    if (n) f.name = f.name.replace(/(\.[^.]+)$/, `-${n + 1}$1`);
  }
  download(new Blob([zipStore(files) as Uint8Array<ArrayBuffer>], { type: 'application/zip' }), 'fotos-mejoradas.zip');
});

// ---------------------------------------------------------------- API de pruebas (Playwright)
declare global { interface Window { __app: unknown } }
window.__app = {
  ready,
  engine,
  viewer,
  setAutoConfirm: (v: boolean) => (autoConfirm = v),
  state: () => ({ photo: photo && { name: photo.name, w: photo.w, h: photo.h }, result: result && { w: result.w, h: result.h, plan: result.plan }, busy, lastExportSize: lastExport?.size ?? 0 }),
  lastExport: async () => (lastExport ? new Uint8Array(await lastExport.arrayBuffer()) : null),
  batchOutputs: () => batch.map((b) => b.out && { name: b.out.name, size: b.out.blob.size }),
};
