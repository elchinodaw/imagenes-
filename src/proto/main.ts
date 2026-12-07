import type { Diagnosis, EnhanceOptions, Plan } from '../core/types';
import { BlendView } from './blendgl';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const BASE = import.meta.env.BASE_URL;
const mb = (b: number) => `${(b / 1048576).toFixed(1).replace('.', ',')} MB`;
const secs = (s: number) => (s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);

let worker: Worker;
let bytes: ArrayBuffer | null = null;
let lastPlan: Plan | null = null;
let result: { w: number; h: number; rgba: Uint8ClampedArray<ArrayBuffer>; orig: Uint8ClampedArray<ArrayBuffer> } | null = null;
const view = new BlendView($('cRes'));
type Msg = { type: string; [k: string]: any };
let waiter: ((m: Msg) => void) | null = null;
let autoConfirm = false;

function startWorker(forceWasm: boolean): Promise<Msg> {
  worker?.terminate();
  worker = new Worker(new URL('../worker/enhance.worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = (e) => onMsg(e.data);
  worker.postMessage({ type: 'init', base: BASE, forceWasm });
  return next('ready');
}
function next(type: string): Promise<Msg> {
  return new Promise((res, rej) => {
    waiter = (m) => {
      if (m.type === type) res(m);
      else if (m.type === 'error') rej(new Error(m.message));
      else if (m.type === 'cancelled') rej(new Error('cancelado'));
    };
  });
}

function onMsg(m: Msg) {
  switch (m.type) {
    case 'ready': {
      const c = m.caps;
      $('caps').textContent =
        c.backend === 'webgpu'
          ? `Aceleración: WebGPU (${c.adapter}${c.f16 ? ', fp16' : ''})`
          : `Aceleración: WASM en CPU (${c.threads} hilo${c.threads > 1 ? 's' : ''}). Será más lento${c.reason ? ` — ${c.reason}` : ''}.`;
      break;
    }
    case 'loaded':
    case 'diag':
      showDiag(m.diag);
      break;
    case 'progress': {
      $('prog').hidden = false;
      $('barfill').style.width = `${Math.round(m.fraction * 100)}%`;
      $('stage').textContent = `${m.stage}${m.detail ? ` (${m.detail})` : ''} — ${Math.round(m.fraction * 100)}%`;
      $('eta').textContent = m.eta !== undefined && m.fraction < 1 ? `· faltan ~${secs(m.eta)}` : '';
      break;
    }
    case 'download':
      $('prog').hidden = false;
      $('stage').textContent = `Descargando modelo ${m.id}: ${mb(m.loaded)} de ${mb(m.total)}`;
      $('barfill').style.width = `${Math.round((m.loaded / m.total) * 100)}%`;
      break;
    case 'result':
      showResult(m);
      break;
    case 'error':
      $('stage').textContent = `Error: ${m.message}`;
      console.error(m.detail);
      break;
    case 'cancelled':
      $('stage').textContent = 'Proceso cancelado.';
      break;
  }
  waiter?.(m);
}

function showDiag(d: Diagnosis) {
  const ul = $('diag');
  ul.innerHTML = '';
  for (const l of d.labels) {
    const li = document.createElement('li');
    li.className = l.level;
    li.textContent = l.text;
    ul.appendChild(li);
  }
}

function opts(): EnhanceOptions {
  const s = ($('scale') as HTMLSelectElement).value;
  return {
    preset: ($('preset') as HTMLSelectElement).value as EnhanceOptions['preset'],
    scale: s === 'auto' ? 'auto' : (Number(s) as 1 | 2 | 4),
    fine: { noise: 1, detail: 1, clarity: 1, color: 1, grain: 1 },
    classicOnly: ($('classic') as HTMLInputElement).checked,
  };
}

async function load(buf: ArrayBuffer) {
  bytes = buf;
  result = null;
  $('out').hidden = true;
  worker.postMessage({ type: 'load', bytes: buf.slice(0) }, []);
  await next('loaded');
  ($('go') as HTMLButtonElement).disabled = false;
  await refreshPlan();
}

async function refreshPlan(): Promise<Msg> {
  worker.postMessage({ type: 'plan', opts: opts() });
  const m = await next('plan');
  lastPlan = m.plan;
  const p: Plan = m.plan;
  $('planinfo').textContent = `Salida ${p.outW}×${p.outH} (${((p.outW * p.outH) / 1e6).toFixed(1).replace('.', ',')} MP) · denoise: ${p.denoise.kind} · SR: ${p.sr.model ?? 'bicúbica'} · tiempo estimado ~${secs(m.estimate)}${p.warnings.length ? ' · ' + p.warnings.join(' ') : ''}`;
  return m;
}

async function run() {
  if (!bytes) return;
  const m = await refreshPlan();
  if (m.pending.length && !autoConfirm) {
    const ul = $('dllist');
    ul.innerHTML = '';
    let total = 0;
    for (const p of m.pending) {
      const li = document.createElement('li');
      li.textContent = `${p.id}: ${mb(p.bytes)}`;
      ul.appendChild(li);
      total += p.bytes;
    }
    $('dltotal').textContent = `Total: ${mb(total)}`;
    const dlg = $('dl') as HTMLDialogElement;
    dlg.showModal();
    const ok = await new Promise<boolean>((r) => dlg.addEventListener('close', () => r(dlg.returnValue === 'ok'), { once: true }));
    if (!ok) return;
  }
  ($('go') as HTMLButtonElement).disabled = true;
  $('prog').hidden = false;
  $('cancel').hidden = false;
  worker.postMessage({ type: 'process', opts: opts() });
  try {
    return await next('result');
  } finally {
    ($('go') as HTMLButtonElement).disabled = false;
    $('cancel').hidden = true;
  }
}

function showResult(m: Msg) {
  result = { w: m.w, h: m.h, rgba: new Uint8ClampedArray(m.rgba), orig: new Uint8ClampedArray(m.orig) };
  const co = $('cOrig') as HTMLCanvasElement;
  co.width = m.w;
  co.height = m.h;
  co.getContext('2d')!.putImageData(new ImageData(result.orig, m.w, m.h), 0, 0);
  view.set(m.w, m.h, result.orig, result.rgba);
  const sug = Math.round((m.plan as Plan).suggestedIntensity * 100);
  ($('intensity') as HTMLInputElement).value = String(sug);
  applyIntensity();
  applySplit();
  $('out').hidden = false;
  $('info').textContent = `${m.w}×${m.h} · ${m.backend.toUpperCase()} · ${secs(m.timings.wall / 1000)}`;
  $('stage').textContent = `Listo en ${secs(m.timings.wall / 1000)}.`;
}

function applyIntensity() {
  const v = Number(($('intensity') as HTMLInputElement).value);
  $('ival').textContent = `${v}%`;
  view.draw(v / 100);
}
function applySplit() {
  const v = Number(($('split') as HTMLInputElement).value);
  ($('cRes') as HTMLCanvasElement).style.clipPath = `inset(0 0 0 ${v}%)`;
  $('divider').style.left = `${v}%`;
}

// ---- eventos ----
$('file').addEventListener('change', async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) await load(await f.arrayBuffer());
});
const drop = $('drop');
drop.addEventListener('click', (e) => { if (e.target === drop) ($('file') as HTMLInputElement).click(); });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') ($('file') as HTMLInputElement).click(); });
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', async (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  const f = e.dataTransfer?.files?.[0];
  if (f) await load(await f.arrayBuffer());
});
window.addEventListener('paste', async (e) => {
  const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
  if (f) await load(await f.arrayBuffer());
});
$('go').addEventListener('click', () => void run().catch((e) => console.error(e)));
$('cancel').addEventListener('click', () => worker.postMessage({ type: 'cancel' }));
$('intensity').addEventListener('input', applyIntensity);
$('split').addEventListener('input', applySplit);
$('z100').addEventListener('change', (e) => $('stack').classList.toggle('fit', !(e.target as HTMLInputElement).checked));
for (const id of ['preset', 'scale', 'classic']) $(id).addEventListener('change', () => { if (bytes) void refreshPlan(); });
$('wasm').addEventListener('change', async (e) => {
  await startWorker((e.target as HTMLInputElement).checked);
  if (bytes) await load(bytes);
});
$('save').addEventListener('click', () => {
  ($('cRes') as HTMLCanvasElement).toBlob((b) => {
    if (!b) return;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b);
    a.download = 'foto-mejorada.png';
    a.click();
  }, 'image/png');
});

// ---- API para pruebas automáticas (Playwright) ----
declare global {
  interface Window { __fm: unknown }
}
window.__fm = {
  ready: startWorker(new URLSearchParams(location.search).has('wasm')),
  async run(url: string, o: Partial<EnhanceOptions> & { intensity?: number }) {
    autoConfirm = true;
    const buf = await (await fetch(url)).arrayBuffer();
    await load(buf);
    if (o.preset) ($('preset') as HTMLSelectElement).value = o.preset;
    if (o.scale) ($('scale') as HTMLSelectElement).value = String(o.scale);
    ($('classic') as HTMLInputElement).checked = !!o.classicOnly;
    const t0 = performance.now();
    const m = (await run())!;
    const wall = performance.now() - t0;
    if (o.intensity !== undefined) {
      ($('intensity') as HTMLInputElement).value = String(Math.round(o.intensity * 100));
      applyIntensity();
    }
    const blob: Blob = await new Promise((r) => ($('cRes') as HTMLCanvasElement).toBlob((b) => r(b!), 'image/png'));
    const png = await new Promise<string>((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result as string); fr.readAsDataURL(blob); });
    return { png, plan: m.plan, diag: m.diag, timings: m.timings, wall, backend: m.backend, caps: $('caps').textContent };
  },
  plan: () => lastPlan,
};
