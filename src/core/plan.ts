import type { Backend, Diagnosis, EnhanceOptions, Plan } from './types';
import { makeToneParams, neutralTone } from './tone';
import { cloudInputSize, CLOUD_SCALE } from '../ml/cloud';

const PRESET = { natural: 0.7, equilibrado: 1, maximo: 1.25 } as const;

/** Costo aproximado (s por MP de salida del modelo) para el tiempo estimado inicial; se refina en vivo. */
export const COST: Record<Backend, Record<string, number>> = {
  webgpu: { compact: 0.06, esrgan: 0.6, scunet: 1.2, classic: 0.05, face: 1.5 },
  wasm: { compact: 0.7, esrgan: 9, scunet: 30, classic: 0.15, face: 25 },
};

export interface PlanCaps {
  backend: Backend;
}

export function makePlan(diag: Diagnosis, opts: EnhanceOptions, caps: PlanCaps): Plan {
  const warnings: string[] = [];
  const P = PRESET[opts.preset];
  const mp = diag.megapixels;
  const lite = !!opts.lite;
  const cap = Math.min(opts.maxOutputMP ?? 36, lite ? 12 : 36);

  // ---- escala de salida ----
  // 4K: el lado mayor llega a ~3840 px (en Máximo es la opción automática para fotos de hasta ~8 MP)
  const longSide = Math.max(diag.width, diag.height);
  const uhd = Math.min(4, Math.max(1, 3840 / longSide));
  const scaleChoice = opts.scale === 'auto' && opts.preset === 'maximo' && !lite ? 'uhd' : opts.scale;
  let want: number = scaleChoice === 'uhd' ? uhd : scaleChoice === 'auto' ? (mp <= 0.8 ? 4 : mp <= 4 ? 2 : 1) : scaleChoice;
  if (lite && want > 2) want = 2;
  if (want === 4 && mp > 2.2 && scaleChoice !== 'uhd') {
    warnings.push('La ampliación x4 se limita a fotos de hasta ~2 MP; se usa x2.');
    want = 2;
  }
  let outScale = want;
  if (mp * outScale * outScale > cap) {
    outScale = Math.max(1, Math.sqrt(cap / mp));
    if (want > 1) warnings.push(`La salida se limita a ${cap} MP: ampliación x${outScale.toFixed(2).replace('.', ',')}.`);
  }
  let inScale = 1;
  if (mp > cap) {
    inScale = Math.sqrt(cap / mp);
    outScale = inScale;
    warnings.push(`La foto supera ${cap} MP: se reduce a ${cap} MP para poder procesarla con la memoria disponible.`);
  }
  const outW = Math.max(1, Math.round(diag.width * outScale));
  const outH = Math.max(1, Math.round(diag.height * outScale));

  // ---- ruido / denoise ----
  const q = diag.jpeg.quality;
  // JPEG: por debajo de calidad ~75 (WhatsApp, redes) ya hay bloques y halos visibles que conviene limpiar
  const jpegEq = q !== null ? Math.max(0, (80 - q) / 4) : Math.max(0, (diag.jpeg.blockiness - 1.15) * 10);
  const sEff = Math.max(diag.noise.sigma, diag.noise.chroma * 0.6, jpegEq) * opts.fine.noise;
  const dn = Math.min(1, Math.max(0, (sEff - 2.5) / 7));

  const classic = !!opts.classicOnly;
  let srKind: Plan['sr']['kind'] = classic ? 'bicubic' : opts.preset === 'maximo' && caps.backend === 'webgpu' && !lite ? 'esrgan' : 'compact';
  // ---- prescala: x1 se hace como (reducir a la mitad → x4 del modelo → reducir) para fotos grandes ----
  const modelScale = srKind === 'esrgan' ? (outScale <= 2 ? 2 : 4) : srKind === 'compact' ? 4 : 1;
  const budget = caps.backend === 'webgpu' ? (srKind === 'esrgan' ? 40 : 90) : lite ? 12 : 50;
  let preScale = inScale;
  if (srKind !== 'bicubic') {
    while (mp * preScale * preScale * modelScale * modelScale > budget && preScale * modelScale > outScale * 1.01) preScale /= 2;
    if (mp * preScale * preScale * modelScale * modelScale > budget) {
      if (srKind === 'esrgan') {
        srKind = 'compact';
        warnings.push('La foto es grande para el modelo pesado: se usa el modelo rápido.');
      }
    }
  }

  let denoiseKind: Plan['denoise']['kind'] = 'none';
  const dMP = mp * preScale * preScale;
  if (dn > 0.12) {
    if (classic) denoiseKind = 'classic';
    else if (caps.backend === 'webgpu' && !lite) denoiseKind = 'scunet';
    else if (dMP <= 0.6 && !lite) denoiseKind = 'scunet';
    else {
      denoiseKind = 'classic';
      if (dn > 0.4) warnings.push('Sin WebGPU: el denoise usa el modelo rápido + filtro clásico (calidad algo menor).');
    }
  }
  // variante del modelo compacto según el ruido que quede tras el denoise
  const residual = denoiseKind === 'scunet' ? dn * 0.25 : dn;
  const compactId = residual < 0.2 ? 'compact-dn0' : residual < 0.55 ? 'compact-dn50' : 'compact-dn100';
  const srModel = srKind === 'compact' ? compactId : srKind === 'esrgan' ? (modelScale === 2 ? 'esrgan-x2plus' : 'esrgan-x4plus') : null;

  const sharpScore = diag.sharpness.score;
  const tone = opts.noTone ? neutralTone() : makeToneParams(diag, opts.preset, opts.fine);
  const faceCount = diag.faces.length;
  // rostros chicos => más conservador (el modelo inventa más rasgos cuando hay pocos píxeles)
  const minFace = faceCount ? Math.min(...diag.faces.map((f) => Math.max(f.w, f.h))) : 0;
  const faceProtect = faceCount ? Math.min(0.75, Math.max(0.25, 0.75 - (minFace - 48) / 300)) * (srKind === 'esrgan' ? 1.2 : 1) : 0;

  const restorable = diag.faces.filter((f) => f.lm && Math.max(f.w, f.h) >= 24);
  const faceRestore = !classic && !lite && opts.faceRestore !== false && restorable.length
    ? { fidelity: opts.faceFidelity ?? (opts.preset === 'maximo' ? 0.5 : opts.preset === 'natural' ? 0.85 : 0.7), amount: 1 }
    : null;

  const models: string[] = [];
  if (faceRestore) models.push('codeformer');
  if (denoiseKind === 'scunet') models.push('scunet-real');
  if (srModel) models.push(srModel);
  if (faceCount && srKind === 'esrgan') models.push(compactId);

  const tile = srKind === 'esrgan' ? 128 : caps.backend === 'webgpu' ? 256 : 192;
  const plan: Plan = {
    backend: caps.backend,
    outW,
    outH,
    outScale,
    preScale,
    denoise: { kind: denoiseKind, strength: denoiseStrength(dn) * Math.min(1.2, opts.fine.noise) },
    sr: { kind: srKind, model: srModel, modelScale, tile, margin: srKind === 'esrgan' ? 12 : 16 },
    srMix: srMixFor(outScale, sharpScore, dn, diag, opts.preset),
    texture: Math.min(1, (0.5 + 0.4 * (1 - dn)) * Math.min(1.5, opts.fine.detail)) * (classic ? 0.6 : 1),
    faceProtect: Math.min(0.9, faceProtect) * (faceRestore ? 0.5 : 1),
    faceRestore,
    tone,
    sharpen: {
      amount: Math.min(1.4, (0.25 + 0.55 * (1 - sharpScore) + (outScale > 1.5 ? 0.15 : 0)) * P * opts.fine.detail),
      radius: outScale > 1.5 ? 1.1 : 0.8,
    },
    grain: (dn > 0.2 || outScale > 1.5 ? 0.35 : 0.15) * opts.fine.grain * (opts.preset === 'maximo' ? 0.7 : 1),
    suggestedIntensity: Math.round((0.55 + 0.45 * diag.severity) * 100) / 100,
    models,
    despeckle: opts.despeckle !== false,
    warnings,
    cloud: null,
  };
  return opts.ultra && !classic ? cloudPlan(plan, diag, cap) : plan;
}

/**
 * Modo Ultra: la nube (InvSR) limpia y amplía x4 generando detalle; acá solo queda pegar las caras restauradas
 * localmente (más fieles que las que inventa la nube), el ajuste de tono y anclar los colores al original.
 * Sin denoise, nitidez, textura ni grano locales: el modelo generativo ya aporta todo eso.
 */
function cloudPlan(p: Plan, diag: Diagnosis, cap: number): Plan {
  const ci = cloudInputSize(diag.width, diag.height);
  let k = CLOUD_SCALE;
  if (ci.w * ci.h * k * k > cap * 1e6) k = Math.sqrt((cap * 1e6) / (ci.w * ci.h));
  const outW = Math.max(1, Math.round(ci.w * k)), outH = Math.max(1, Math.round(ci.h * k));
  return {
    ...p,
    outW,
    outH,
    outScale: outW / diag.width,
    preScale: 1,
    denoise: { kind: 'none', strength: 0 },
    sr: { kind: 'cloud', model: null, modelScale: CLOUD_SCALE, tile: 256, margin: 0 },
    srMix: 1,
    texture: 0,
    // el ajuste de tono (sombras/luces) baja el contraste local del detalle generado: se le devuelve con nitidez suave
    sharpen: { amount: cloudSharpen(), radius: 1 },
    grain: 0,
    suggestedIntensity: 1,
    models: p.faceRestore ? ['codeformer'] : [],
    warnings: p.warnings.filter((w) => !/ampliación|modelo|WebGPU|salida se limita/i.test(w)),
    cloud: { inW: ci.w, inH: ci.h },
  };
}

/** Fuerza de SCUNet: suave con ruido moderado (no aplana pasto/piedra), plena solo con ruido fuerte. Calibrado con el barrido de la Etapa 2. */
export function denoiseStrength(dn: number): number {
  return Math.min(1, 0.3 + 0.5 * Math.pow(dn, 1.5));
}

/**
 * Cuánto del detalle generado por la IA se usa. Ampliando (x2/x4) el modelo es imprescindible.
 * A x1, en fotos ya nítidas y limpias el modelo tiende a reemplazar texturas naturales por otras "pintadas":
 * se usa poco. En fotos blandas, con ruido o JPEG, se usa mucho.
 */
export function srMixFor(outScale: number, sharp: number, dn: number, diag: Diagnosis, preset?: string): number {
  const env = (globalThis as { process?: { env?: Record<string, string> } }).process?.env?.SRMIX;
  if (env) return Number(env);
  if (outScale >= 1.5) return preset === 'maximo' ? 1 : 0.75; // barrido Etapa 2: +1 dB PSNR (menos detalle inventado) con LPIPS casi igual a 1.0
  // Con ruido moderado sobre texturas el detalle del modelo es menos fiel que el original limpiado: pesa la mitad.
  const need = Math.max(1 - sharp, 0.5 * dn, diag.jpeg.quality !== null && diag.jpeg.quality < 60 ? 1 : 0);
  return Math.min(1, 0.2 + 1.1 * need);
}

/** Tiempo estimado (s) del plan para la barra de progreso inicial. */
export function estimateSeconds(plan: Plan, diag: Diagnosis): number {
  const c = COST[plan.backend];
  const dMP = diag.megapixels * plan.preScale * plan.preScale;
  let t = 0;
  if (plan.denoise.kind === 'scunet') t += dMP * c.scunet;
  if (plan.cloud) t += 60; // subir + GPU en la nube (~40 s) + bajar; sin contar la cola
  else if (plan.sr.kind !== 'bicubic') {
    const ovh = (plan.sr.tile / (plan.sr.tile - 2 * plan.sr.margin)) ** 2;
    t += dMP * plan.sr.modelScale ** 2 * ovh * (plan.sr.kind === 'esrgan' ? c.esrgan : c.compact);
  }
  t += ((plan.outW * plan.outH) / 1e6) * c.classic * 6;
  if (plan.faceRestore) t += diag.faces.filter((f) => f.lm && Math.max(f.w, f.h) >= 24).length * c.face;
  return t;
}

/** Medido en la foto de prueba: 0,4 devuelve casi todo el detalle fino que el tono le saca a la salida de InvSR (3,25 → 3,63; InvSR 4,29), sin halos. */
function cloudSharpen(): number {
  const env = (globalThis as { process?: { env?: Record<string, string> } }).process?.env?.CSHARP;
  return env ? Number(env) : 0.4;
}
