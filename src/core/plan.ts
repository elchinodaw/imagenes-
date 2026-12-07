import type { Backend, Diagnosis, EnhanceOptions, Plan } from './types';
import { makeToneParams, neutralTone } from './tone';

const PRESET = { natural: 0.7, equilibrado: 1, maximo: 1.25 } as const;

/** Costo aproximado (s por MP de salida del modelo) para el tiempo estimado inicial; se refina en vivo. */
export const COST: Record<Backend, Record<string, number>> = {
  webgpu: { compact: 0.06, esrgan: 0.6, scunet: 1.2, classic: 0.05 },
  wasm: { compact: 0.7, esrgan: 9, scunet: 30, classic: 0.15 },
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
  let want: number = opts.scale === 'auto' ? (mp <= 0.8 ? 4 : mp <= 4 ? 2 : 1) : opts.scale;
  if (lite && want > 2) want = 2;
  if (want === 4 && mp > 2.2) {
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
  const jpegEq = q !== null ? Math.max(0, (65 - q) / 5) : Math.max(0, (diag.jpeg.blockiness - 1.15) * 10);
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

  const models: string[] = [];
  if (denoiseKind === 'scunet') models.push('scunet-real');
  if (srModel) models.push(srModel);
  if (faceCount && srKind === 'esrgan') models.push(compactId);

  const tile = srKind === 'esrgan' ? 128 : caps.backend === 'webgpu' ? 256 : 192;
  return {
    backend: caps.backend,
    outW,
    outH,
    outScale,
    preScale,
    denoise: { kind: denoiseKind, strength: denoiseStrength(dn) * Math.min(1.2, opts.fine.noise) },
    sr: { kind: srKind, model: srModel, modelScale, tile, margin: srKind === 'esrgan' ? 12 : 16 },
    srMix: srMixFor(outScale, sharpScore, dn, diag),
    texture: Math.min(1, (0.5 + 0.4 * (1 - dn)) * Math.min(1.5, opts.fine.detail)) * (classic ? 0.6 : 1),
    faceProtect: Math.min(0.9, faceProtect),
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
export function srMixFor(outScale: number, sharp: number, dn: number, diag: Diagnosis): number {
  const env = (globalThis as { process?: { env?: Record<string, string> } }).process?.env?.SRMIX;
  if (env) return Number(env);
  if (outScale >= 1.5) return 0.75; // barrido Etapa 2: +1 dB PSNR (menos detalle inventado) con LPIPS casi igual a 1.0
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
  if (plan.sr.kind !== 'bicubic') {
    const ovh = (plan.sr.tile / (plan.sr.tile - 2 * plan.sr.margin)) ** 2;
    t += dMP * plan.sr.modelScale ** 2 * ovh * (plan.sr.kind === 'esrgan' ? c.esrgan : c.compact);
  }
  t += ((plan.outW * plan.outH) / 1e6) * c.classic * 6;
  return t;
}
