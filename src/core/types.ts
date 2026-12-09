/** Imagen RGB planar en coma flotante (R, G y B contiguos), valores sRGB [0,1] salvo que se indique lineal. */
export interface Img {
  w: number;
  h: number;
  d: Float32Array; // longitud 3*w*h, planos R|G|B
}

/** Imagen de un solo canal. */
export interface Plane {
  w: number;
  h: number;
  d: Float32Array;
}

export interface RGBA8 {
  w: number;
  h: number;
  data: Uint8ClampedArray;
}

export interface FaceBox {
  x: number; // en píxeles de la imagen de entrada
  y: number;
  w: number;
  h: number;
  score: number;
  /** 5 puntos de YuNet (x,y ×5): ojo derecho, ojo izquierdo, nariz, comisura derecha, comisura izquierda (en px de la entrada). */
  lm?: number[];
}

export type Backend = 'webgpu' | 'wasm';
export type Preset = 'natural' | 'equilibrado' | 'maximo';
/** 'uhd' = ampliar hasta que el lado mayor llegue a ~3840 px (4K), como máximo x4. */
export type ScaleChoice = 'auto' | 1 | 2 | 4 | 'uhd';

export interface Diagnosis {
  width: number;
  height: number;
  megapixels: number;
  exposure: { p01: number; p50: number; p99: number; mean: number; clipLow: number; clipHigh: number; evOffset: number };
  /** Desvío estándar del ruido de luminancia en unidades 0–255 (estimador de Immerkaer robusto). */
  noise: { sigma: number; chroma: number };
  /** 0 = muy borrosa … 1 = nítida (relación de energía de alta frecuencia entre escalas). */
  sharpness: { score: number; ratio: number };
  jpeg: { quality: number | null; blockiness: number };
  faces: FaceBox[];
  color: { gains: [number, number, number]; castStrength: number; dominantLegit: number; neutralFraction: number };
  dynamicRange: { stops: number; key: number; lowContrast: number };
  /** 0 = foto excelente … 1 = muy degradada. Controla la intensidad global. */
  severity: number;
  labels: { text: string; level: 'ok' | 'info' | 'warn' }[];
}

export interface FineSettings {
  noise: number; // 0..2 multiplicador
  detail: number; // 0..2
  clarity: number; // 0..2
  color: number; // 0..2
  grain: number; // 0..2
}

export interface EnhanceOptions {
  preset: Preset;
  scale: ScaleChoice;
  fine: FineSettings;
  /** Desactiva toda la IA: bicúbica + ajuste clásico (para comparar). */
  classicOnly?: boolean;
  /** Quitar motas de polvo (solo actúa si detecta muchas, típico de escaneos). Por defecto, sí. */
  despeckle?: boolean;
  /** Restaurar caras con CodeFormer (si hay caras). Por defecto, sí (salvo modo liviano). */
  faceRestore?: boolean;
  /** Fidelidad de la restauración de caras 0..1 (alto = más parecido a la foto, bajo = más nítido e inventado). */
  faceFidelity?: number;
  /** Modo Ultra: ampliación generativa x4 en la nube (Hugging Face). La foto sale del equipo. */
  ultra?: boolean;
  /** Configuración liviana (móviles): teselas chicas, sin modelos pesados. */
  lite?: boolean;
  maxOutputMP?: number;
  /** Solo para evaluación: desactiva el ajuste tonal/color (mide únicamente la restauración). */
  noTone?: boolean;
}

export interface Plan {
  backend: Backend;
  outW: number;
  outH: number;
  outScale: number;
  /** Escala aplicada a la entrada antes del modelo (1 o 0.5). */
  preScale: number;
  denoise: { kind: 'none' | 'scunet' | 'classic'; strength: number };
  /** 'cloud' = modo Ultra: la ampliación generativa x4 la hace la nube (InvSR) y llega hecha al pipeline. */
  sr: { kind: 'bicubic' | 'compact' | 'esrgan' | 'cloud'; model: string | null; modelScale: number; tile: number; margin: number };
  /** Fracción del detalle aportado por el modelo de SR que se conserva (0..1); a x1 en fotos nítidas es baja. */
  srMix: number;
  /** Peso de la reinyección de textura original (0..1). */
  texture: number;
  faceProtect: number;
  /** Restauración de caras con CodeFormer (null = no se usa). */
  faceRestore: { fidelity: number; amount: number } | null;
  tone: ToneParams;
  sharpen: { amount: number; radius: number };
  grain: number;
  /** Intensidad sugerida por defecto para el deslizador (0..1). */
  suggestedIntensity: number;
  models: string[];
  warnings: string[];
  despeckle: boolean;
  /** Modo Ultra: tamaño de la imagen que se sube a la nube (null = no se usa la nube). */
  cloud: { inW: number; inH: number } | null;
}

export interface ToneParams {
  wbGains: [number, number, number];
  exposureGain: number;
  blackPoint: number; // lineal
  whitePoint: number; // lineal
  compress: number; // 1 = sin compresión de rango
  shadowLift: number; // 0..1
  highlightRecover: number; // 0..1
  clarityMid: number;
  clarityFine: number;
  contrast: number; // fuerza de la curva S
  vibrance: number;
  baseRadiusFrac: number; // radio de la capa base relativo a la diagonal
  levels: number; // 0..1 fuerza del auto-niveles (solo fotos planas/brumosas)
}

export type ProgressFn = (stage: string, fraction: number, detail?: string) => void;

export class CancelledError extends Error {
  constructor() {
    super('Proceso cancelado');
    this.name = 'CancelledError';
  }
}
