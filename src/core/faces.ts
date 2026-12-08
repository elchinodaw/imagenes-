import type { FaceBox, Img } from './types';
import { resize } from './image';

/** Tamaño de entrada fijo de YuNet (face_detection_yunet_2023mar). */
export const YUNET_SIZE = 640;

/**
 * Prepara la entrada de YuNet: la imagen se reduce para que su lado mayor mida 640 y se rellena con negro.
 * YuNet espera BGR en 0–255, NCHW, sin normalizar.
 */
export function yunetInput(img: Img): { tensor: Float32Array; scale: number } {
  const s = Math.min(1, YUNET_SIZE / Math.max(img.w, img.h));
  const w = Math.max(1, Math.round(img.w * s)), h = Math.max(1, Math.round(img.h * s));
  const r = s < 1 ? resize(img, w, h, 'lanczos3') : img;
  const S = YUNET_SIZE * YUNET_SIZE;
  const t = new Float32Array(3 * S);
  const n = r.w * r.h;
  for (let y = 0; y < r.h; y++)
    for (let x = 0; x < r.w; x++) {
      const i = y * r.w + x, o = y * YUNET_SIZE + x;
      t[o] = r.d[2 * n + i] * 255; // B
      t[S + o] = r.d[n + i] * 255; // G
      t[2 * S + o] = r.d[i] * 255; // R
    }
  return { tensor: t, scale: r.w / img.w };
}

/** Decodifica las salidas de YuNet (como cv::FaceDetectorYN) + NMS. Devuelve cajas en píxeles de la imagen original. */
export function yunetDecode(out: Record<string, Float32Array>, scale: number, scoreThr = 0.7, nmsThr = 0.3): FaceBox[] {
  const boxes: FaceBox[] = [];
  for (const stride of [8, 16, 32]) {
    const cols = YUNET_SIZE / stride;
    const cls = out[`cls_${stride}`], obj = out[`obj_${stride}`], bb = out[`bbox_${stride}`], kp = out[`kps_${stride}`];
    if (!cls || !obj || !bb) continue;
    for (let i = 0; i < cls.length; i++) {
      const c = Math.min(1, Math.max(0, cls[i])), o = Math.min(1, Math.max(0, obj[i]));
      const score = Math.sqrt(c * o);
      if (score < scoreThr) continue;
      const r = Math.floor(i / cols), col = i % cols;
      const cx = (col + bb[4 * i]) * stride, cy = (r + bb[4 * i + 1]) * stride;
      const w = Math.exp(bb[4 * i + 2]) * stride, h = Math.exp(bb[4 * i + 3]) * stride;
      const lm = kp ? Array.from({ length: 10 }, (_, k) => ((k % 2 ? r : col) + kp[10 * i + k]) * stride / scale) : undefined;
      boxes.push({ x: (cx - w / 2) / scale, y: (cy - h / 2) / scale, w: w / scale, h: h / scale, score, lm });
    }
  }
  boxes.sort((a, b) => b.score - a.score);
  const keep: FaceBox[] = [];
  for (const b of boxes) if (keep.every((k) => iou(k, b) < nmsThr)) keep.push(b);
  return keep;
}

function iou(a: FaceBox, b: FaceBox): number {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

/**
 * Máscara suave de rostro (elipse ampliada con borde difuminado) evaluada en coordenadas de salida.
 * `sx` es la escala de salida respecto de la entrada. Devuelve 0..1.
 */
export function faceMaskAt(faces: FaceBox[], x: number, y: number, sx: number): number {
  let m = 0;
  for (const f of faces) {
    const cx = (f.x + f.w / 2) * sx, cy = (f.y + f.h * 0.45) * sx;
    const rx = f.w * 0.75 * sx, ry = f.h * 0.85 * sx;
    const d = Math.hypot((x - cx) / rx, (y - cy) / ry);
    const v = d < 0.8 ? 1 : d > 1.2 ? 0 : 1 - (d - 0.8) / 0.4;
    if (v > m) m = v;
  }
  return m;
}
