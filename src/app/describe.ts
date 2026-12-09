// Textos para personas: qué tiene la foto y qué se le va a hacer (sin jerga técnica).
import type { Diagnosis, Plan } from '../core/types';

export const MODEL_NAMES: Record<string, string> = {
  runtime: 'Motor de IA (ONNX Runtime)',
  yunet: 'Detector de rostros',
  'compact-dn0': 'Nitidez y ampliación (IA rápida)',
  'compact-dn50': 'Nitidez y ampliación (IA rápida, variante con limpieza)',
  'compact-dn100': 'Nitidez y ampliación (IA rápida, variante con más limpieza)',
  'scunet-real': 'Limpieza de ruido y compresión (IA)',
  'esrgan-x2plus': 'Ampliación x2 de máxima calidad (IA)',
  'esrgan-x4plus': 'Ampliación x4 de máxima calidad (IA)',
  codeformer: 'Restaurador de caras (CodeFormer)',
};

export const mb = (b: number): string => (b < 1048576 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${(b / 1048576).toFixed(b < 10 * 1048576 ? 1 : 0).replace('.', ',')} MB`);
export const secs = (s: number): string => (s < 60 ? `${Math.max(1, Math.round(s))} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`);
export const mp = (w: number, h: number): string => `${((w * h) / 1e6).toFixed(w * h < 1e7 ? 1 : 0).replace('.', ',')} MP`;

/** Resumen en una o dos frases del estado de la foto. */
export function describeDiagnosis(d: Diagnosis): string {
  const probs: string[] = [];
  const n = Math.max(d.noise.sigma, 0.6 * d.noise.chroma);
  if (n > 8) probs.push('bastante ruido');
  else if (n > 4.5) probs.push('algo de ruido');
  if (d.sharpness.score < 0.45) probs.push('poca nitidez');
  else if (d.sharpness.score < 0.75) probs.push('nitidez mejorable');
  if (d.jpeg.quality !== null && d.jpeg.quality < 50) probs.push('compresión JPEG fuerte');
  else if (d.jpeg.blockiness > 1.35) probs.push('artefactos de compresión');
  if (d.megapixels < 1) probs.push('poca resolución');
  if (d.exposure.evOffset > 0.2) probs.push('poca luz');
  else if (d.exposure.evOffset < -0.2) probs.push('exceso de luz');
  if (d.dynamicRange.lowContrast > 0.4) probs.push('bajo contraste');
  if (d.color.castStrength > 0.025 && d.color.dominantLegit < 0.4) probs.push('un tono de color desviado');
  if (!probs.length) return 'La foto está en buen estado: se aplicará una mejora sutil para no alterar lo que ya está bien.';
  const list = probs.length === 1 ? probs[0] : `${probs.slice(0, -1).join(', ')} y ${probs[probs.length - 1]}`;
  const sev = d.severity > 0.6 ? 'La foto necesita bastante ayuda' : d.severity > 0.3 ? 'La foto tiene margen de mejora' : 'La foto está bastante bien';
  return `${sev}: tiene ${list}.`;
}

/** Lista de pasos que hará el plan, en palabras. */
export function describePlan(p: Plan, faces: number, classicOnly: boolean): string[] {
  const steps: string[] = [];
  if (p.preScale < 1 && p.outScale <= 1) steps.push(`Se reduce a ${mp(p.outW, p.outH)} para que entre en la memoria del equipo.`);
  if (classicOnly) steps.push('Solo ajuste clásico (sin IA).');
  else {
    if (p.denoise.kind === 'scunet') steps.push('Limpieza de ruido y compresión con IA, cuidando las texturas.');
    else if (p.denoise.kind === 'classic') steps.push('Limpieza de ruido suave (filtro guiado).');
    if (p.cloud) steps.push(`Ampliación x4 con IA generativa en la nube (InvSR, Hugging Face): se sube la foto a ${mp(p.cloud.inW, p.cloud.inH)} y vuelve a ${mp(p.outW, p.outH)} con detalle nuevo.`);
    else if (p.sr.kind !== 'bicubic') {
      const sc = p.outScale;
      steps.push(sc >= 1.5 ? `Ampliación x${String(+sc.toFixed(2)).replace('.', ',')} con IA (${p.sr.kind === 'esrgan' ? 'máxima calidad' : 'rápida'}).` : 'Recuperación de nitidez con IA, sin cambiar el tamaño.');
    }
  }
  if (faces && p.faceRestore && !classicOnly) steps.push(`${faces === 1 ? 'Se detectó un rostro' : `Se detectaron ${faces} rostros`}: se redibujan con IA (fidelidad ${Math.round(p.faceRestore.fidelity * 100)} %), conservando el color y la luz de la foto.`);
  else if (faces) steps.push(`${faces === 1 ? 'Se detectó un rostro' : `Se detectaron ${faces} rostros`}: piel y rasgos se tratan con suavidad (sin inventar detalles).`);
  steps.push(p.cloud ? 'Ajuste final de luz y color, manteniendo los colores de la foto original.' : 'Ajuste final de luz y color, con nitidez controlada.');
  return steps;
}
