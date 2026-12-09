import { describe, it, expect } from 'vitest';
import { cloudInputSize, friendlyCloudError, readQueue, CloudError, cloudUpscale } from '../../src/ml/cloud';
import { makePlan } from '../../src/core/plan';
import type { Diagnosis } from '../../src/core/types';

function fakeDiag(w: number, h: number): Diagnosis {
  return {
    width: w, height: h, megapixels: (w * h) / 1e6,
    exposure: { p01: 0.02, p50: 0.4, p99: 0.95, mean: 0.4, clipLow: 0, clipHigh: 0, evOffset: 0 },
    noise: { sigma: 6, chroma: 4 }, sharpness: { score: 0.4, ratio: 0.5 }, jpeg: { quality: 60, blockiness: 1.3 }, faces: [],
    color: { gains: [1, 1, 1], castStrength: 0, dominantLegit: 0, neutralFraction: 0.1 },
    dynamicRange: { stops: 7, key: 0, lowContrast: 0 }, severity: 0.4, labels: [],
  };
}
const fine = { noise: 1, detail: 1, clarity: 1, color: 1, grain: 1 };
const sse = (text: string) => new Response(text).body!;

describe('modo Ultra (nube)', () => {
  it('reduce la entrada a ~1,2 MP y no agranda las chicas', () => {
    expect(cloudInputSize(960, 1280)).toEqual({ w: 960, h: 1280 });
    const r = cloudInputSize(4000, 3000);
    expect(r.w / r.h).toBeCloseTo(4 / 3, 2);
    expect(r.w * r.h).toBeLessThanOrEqual(1.231e6);
    expect(cloudInputSize(300, 200)).toEqual({ w: 300, h: 200 });
  });

  it('plan Ultra: x4 desde la nube, sin denoise/SR/nitidez locales; solo caras locales', () => {
    const p = makePlan(fakeDiag(4000, 3000), { preset: 'equilibrado', scale: 2, fine, ultra: true }, { backend: 'wasm' });
    expect(p.sr.kind).toBe('cloud');
    expect(p.cloud).not.toBeNull();
    expect(p.outW).toBe(p.cloud!.inW * 4);
    expect(p.denoise.kind).toBe('none');
    expect(p.sharpen.amount).toBeLessThanOrEqual(0.5);
    expect(p.models.every((m) => m === 'codeformer')).toBe(true);
    // sin Ultra no hay nube
    expect(makePlan(fakeDiag(4000, 3000), { preset: 'equilibrado', scale: 2, fine }, { backend: 'wasm' }).cloud).toBeNull();
    // "solo clásico" gana sobre Ultra
    expect(makePlan(fakeDiag(800, 600), { preset: 'equilibrado', scale: 2, fine, ultra: true, classicOnly: true }, { backend: 'wasm' }).cloud).toBeNull();
  });

  it('modo liviano: la salida de la nube respeta el tope de 12 MP', () => {
    const p = makePlan(fakeDiag(960, 1280), { preset: 'equilibrado', scale: 'auto', fine, ultra: true, lite: true }, { backend: 'wasm' });
    expect((p.outW * p.outH) / 1e6).toBeLessThanOrEqual(12.01);
  });

  it('errores en palabras: cupo agotado, demo apagada, token inválido', () => {
    expect(friendlyCloudError('You have exceeded your ZeroGPU quota (60s requested vs. 0s left). Try again in 0:12:00.')).toMatch(/cupo gratis.*0:12:00/);
    expect(friendlyCloudError('', 503)).toMatch(/no está disponible/);
    expect(friendlyCloudError('', 401)).toMatch(/token/);
  });

  it('lee la cola de Gradio: devuelve los datos, o lanza con el mensaje real (cupo)', async () => {
    const said: string[] = [];
    const ok = await readQueue(sse('data: {"msg":"estimation","rank":2}\n\ndata: {"msg":"process_starts"}\n\ndata: {"msg":"process_completed","success":true,"output":{"data":[{"url":"https://x/a.webp"},{"url":"https://x/a.png"}]}}\n\n'), (m) => said.push(m));
    expect((ok[1] as { url: string }).url).toBe('https://x/a.png');
    expect(said[0]).toMatch(/2 antes/);
    await expect(readQueue(sse('data: {"msg":"process_completed","success":false,"output":{"error":"You have exceeded your ZeroGPU quota (60s requested vs. 0s left). Try again in 0:00:00."}}\n\n'))).rejects.toThrow(/cupo gratis/);
    await expect(readQueue(sse('data: {"msg":"heartbeat"}\n\n'))).rejects.toBeInstanceOf(CloudError);
  });

  it('flujo completo contra una demo simulada (sube, llama, lee SSE, baja el PNG)', async () => {
    const calls: string[] = [];
    const real = globalThis.fetch;
    globalThis.fetch = (async (url: string, init?: RequestInit) => {
      calls.push(`${init?.method ?? 'GET'} ${url.replace('https://demo', '')} ${(init?.headers as Record<string, string>)?.Authorization ?? ''}`.trim());
      if (url.endsWith('/upload')) return Response.json(['/tmp/foto.png']);
      if (url.endsWith('/config')) return Response.json({ dependencies: [{ id: 0, api_name: 'js_fn' }, { id: 2, api_name: 'predict', targets: [[16, 'click']] }] });
      if (url.endsWith('/queue/join')) {
        const b = JSON.parse(init!.body as string);
        expect(b.data[0].path).toBe('/tmp/foto.png');
        expect([b.fn_index, b.trigger_id]).toEqual([2, 16]);
        return Response.json({ event_id: 'e1' });
      }
      if (url.includes('/queue/data?session_hash=')) return new Response('data: {"msg":"process_completed","success":true,"output":{"data":[{"url":"https://demo/f.webp"},{"url":"https://demo/f.png"}]}}\n\n');
      if (url.endsWith('/f.png')) return new Response(new Blob(['PNG']));
      return new Response('', { status: 404 });
    }) as typeof fetch;
    try {
      const out = await cloudUpscale(new Blob(['x'], { type: 'image/png' }), { base: 'https://demo', token: 'hf_abc' });
      expect(await out.text()).toBe('PNG');
      expect(calls.map((c) => c.replace(/session_hash=\w+/, 'session_hash=S'))).toEqual(['POST /gradio_api/upload Bearer hf_abc', 'GET /config Bearer hf_abc', 'POST /gradio_api/queue/join Bearer hf_abc', 'GET /gradio_api/queue/data?session_hash=S Bearer hf_abc', 'GET /f.png Bearer hf_abc']);
    } finally {
      globalThis.fetch = real;
    }
  });
});
