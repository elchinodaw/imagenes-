// Ejecutor de modelos para Node (tests y evaluación rápida): mismos archivos ONNX que el navegador, ORT nativo en CPU.
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import * as ort from 'onnxruntime-node';
import type { ModelRunner } from '../../src/ml/models';

export class NodeRunner implements ModelRunner {
  backend = 'wasm' as const;
  private s = new Map<string, ort.InferenceSession>();
  constructor(private dir = 'public/models', private kind: 'w16' | 'fp16' = 'w16') {}
  private async session(id: string) {
    let s = this.s.get(id);
    if (!s) {
      const man = JSON.parse(readFileSync(`${this.dir}/manifest.json`, 'utf8'));
      const f = man.models[id].files[this.kind].file;
      const buf = gunzipSync(readFileSync(`${this.dir}/${f}`));
      s = await ort.InferenceSession.create(buf, { executionProviders: ['cpu'], graphOptimizationLevel: 'all', intraOpNumThreads: 4 });
      this.s.set(id, s);
    }
    return s;
  }
  async run(id: string, input: Float32Array, dims: number[]) {
    const s = await this.session(id);
    const o = (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', input, dims) }))[s.outputNames[0]];
    return { data: o.data as Float32Array, dims: [...o.dims] };
  }
  async runAll(id: string, input: Float32Array, dims: number[]) {
    const s = await this.session(id);
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', input, dims) });
    const r: Record<string, Float32Array> = {};
    for (const k of s.outputNames) r[k] = out[k].data as Float32Array;
    return r;
  }
  async release() { this.s.clear(); }
}
