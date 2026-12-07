// Diagnóstico: salida cruda del modelo compacto (sin post) vs bicúbica, medias de color.
import { loadRGBA } from './load';
import { NodeRunner } from './node-runner';
import { fromRGBA, resize, cropReflect } from '../../src/core/image';
const img = fromRGBA(loadRGBA('test/images/09_perfecta/input.jpg'));
const r = new NodeRunner();
const t = cropReflect(img, 500, 350, 128, 128);
for (const id of ['compact-dn0', 'compact-dn50', 'compact-dn100']) {
  const o = await r.run(id, t.d, [1, 3, 128, 128]);
  const n = 512 * 512;
  const m = [0, 1, 2].map((c) => (o.data.subarray(c * n, (c + 1) * n).reduce((a, b) => a + b, 0) / n) * 255);
  const b = resize(t, 512, 512, 'cubic');
  const mb = [0, 1, 2].map((c) => (b.d.subarray(c * n, (c + 1) * n).reduce((a, x) => a + x, 0) / n) * 255);
  console.log(id, 'model', m.map((v) => v.toFixed(1)), 'bicubic', mb.map((v) => v.toFixed(1)));
}
