import { loadRGBA } from './load';
import { NodeRunner } from './node-runner';
import { fromRGBA, resize, cropReflect, newImg } from '../../src/core/image';
import { reinjectTexture } from '../../src/core/detail';
import { gaussian } from '../../src/core/filters';
const img = fromRGBA(loadRGBA('test/images/09_perfecta/input.jpg'));
const t = cropReflect(img, 560, 420, 128, 128); // zona de grava
const r = new NodeRunner();
const o = await r.run('compact-dn0', t.d, [1, 3, 128, 128]);
const S4 = { w: 512, h: 512, d: o.data.slice() };
const S = resize(S4, 256, 256, 'lanczos3');
const O = resize(t, 256, 256, 'cubic');
const hpE = (im: any) => { const n = im.w * im.h; const Y = new Float32Array(n); for (let i = 0; i < n; i++) Y[i] = 0.2126 * im.d[i] + 0.7152 * im.d[n + i] + 0.0722 * im.d[2 * n + i]; const b = gaussian(Y, im.w, im.h, 1.8); let e = 0; for (let i = 0; i < n; i++) e += (Y[i] - b[i]) ** 2; return Math.sqrt(e / n) * 255; };
console.log('HP rms  original(cubic):', hpE(O).toFixed(2), ' modelo:', hpE(S).toFixed(2));
for (const amount of [0.5, 0.9]) {
  const S2 = { w: S.w, h: S.h, d: S.d.slice() };
  reinjectTexture(S2, O, { amount, noiseSigma: (2.42 / 255) * 0.6, hpSigma: 1.8 });
  console.log('tras reinyección', amount, hpE(S2).toFixed(2));
}
void newImg;
