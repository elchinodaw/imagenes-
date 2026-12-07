import { readFileSync } from 'node:fs';
import { loadRGBA } from './load';
import { fromRGBA } from '../../src/core/image';
import { diagnose } from '../../src/core/diagnose';
import { parseJpeg } from '../../src/core/jpeg';
const cases = JSON.parse(readFileSync('test/images/cases.json', 'utf8'));
const items: [string, string][] = Object.entries(cases).map(([k, v]: any) => [k, 'test/images/' + v.input]);
for (const [k, v] of Object.entries(cases) as any) if (v.ref) items.push([k + ' (ref)', 'test/images/' + v.ref]);
for (const [name, p] of items) {
  const img = fromRGBA(loadRGBA(p));
  const jq = parseJpeg(new Uint8Array(readFileSync(p))).quality;
  const t = performance.now();
  const d = diagnose(img, { jpegQuality: jq, faces: [] });
  console.log(`${name.padEnd(26)} σ=${d.noise.sigma.toFixed(2).padStart(5)} sharp=${d.sharpness.score.toFixed(2)}(${d.sharpness.ratio.toFixed(2)}) q=${String(jq).padStart(4)} blk=${d.jpeg.blockiness.toFixed(2)} ev=${d.exposure.evOffset.toFixed(2)} lowC=${d.dynamicRange.lowContrast.toFixed(2)} cast=${d.color.castStrength.toFixed(2)}/legit${d.color.dominantLegit.toFixed(2)} gains=${d.color.gains.map(g=>g.toFixed(2))} sev=${d.severity.toFixed(2)} ${(performance.now()-t).toFixed(0)}ms | ${d.labels.map(l=>l.text).join(', ')}`);
}
