// Copia el runtime de ONNX Runtime Web a public/ort/:
// - los .mjs (código de arranque, chicos) tal cual;
// - los .wasm comprimidos con gzip (.wasm.gz): la app los descarga con progreso, los guarda en la caché
//   junto a los modelos, verifica su sha256 y se los pasa a ORT con env.wasm.wasmBinary.
// Genera public/ort/runtime.json con tamaños para mostrarlos antes de descargar.
import { cpSync, mkdirSync, readdirSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { gzipSync, constants } from 'node:zlib';
import { createHash } from 'node:crypto';

const src = 'node_modules/onnxruntime-web/dist/';
const dst = 'public/ort/';
mkdirSync(dst, { recursive: true });
for (const f of readdirSync(dst)) rmSync(dst + f);
// webgpu: paquete "onnxruntime-web/webgpu" (asyncify); wasm: paquete "onnxruntime-web/wasm"
const kinds = { webgpu: 'ort-wasm-simd-threaded.asyncify', wasm: 'ort-wasm-simd-threaded' };
const runtime = {};
for (const [kind, base] of Object.entries(kinds)) {
  cpSync(`${src}${base}.mjs`, `${dst}${base}.mjs`);
  const raw = readFileSync(`${src}${base}.wasm`);
  const gz = gzipSync(raw, { level: constants.Z_BEST_COMPRESSION });
  // cabecera gzip con mtime 0 (reproducible)
  gz.writeUInt32LE(0, 4);
  writeFileSync(`${dst}${base}.wasm.gz`, gz);
  runtime[kind] = { file: `${base}.wasm.gz`, bytes: gz.length, rawBytes: raw.length, sha256: createHash('sha256').update(raw).digest('hex') };
}
const version = JSON.parse(readFileSync('node_modules/onnxruntime-web/package.json', 'utf8')).version;
writeFileSync(`${dst}runtime.json`, JSON.stringify({ version, runtime }, null, 1));
console.log('ORT copiado a public/ort/:', Object.entries(runtime).map(([k, v]) => `${k} ${(v.bytes / 1048576).toFixed(1)} MB`).join(', '));
