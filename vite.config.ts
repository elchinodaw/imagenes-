import { defineConfig } from 'vite';
import { resolve } from 'node:path';

// COOP/COEP habilitan crossOriginIsolated => WASM multihilo (SharedArrayBuffer).
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

/**
 * ONNX Runtime referencia sus .wasm con new URL(..., import.meta.url) y Vite los copiaría a dist (43 MB).
 * La app no los usa: descarga public/ort/*.wasm.gz (comprimido, con caché y verificación) y se lo pasa a ORT
 * con env.wasm.wasmBinary. Se quitan del build; la prueba e2e comprueba que nunca se piden.
 */
const dropOrtWasm = {
  name: 'quitar-wasm-ort-sin-uso',
  apply: 'build' as const,
  generateBundle(_: unknown, bundle: Record<string, { fileName: string }>) {
    for (const k of Object.keys(bundle)) if (/ort-wasm-simd-threaded.*\.wasm$/.test(bundle[k].fileName)) delete bundle[k];
  },
};

export default defineConfig({
  plugins: [dropOrtWasm],
  server: { headers: isolation, port: 5173 },
  preview: { headers: isolation, port: 4173 },
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        main: resolve(import.meta.dirname, 'index.html'),
        proto: resolve(import.meta.dirname, 'proto.html'),
        bench: resolve(import.meta.dirname, 'bench.html'),
      },
    },
  },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
});
