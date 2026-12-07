const $ = (id: string) => document.getElementById(id)!;
const rows: Record<string, unknown>[] = [];
let caps: unknown = null;
const fmt = (ms?: number) => (ms === undefined ? '—' : ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(2).replace('.', ',')} s`);
async function run(): Promise<{ caps: unknown; rows: unknown[] }> {
  rows.length = 0;
  $('tbl').querySelector('tbody')!.innerHTML = '';
  ($('go') as HTMLButtonElement).disabled = true;
  const w = new Worker(new URL('./bench.worker.ts', import.meta.url), { type: 'module' });
  const forceWasm = ($('be') as HTMLSelectElement).value === 'wasm' || new URLSearchParams(location.search).has('wasm');
  w.postMessage({ base: import.meta.env.BASE_URL, forceWasm, full: ($('full') as HTMLInputElement).checked });
  return new Promise((resolve, reject) => {
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'caps') {
        caps = m.caps;
        $('caps').textContent = m.caps.backend === 'webgpu' ? `WebGPU: ${m.caps.adapter}${m.caps.f16 ? ' (fp16)' : ' (sin fp16)'}` : `WASM: ${m.caps.threads} hilo(s)${m.caps.reason ? ' — ' + m.caps.reason : ''}`;
      } else if (m.type === 'status') $('status').textContent = m.text;
      else if (m.type === 'row') {
        rows.push(m);
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${m.name}</td><td>${fmt(m.first)}</td><td>${fmt(m.med)}</td><td>${m.spm !== undefined ? m.spm.toFixed(3).replace('.', ',') : '—'}</td><td>${m.note ?? ''}</td>`;
        $('tbl').querySelector('tbody')!.appendChild(tr);
      } else if (m.type === 'done' || m.type === 'error') {
        $('status').textContent = m.type === 'done' ? 'Listo.' : `Error: ${m.message}`;
        ($('go') as HTMLButtonElement).disabled = false;
        ($('copy') as HTMLButtonElement).disabled = false;
        w.terminate();
        if (m.type === 'done') resolve({ caps, rows }); else reject(new Error(m.message));
      }
    };
  });
}
$('go').addEventListener('click', () => void run());
$('copy').addEventListener('click', () => navigator.clipboard.writeText(JSON.stringify({ caps, rows, ua: navigator.userAgent }, null, 1)));
(window as unknown as { __bench: unknown }).__bench = { run };
