"""Métricas PSNR / SSIM / LPIPS contra la referencia limpia (casos con referencia).
Compara: original ampliado (bicúbica), clásico (bicúbica + denoise/ajuste clásico) e IA, en modo
"solo restauración" (sin ajuste tonal), que es lo comparable con la referencia.
Uso: python3 -I scripts/eval/metrics.py <dir_salida>"""
import sys, json, os, warnings
import numpy as np, torch, lpips
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
warnings.filterwarnings('ignore')
d = sys.argv[1]
cases = json.load(open('test/images/cases.json'))
L = lpips.LPIPS(net='alex', verbose=False)
def ld(p): return np.asarray(Image.open(p).convert('RGB')).astype(np.float32) / 255
def lp(a, b):
    ta = torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1; tb = torch.from_numpy(b).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad(): return L(ta, tb).item()
rows = {}
for k, c in cases.items():
    if not c['ref'] or not os.path.exists(f'{d}/{k}_ia_rest.png'): continue
    ref = ld('test/images/' + c['ref'])
    r = {}
    for name, f in (('original', f'{d}/{k}_original.png'), ('clasico', f'{d}/{k}_clasico_rest.png'), ('ia', f'{d}/{k}_ia_rest.png')):
        a = ld(f)
        if a.shape != ref.shape:
            a = np.asarray(Image.fromarray((a * 255).round().astype(np.uint8)).resize((ref.shape[1], ref.shape[0]), Image.LANCZOS)).astype(np.float32) / 255
        r[name] = (float(psnr(ref, a, data_range=1)), float(ssim(ref, a, channel_axis=2, data_range=1)), float(lp(a, ref)))
    rows[k] = r
    print(f'{k:20s} ' + '  '.join(f'{n}: {v[0]:5.2f} dB {v[1]:.3f} {v[2]:.3f}' for n, v in r.items()), flush=True)
json.dump(rows, open(f'{d}/metrics.json', 'w'), indent=1)
m = {n: np.mean([r[n] for r in rows.values()], 0) for n in ('original', 'clasico', 'ia')}
print('PROMEDIO           ' + '  '.join(f'{n}: {v[0]:5.2f} dB {v[1]:.3f} {v[2]:.3f}' for n, v in m.items()))
