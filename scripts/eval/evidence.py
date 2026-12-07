"""Láminas de evidencia de la Etapa 2 a partir de test/out/node.
Uso: python3 -I scripts/eval/evidence.py [dir]   → escribe <dir>/evidencia_*.png
- intensidad: mezcla en luz lineal original↔IA a 0/30/sugerida/100 % (igual que el slider de la app)
- microtextura: piedra, piel y pasto al 100 % (original | clásico | IA | referencia)
- foto buena: original vs IA a intensidad sugerida, con ΔE medio y % de píxeles con cambio visible
"""
import sys, json, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = sys.argv[1] if len(sys.argv) > 1 else 'test/out/node'
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
CASES = json.load(open('test/images/cases.json'))
CROPS = json.load(open('scripts/eval/crops.json'))
LOG = {}
for line in open(f'{D}/run.log'):
    m = re.match(r'(\S+) (\{.*\})$', line.strip())
    if m: LOG[m.group(1)] = json.loads(m.group(2))

def load(p): return np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255
def lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
def blend(o, r, t): return srgb(lin(o) + t * (lin(r) - lin(o)))
def img(a): return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))

def label(im, text, z=1):
    if z > 1: im = im.resize((im.width * z, im.height * z), Image.NEAREST)
    dr = ImageDraw.Draw(im); dr.rectangle([0, 0, im.width, 22], fill=(0, 0, 0)); dr.text((6, 3), text, fill=(255, 255, 255), font=FONT)
    return im

def row(tiles, gap=6):
    out = Image.new('RGB', (sum(t.width for t in tiles) + gap * (len(tiles) - 1), max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles: out.paste(t, (x, 0)); x += t.width + gap
    return out

def col(rows, gap=6):
    out = Image.new('RGB', (max(r.width for r in rows), sum(r.height for r in rows) + gap * (len(rows) - 1)), 'white')
    y = 0
    for r in rows: out.paste(r, (0, y)); y += r.height + gap
    return out

def crop(a, case):
    x, y, s, z = CROPS[case]
    return a[y:y + s, x:x + s], z

def ref_for(case, shape):
    r = CASES[case].get('ref')
    if not r: return None
    im = Image.open('test/images/' + r).convert('RGB')
    if im.size != (shape[1], shape[0]): im = im.resize((shape[1], shape[0]), Image.LANCZOS)
    return np.asarray(im, dtype=np.float64) / 255

def oklab(rgb):
    l = lin(rgb)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(l @ M1.T) @ M2.T

# 1) intensidad
case = '06_retrato'
o, r = load(f'{D}/{case}_original.png'), load(f'{D}/{case}_ia.png')
sug = LOG.get(case, {}).get('plan', {}).get('intensity', 0.75)
tiles = []
for t, name in [(0, 'Intensidad 0 % (original)'), (0.3, 'Intensidad 30 %'), (sug, f'Sugerida {round(sug * 100)} %'), (1, 'Intensidad 100 %')]:
    c, z = crop(blend(o, r, t), case)
    tiles.append(label(img(c), name, z))
row(tiles).save(f'{D}/evidencia_intensidad.png')

# 2) microtextura
rows = []
for case, title in [('10a_textura_piedra', 'PIEDRA'), ('10b_textura_piel', 'PIEL'), ('10c_textura_pasto', 'PASTO')]:
    ims = [(f'{title} · original', load(f'{D}/{case}_original.png')), ('Clásico (bicúbica + ajuste)', load(f'{D}/{case}_clasico.png')), ('Pipeline IA', load(f'{D}/{case}_ia.png'))]
    rf = ref_for(case, ims[0][1].shape)
    if rf is not None: ims.append(('Referencia sin ruido', rf))
    rows.append(row([label(img(crop(a, case)[0]), n, crop(a, case)[1]) for n, a in ims]))
col(rows).save(f'{D}/evidencia_microtextura.png')

# 3) foto buena: cuánto cambia a la intensidad sugerida
case = '09_perfecta'
o, r = load(f'{D}/{case}_original.png'), load(f'{D}/{case}_ia.png')
sug = LOG.get(case, {}).get('plan', {}).get('intensity', 0.57)
b = blend(o, r, sug)
# ΔE en OKLab ×100 sobre versiones reducidas a la resolución de entrada (cambio de "aspecto", no de muestreo)
def small(a): return np.asarray(Image.fromarray((a * 255 + .5).astype(np.uint8)).resize((a.shape[1] // 2, a.shape[0] // 2), Image.LANCZOS), dtype=np.float64) / 255
dE = np.linalg.norm(oklab(small(b)) - oklab(small(o)), axis=2) * 100
stats = {'intensidad_sugerida': sug, 'deltaE_medio': float(dE.mean()), 'deltaE_p95': float(np.percentile(dE, 95)), 'pct_pixeles_dE_gt_3': float((dE > 3).mean() * 100)}
c1, z = crop(o, case); c2, _ = crop(b, case); c3, _ = crop(r, case)
row([label(img(c1), 'Original (bicúbica x2)', z), label(img(c2), f'IA a intensidad sugerida ({round(sug * 100)} %)', z), label(img(c3), 'IA al 100 %', z)]).save(f'{D}/evidencia_foto_buena.png')
json.dump(stats, open(f'{D}/evidencia_foto_buena.json', 'w'), indent=1)
print(json.dumps(stats))
