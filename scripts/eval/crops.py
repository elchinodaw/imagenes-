"""Lámina de recortes al 100%: original ampliado | clásico | IA | referencia (si hay).
Uso: python3 -I scripts/eval/crops.py <dir_salida> <caso> <x> <y> <tam> [zoom] [archivo]"""
import sys, os, json
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
d, case, x, y, s = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
z = int(sys.argv[6]) if len(sys.argv) > 6 else 1
dst = sys.argv[7] if len(sys.argv) > 7 else f'{d}/{case}_crop.png'
cases = json.load(open('test/images/cases.json'))
panels = [('Original (bicúbica)', f'{d}/{case}_original.png'), ('Clásico: bicúbica + ajuste', f'{d}/{case}_clasico.png'), ('Pipeline IA', f'{d}/{case}_ia.png')]
ref = cases.get(case, {}).get('ref')
ims = []
for name, p in panels:
    ims.append((name, Image.open(p).convert('RGB')))
if ref:
    r = Image.open('test/images/' + ref).convert('RGB')
    W, H = ims[0][1].size
    if r.size != (W, H): r = r.resize((W, H), Image.LANCZOS)
    ims.append(('Referencia limpia', r))
tiles = []
for name, im in ims:
    c = im.crop((x, y, x + s, y + s))
    if z > 1: c = c.resize((s * z, s * z), Image.NEAREST)
    dr = ImageDraw.Draw(c); dr.rectangle([0, 0, c.width, 20], fill=(0, 0, 0)); dr.text((5, 3), name, fill=(255, 255, 255), font=FONT)
    tiles.append(c)
out = Image.new('RGB', (sum(t.width for t in tiles) + 6 * (len(tiles) - 1), tiles[0].height), 'white')
o = 0
for t in tiles: out.paste(t, (o, 0)); o += t.width + 6
out.save(dst)
print(dst)
