"""Verifica los archivos exportados por la prueba de la interfaz.
Uso: python3 -I scripts/eval/check_exports.py test/out/ui/descargas
Comprueba formato, tamaño, EXIF (marca, orientación=1, sin GPS), calidad JPEG estimada y el ZIP del lote."""
import sys, os, json, zipfile, io
from PIL import Image

d = sys.argv[1]
STD = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
       18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
res, ok = {}, True

def info(im):
    ex = im.getexif()
    gps = ex.get_ifd(0x8825) if 0x8825 in ex else {}
    r = {'formato': im.format, 'tamaño': f'{im.width}x{im.height}', 'modo': im.mode, 'marca': ex.get(0x010f), 'modelo': ex.get(0x0110),
         'fecha': ex.get(0x0132), 'orientacion': ex.get(0x0112), 'gps': bool(gps)}
    if im.format == 'JPEG' and getattr(im, 'quantization', None):
        q0 = im.quantization[0]
        s = sum(q0) * 100 / sum(STD)
        r['calidad_jpeg'] = round((200 - s) / 2 if s <= 100 else 5000 / s)
    if im.format == 'PNG':
        r['srgb'] = 'srgb' in im.info
    return r

for f in sorted(os.listdir(d)):
    p = os.path.join(d, f)
    if f.endswith('.zip'):
        z = zipfile.ZipFile(p)
        bad = z.testzip()
        names = z.namelist()
        res[f] = {'archivos': names, 'integridad': 'ok' if bad is None else f'dañado: {bad}', 'imagenes': [info(Image.open(io.BytesIO(z.read(n)))) for n in names]}
        ok &= bad is None
        continue
    im = Image.open(p)
    im.load()
    r = info(im)
    res[f] = r
    want_exif = not f.startswith('sinexif_')
    good = r['tamaño'] == '1024x1536' and (r['marca'] == 'Canon' and r['orientacion'] == 1 and not r['gps'] if want_exif else r['marca'] is None)
    if r['formato'] == 'JPEG':
        good &= r.get('calidad_jpeg', 0) >= 95
    r['ok'] = bool(good)
    ok &= good

print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(os.path.join(d, '..', 'exports.json'), 'w'), ensure_ascii=False, indent=1)
print('TODO OK' if ok else 'HAY PROBLEMAS')
sys.exit(0 if ok else 1)
