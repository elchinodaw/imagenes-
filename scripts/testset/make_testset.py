"""Genera el set de prueba con degradaciones realistas y su referencia limpia.
Fuentes (test/images/_src): Kodak (uso libre) y KoalaAI/StockImages-CC0 (CC0).
Uso: python3 -I scripts/testset/make_testset.py"""
import io, json, os
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "test", "images", "_src")
OUT = os.path.join(ROOT, "test", "images")
rng = np.random.default_rng(42)

def rd(n): return np.asarray(Image.open(os.path.join(SRC, n)).convert("RGB")).astype(np.float32) / 255
def to_lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def to_srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
def u8(x): return Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))
def jpeg(x, q, sub=2):
    b = io.BytesIO(); u8(x).save(b, "JPEG", quality=q, subsampling=sub); return b.getvalue()
def resize(x, w, h): return np.asarray(u8(x).resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
def blur(x, s): return np.asarray(u8(x).filter(ImageFilter.GaussianBlur(s))).astype(np.float32) / 255
def gblur_arr(a, s):
    # desenfoque gaussiano de un mapa float (para correlacionar ruido como en un demosaico)
    k = np.exp(-0.5 * (np.arange(-3, 4) / s) ** 2); k /= k.sum()
    for ax in (0, 1): a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), ax, a)
    return a
def sensor_noise(x, exposure, gain, read, chroma=1.0):
    """Ruido de sensor en lineal: disparo (Poisson aprox.) + lectura, con algo de correlación espacial y croma."""
    L = to_lin(x) * exposure
    shot = rng.normal(0, 1, L.shape) * np.sqrt(np.maximum(L, 0) * gain)
    rd_ = rng.normal(0, read, L.shape)
    n = shot + rd_
    lum = n.mean(2, keepdims=True)
    n = lum + chroma * (n - lum)  # ruido cromático
    n = np.stack([gblur_arr(n[..., c], 0.6) for c in range(3)], 2) * 1.6
    return to_srgb(L + n)

cases = {}
def save(name, data_bytes_or_arr, ref, desc, ext="jpg", scale=1):
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"input.{ext}")
    if isinstance(data_bytes_or_arr, bytes): open(p, "wb").write(data_bytes_or_arr)
    else: u8(data_bytes_or_arr).save(p)
    if ref is not None: u8(ref).save(os.path.join(d, "ref.png"))
    cases[name] = {"desc": desc, "input": f"{name}/input.{ext}", "ref": f"{name}/ref.png" if ref is not None else None, "refScale": scale}

# 1. Nocturna con mucho ruido (subexpuesta + ISO alto)
x = rd("s215.jpg"); save("01_nocturna", jpeg(sensor_noise(x, 0.45, 0.004, 0.004, 1.6), 92), x, "Noche, subexpuesta, ruido ISO alto")
# 2. Desenfocada
x = rd("kodim08.png"); save("02_desenfocada", jpeg(np.clip(blur(x, 1.7) + rng.normal(0, 2/255, x.shape), 0, 1), 92), x, "Desenfoque gaussiano σ1.7")
# 3. 640 px (ampliar x2)
x = rd("s207.jpg"); save("03_640px", jpeg(resize(x, 640, 427), 88), x, "640 px, ampliar x2", scale=2)
# 4. JPEG fuerte
x = rd("kodim23.png"); save("04_jpeg_fuerte", jpeg(x, 12), x, "JPEG calidad 12")
# 5. Paisaje con cielo nublado, plano/brumoso
x = rd("kodim16.png"); flat = 0.12 + 0.72 * x + 0.04 * np.array([0.2, 0.25, 0.45])
save("05_paisaje_nublado", jpeg(np.clip(flat + rng.normal(0, 1.5/255, x.shape), 0, 1), 90), x, "Paisaje nublado, bajo contraste, bruma")
# 6. Retrato (reducido + JPEG + algo de ruido)
x = rd("kodim04.png"); h, w = x.shape[:2]
save("06_retrato", jpeg(sensor_noise(resize(x, w // 2, h // 2), 0.8, 0.0012, 0.002), 80), x, "Retrato chico con ruido y JPEG, ampliar x2", scale=2)
# 7. Texto
x = rd("s298.jpg"); h, w = x.shape[:2]
save("07_texto", jpeg(resize(x, w // 2, h // 2), 70), x, "Cartel con letras, chico y JPEG, ampliar x2", scale=2)
# 8. Foto escaneada antigua
x = rd("s539.jpg"); g = x.mean(2, keepdims=True)
sep = np.concatenate([g * 1.0, g * 0.86, g * 0.66], 2)
aged = 0.16 + 0.68 * sep + np.array([0.06, 0.04, 0.0])
grain = gblur_arr(rng.normal(0, 0.035, x.shape[:2]), 0.9)[..., None]
aged = blur(np.clip(aged + grain, 0, 1), 0.9)
dust = rng.random(x.shape[:2]) < 0.0004
aged[dust] = 0.95
save("08_escaneada", jpeg(aged, 85), x, "Escaneo antiguo: sepia, desvaída, grano, polvo, blanda")
# 9. Foto ya buena
x = rd("s30.jpg"); save("09_perfecta", jpeg(x, 95, sub=0), None, "Foto ya buena: no debe empeorar")
# 10. Microtextura (pasto, piedra, piel) con ruido moderado
for nm, src in (("10a_textura_piedra", "kodim13.png"), ("10b_textura_piel", "s351.jpg"), ("10c_textura_pasto", "s30.jpg")):
    x = rd(src); save(nm, jpeg(sensor_noise(x, 0.9, 0.0015, 0.0025, 1.3), 92), x, "Microtextura con ruido moderado")
json.dump(cases, open(os.path.join(OUT, "cases.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(cases, indent=1, ensure_ascii=False)[:400])
