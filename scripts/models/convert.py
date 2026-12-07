"""Convierte los pesos originales (PyTorch) a ONNX listos para ONNX Runtime Web.

Uso (desde la raíz del proyecto):
    python3 -I scripts/models/convert.py

Genera en public/models/:
  <id>.fp16.onnx  pesos y cómputo en fp16 (WebGPU con 'shader-f16')
  <id>.w16.onnx   pesos almacenados en fp16, cómputo en fp32 (WASM y WebGPU sin fp16).
                  Pesa lo mismo que fp16; ORT pliega los Cast al crear la sesión.
  manifest.json   tamaños, sha256, licencias y requisitos de tesela de cada modelo.
"""
import hashlib, json, os, sys, warnings

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W = os.path.join(ROOT, ".cache", "weights")
OUT = os.path.join(ROOT, "public", "models")
os.makedirs(OUT, exist_ok=True)
SRC = json.load(open(os.path.join(ROOT, "scripts", "models", "sources.json")))

import spandrel  # noqa: E402


def load(name):
    return spandrel.ModelLoader().load_from_file(os.path.join(W, name))


def dni(a_name, b_name, alpha):
    """Interpolación de redes (DNI): alpha*A + (1-alpha)*B. Real-ESRGAN usa esto para el 'denoise strength'."""
    a, b = load(a_name), load(b_name)
    sa, sb = a.model.state_dict(), b.model.state_dict()
    a.model.load_state_dict({k: alpha * sa[k] + (1 - alpha) * sb[k] for k in sa})
    return a


def export(desc, path, tile, dynamic):
    m = desc.model.eval().float()
    x = torch.rand(1, 3, tile, tile)
    axes = {"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}} if dynamic else None
    torch.onnx.export(m, x, path, input_names=["input"], output_names=["output"],
                      opset_version=17, dynamic_axes=axes, dynamo=False)
    try:
        import onnxslim
        onnx.save(onnxslim.slim(onnx.load(path)), path)
    except Exception as e:  # onnxslim es opcional
        print("  (onnxslim omitido:", e, ")")
    return m, x


def replace_prelu(path):
    """PRelu no está en el backend WebGPU de ORT (caería a CPU por nodo).
    Equivalencia exacta: PRelu(x) = Relu(x) - a * Relu(-x)."""
    m = onnx.load(path)
    g = m.graph
    out = []
    for n in g.node:
        if n.op_type != "PRelu":
            out.append(n); continue
        x, a = n.input
        y = n.output[0]
        b = n.name or y
        out += [
            helper.make_node("Relu", [x], [b + "_pos"], name=b + "_relu_pos"),
            helper.make_node("Neg", [x], [b + "_negx"], name=b + "_neg"),
            helper.make_node("Relu", [b + "_negx"], [b + "_negpart"], name=b + "_relu_neg"),
            helper.make_node("Mul", [a, b + "_negpart"], [b + "_scaled"], name=b + "_mul"),
            helper.make_node("Sub", [b + "_pos", b + "_scaled"], [y], name=b + "_sub"),
        ]
    del g.node[:]
    g.node.extend(out)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def gzip_file(path):
    import gzip, shutil
    with open(path, "rb") as f, open(path + ".gz", "wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as g:
        shutil.copyfileobj(f, g)
    os.remove(path)
    return os.path.getsize(path + ".gz")


def to_fp16(src, dst):
    """Conversión fp16 propia: los tensores de datos pasan a fp16; los parámetros de control
    (scales/roi de Resize, etc.) se quedan en fp32. La entrada y la salida siguen en fp32."""
    m = onnx.load(src)
    g = m.graph
    keep32 = set()  # nombres que deben seguir en fp32
    for n in g.node:
        if n.op_type == "Resize":
            keep32.update(n.input[1:])
    F, H = TensorProto.FLOAT, TensorProto.FLOAT16
    for init in g.initializer:
        if init.data_type == F and init.name not in keep32:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
    for n in g.node:
        if n.op_type == "Constant" and n.output[0] not in keep32:
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == F:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16), a.t.name))
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == F:
                    a.i = H
        if n.op_type in ("ConstantOfShape",):
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == F:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16), a.t.name))
    # IO: entrada fp32 -> Cast fp16; salida fp16 -> Cast fp32
    inp, out = g.input[0].name, g.output[0].name
    for n in g.node:
        for i, x in enumerate(n.input):
            if x == inp:
                n.input[i] = inp + "__h"
        for i, x in enumerate(n.output):
            if x == out:
                n.output[i] = out + "__h"
    nodes = list(g.node)
    del g.node[:]
    g.node.extend([helper.make_node("Cast", [inp], [inp + "__h"], to=H, name="in_cast")] + nodes +
                  [helper.make_node("Cast", [out + "__h"], [out], to=F, name="out_cast")])
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def to_w16(src, dst):
    """Pesos fp16 + Cast->fp32: misma descarga que fp16, cómputo exacto en fp32."""
    m = onnx.load(src)
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 16:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT,
                                          name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def check(path, torch_model, x, fp16=False):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    y = s.run(None, {"input": x.numpy()})[0]
    with torch.no_grad():
        r = torch_model(x)
        r = r[0] if isinstance(r, tuple) else r
    return float(np.abs(y - r.numpy()).max())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


MODELS = [
    # id, constructor, scale, tile de exportación, dinámico, multiplo requerido, licencia, fuente
    ("compact-dn100", lambda: load("realesr-general-x4v3.pth"), 4, 64, True, 1, "realesr-general-x4v3.pth"),
    ("compact-dn50", lambda: dni("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth", 0.5), 4, 64, True, 1, "realesr-general-x4v3.pth"),
    ("compact-dn0", lambda: load("realesr-general-wdn-x4v3.pth"), 4, 64, True, 1, "realesr-general-wdn-x4v3.pth"),
    ("esrgan-x4plus", lambda: load("RealESRGAN_x4plus.pth"), 4, 64, True, 1, "RealESRGAN_x4plus.pth"),
    ("esrgan-x2plus", lambda: load("RealESRGAN_x2plus.pth"), 2, 64, True, 2, "RealESRGAN_x2plus.pth"),
    ("scunet-real", lambda: load("scunet_color_real_psnr.pth"), 1, 256, False, 256, "scunet_color_real_psnr.pth"),
]

manifest = {"version": 1, "models": {}}
only = set(sys.argv[1:])
for mid, ctor, scale, tile, dynamic, mult, srcname in MODELS:
    if only and mid not in only:
        continue
    print("==", mid)
    raw = os.path.join(OUT, f".{mid}.fp32.onnx")
    m, x = export(ctor(), raw, tile, dynamic)
    replace_prelu(raw)
    files = {}
    for kind, fn in (("fp16", to_fp16), ("w16", to_w16)):
        p = os.path.join(OUT, f"{mid}.{kind}.onnx")
        fn(raw, p)
        err = check(p, m, x)
        print(f"   {kind}: {os.path.getsize(p)/1e6:.1f} MB  max|err| vs torch = {err:.4f}")
        raw_bytes, digest = os.path.getsize(p), sha(p)
        files[kind] = {"file": f"{mid}.{kind}.onnx.gz", "bytes": gzip_file(p), "rawBytes": raw_bytes, "sha256": digest}
    os.remove(raw)
    manifest["models"][mid] = {
        "scale": scale, "dynamic": dynamic, "fixedTile": None if dynamic else tile, "multiple": mult,
        "files": files, "license": SRC[srcname]["license"], "source": SRC[srcname]["repo"],
    }

# YuNet ya viene en ONNX (fp32, 0,23 MB)
yn = os.path.join(W, "face_detection_yunet_2023mar.onnx")
if os.path.exists(yn) and (not only or "yunet" in only):
    dst = os.path.join(OUT, "yunet.onnx")
    with open(yn, "rb") as f, open(dst, "wb") as g:
        g.write(f.read())
    m = onnx.load(dst)
    print("== yunet inputs:", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
    print("   outputs:", [o.name for o in m.graph.output])
    rb, dg = os.path.getsize(dst), sha(dst)
    fi = {"file": "yunet.onnx.gz", "bytes": gzip_file(dst), "rawBytes": rb, "sha256": dg}
    manifest["models"]["yunet"] = {"scale": 1, "dynamic": True, "fixedTile": None, "multiple": 32,
                                   "files": {"fp16": fi, "w16": fi}, "license": "MIT",
                                   "source": SRC["face_detection_yunet_2023mar.onnx"]["repo"]}

mp = os.path.join(OUT, "manifest.json")
if only and os.path.exists(mp):
    old = json.load(open(mp))
    old["models"].update(manifest["models"])
    manifest = old
json.dump(manifest, open(mp, "w"), indent=1)
print("manifest:", mp)
