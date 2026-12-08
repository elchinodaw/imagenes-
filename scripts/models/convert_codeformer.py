"""Convierte CodeFormer (restauración de caras, licencia S-Lab 1.0, solo uso no comercial) a ONNX.

Uso (desde la raíz del proyecto, después de `npm run models:download`):
    python3 -I scripts/models/convert_codeformer.py

Necesita el código fuente de CodeFormer en .cache/src/CodeFormer (lo baja download.sh) y los pesos en
.cache/weights/codeformer.pth. Solo se importan las dos definiciones de arquitectura del repo.

Entradas del ONNX:  input [1,3,512,512] RGB en [-1,1] (cara alineada a la plantilla FFHQ 512)
                    w     [1] fidelidad 0..1 (0 = más nítido/inventado, 1 = más fiel a la foto)
Salida:             output [1,3,512,512] en [-1,1]

Cambios respecto del original, equivalentes en inferencia:
  - el `if w > 0` de Python se reemplaza por aplicar siempre la fusión multiplicada por w (con w=0 es lo mismo);
  - softmax + topk(1) se reemplaza por argmax de los logits (mismo índice);
  - la búsqueda en el codebook con one-hot + matmul se reemplaza por Gather.
"""
import json, os, sys, types

import numpy as np
import onnx
import torch
from torch import nn
from onnx import helper, numpy_helper, TensorProto

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, ".cache", "src", "CodeFormer")
W = os.path.join(ROOT, ".cache", "weights", "codeformer.pth")
OUT = os.path.join(ROOT, "public", "models")


def gzip_file(path):
    import gzip, shutil
    with open(path, "rb") as f, open(path + ".gz", "wb") as raw, \
            gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as g:
        shutil.copyfileobj(f, g)
    os.remove(path)
    return os.path.getsize(path + ".gz")


PART = 45_000_000  # GitHub rechaza archivos de más de 100 MB y avisa desde 50 MB


def split_file(path, part=PART):
    """Parte el .gz en trozos <path>.part0, .part1... (el navegador los baja y los une). Devuelve la cantidad."""
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(part)
            if not b:
                break
            with open(f"{path}.part{n}", "wb") as o:
                o.write(b)
            n += 1
    os.remove(path)
    return n


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_arch():
    """Carga codeformer_arch.py y vqgan_arch.py con un basicsr mínimo (sin ejecutar el resto del repo)."""
    reg = types.SimpleNamespace(register=lambda *a, **k: (lambda c: c))
    utils = types.ModuleType("basicsr.utils")
    utils.get_root_logger = lambda *a, **k: types.SimpleNamespace(info=print, warning=print)
    rmod = types.ModuleType("basicsr.utils.registry")
    rmod.ARCH_REGISTRY = reg
    pkg = types.ModuleType("basicsr")
    archs = types.ModuleType("basicsr.archs")
    pkg.__path__, archs.__path__ = [], []
    sys.modules.update({"basicsr": pkg, "basicsr.utils": utils, "basicsr.utils.registry": rmod, "basicsr.archs": archs})
    mods = {}
    for name in ("vqgan_arch", "codeformer_arch"):
        path = os.path.join(SRC, "basicsr", "archs", name + ".py")
        m = types.ModuleType("basicsr.archs." + name)
        m.__file__ = path
        sys.modules[m.__name__] = m
        exec(compile(open(path).read(), path, "exec"), m.__dict__)
        mods[name] = m
    return mods["codeformer_arch"].CodeFormer


class Export(nn.Module):
    def __init__(self, cf):
        super().__init__()
        self.cf = cf

    def forward(self, x, w):
        cf = self.cf
        enc = {}
        enc_at = {cf.fuse_encoder_block[s]: s for s in cf.connect_list}
        for i, block in enumerate(cf.encoder.blocks):
            x = block(x)
            if i in enc_at:
                enc[enc_at[i]] = x
        lq = x
        pos = cf.position_emb.unsqueeze(1)
        q = cf.feat_emb(lq.flatten(2).permute(2, 0, 1))
        for layer in cf.ft_layers:
            q = layer(q, query_pos=pos)
        logits = cf.idx_pred_layer(q).permute(1, 0, 2)  # 1,256,1024
        idx = torch.argmax(logits, dim=2).reshape(-1)
        feat = torch.index_select(cf.quantize.embedding.weight, 0, idx)  # 256,256
        x = feat.reshape(1, 16, 16, 256).permute(0, 3, 1, 2)
        gen_at = {cf.fuse_generator_block[s]: s for s in cf.connect_list}
        wv = w.reshape(1, 1, 1, 1)
        for i, block in enumerate(cf.generator.blocks):
            x = block(x)
            if i in gen_at:
                s = gen_at[i]
                fb = cf.fuse_convs_dict[s]
                e = fb.encode_enc(torch.cat([enc[s], x], dim=1))
                x = x + wv * (x * fb.scale(e) + fb.shift(e))
        return x


def cast_io_fp16(src, dst):
    """fp16 completo con entradas/salidas fp32 (ver convert.to_fp16), para un grafo con varias entradas."""
    m = onnx.load(src)
    g = m.graph
    F, H = TensorProto.FLOAT, TensorProto.FLOAT16
    keep32 = set()
    for n in g.node:
        if n.op_type == "Resize":
            keep32.update(n.input[1:])
    for init in g.initializer:
        if init.data_type == F and init.name not in keep32:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    for n in g.node:
        if n.op_type in ("Constant", "ConstantOfShape") and n.output[0] not in keep32:
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == F:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float16), a.t.name))
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == F:
                    a.i = H
    ren = {i.name: i.name + "__h" for i in g.input}
    ren.update({o.name: o.name + "__h" for o in g.output})
    for n in g.node:
        for i, x in enumerate(n.input):
            if x in ren:
                n.input[i] = ren[x]
        for i, x in enumerate(n.output):
            if x in ren:
                n.output[i] = ren[x]
    nodes = list(g.node)
    pre = [helper.make_node("Cast", [i.name], [i.name + "__h"], to=H, name=i.name + "_in_cast") for i in g.input]
    post = [helper.make_node("Cast", [o.name + "__h"], [o.name], to=F, name=o.name + "_out_cast") for o in g.output]
    body = nodes
    del g.node[:]
    g.node.extend(pre + body + post)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def to_w16(src, dst):
    m = onnx.load(src)
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 16:
            h = numpy_helper.from_array(arr.astype(np.float16), init.name + "__f16")
            new_inits.append(h)
            casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def main():
    CodeFormer = load_arch()
    cf = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"])
    sd = torch.load(W, map_location="cpu", weights_only=True)
    cf.load_state_dict(sd.get("params_ema", sd))
    cf.eval()
    model = Export(cf).eval()
    torch.manual_seed(0)
    x = torch.rand(1, 3, 512, 512) * 2 - 1
    raw = os.path.join(OUT, ".codeformer.fp32.onnx")
    with torch.no_grad():
        for w in (0.0, 0.5, 1.0):
            a = model(x, torch.tensor([w]))
            b = cf(x, w=w)[0]
            print(f"export wrapper vs original (w={w}): max|err| = {float((a - b).abs().max()):.2e}")
        torch.onnx.export(model, (x, torch.tensor([0.5])), raw, input_names=["input", "w"], output_names=["output"],
                          opset_version=17, dynamo=False)
    import onnxruntime as ort
    files = {}
    for kind, fn in (("fp16", cast_io_fp16), ("w16", to_w16)):
        p = os.path.join(OUT, f"codeformer.{kind}.onnx")
        fn(raw, p)
        s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = model(x, torch.tensor([0.5])).numpy()
        y = s.run(None, {"input": x.numpy(), "w": np.array([0.5], np.float32)})[0]
        print(f"   {kind}: {os.path.getsize(p)/1e6:.1f} MB  max|err| = {np.abs(y-ref).max():.4f}  mean|err| = {np.abs(y-ref).mean():.5f}")
        raw_bytes, digest = os.path.getsize(p), sha(p)
        gz = gzip_file(p)
        files[kind] = {"file": f"codeformer.{kind}.onnx.gz", "bytes": gz, "rawBytes": raw_bytes, "sha256": digest,
                       "parts": split_file(p + ".gz")}
    os.remove(raw)
    mpath = os.path.join(OUT, "manifest.json")
    man = json.load(open(mpath))
    man["models"]["codeformer"] = {"scale": 1, "dynamic": False, "fixedTile": 512, "multiple": 512, "files": files,
                                   "license": "S-Lab License 1.0 (no comercial)", "source": "https://github.com/sczhou/CodeFormer"}
    json.dump(man, open(mpath, "w"), indent=1)
    print("ok", files)


if __name__ == "__main__":
    main()
