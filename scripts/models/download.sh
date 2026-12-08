#!/usr/bin/env bash
# Descarga los pesos originales a .cache/weights (directorio aislado, datos no confiables).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .cache/weights
python3 - <<'PY'
import json, os, subprocess
src = json.load(open('scripts/models/sources.json'))
for name, info in src.items():
    dst = f'.cache/weights/{name}'
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print('ok  ', name); continue
    print('get ', name)
    subprocess.check_call(['curl', '-fsSL', '--retry', '4', '-o', dst + '.part', info['url']])
    os.replace(dst + '.part', dst)
PY
# Código fuente de CodeFormer (solo se usan las definiciones de arquitectura para convertir a ONNX)
if [ ! -d .cache/src/CodeFormer ]; then
  mkdir -p .cache/src
  (cd / && git clone --depth 1 https://github.com/sczhou/CodeFormer "$OLDPWD/.cache/src/CodeFormer")
fi
