# FotoMejora

Mejora fotos **dentro del navegador**, sin subirlas a ningún servidor. Usa modelos de IA para quitar ruido y artefactos JPEG, ampliar la resolución y recuperar nitidez, y después aplica ajustes clásicos de tono y color. El objetivo es un resultado **natural**: sin aspecto plástico, sin halos, sin inventar contenido y sin cambiar la composición.

- Todo corre en tu equipo: WebGPU si está disponible y, si no, WebAssembly con varios hilos. La única excepción es el **modo Ultra**, opcional y apagado por defecto, que sí sube la foto (ver abajo).
- Antes de bajar un modelo se muestra su tamaño. Los modelos quedan guardados en el navegador para las próximas veces.
- La interfaz está en español y es accesible: teclado, lector de pantalla, contraste AA y tema claro u oscuro.

## Uso

1. Arrastrá una foto, pegala con Ctrl+V o elegila con el botón. Si elegís varias, se activa el **modo lote**.
2. Leé el **diagnóstico**, que explica en palabras qué le pasa a la foto (ruido, compresión, desenfoque, poca resolución, exposición, dominante de color, caras).
3. Elegí un estilo (**Natural**, **Equilibrado** o **Máximo**), la escala y, si querés, los ajustes finos.
4. Tocá **Mejorar**. Vas a ver el progreso, el tiempo estimado y un botón para cancelar.
5. Compará con el original en **cortina**, **lado a lado** o **alternando**. El zoom y el desplazamiento están sincronizados, y hay una vista al 100 %.
6. Ajustá la **intensidad**, que mezcla con el original. Arranca en un valor sugerido según el diagnóstico.
7. Guardá en **JPEG** (calidad 95 a 100), **PNG** o **WebP**. Podés conservar los datos EXIF; la ubicación GPS se quita por defecto.

### Mandar por WhatsApp

WhatsApp achica las fotos que se mandan como *foto* (unos 1600 px; con la opción **HD**, hasta ~4096 px y ~11 MP) y las vuelve a comprimir. Una foto de 20 MP no entra en eso: hay que mandarla como documento, y si después se la copia y pega como foto, WhatsApp la reduce de nuevo. El botón **Descargar para WhatsApp** guarda un JPEG de hasta 4096 px y 11 MP (pocos MB): mandado como foto con la opción HD llega casi sin pérdida.

### Atajos en el comparador

| Tecla | Acción |
|---|---|
| Flechas | Desplazar |
| `+` / `-` | Zoom |
| `0` | Ajustar a la ventana |
| `1` | Ver al 100 % |
| `[` / `]` | Mover la cortina |
| Espacio u `O` (mantener) | Ver el original |
| Doble clic o doble toque | Alternar entre 100 % y ajustar |

## Instalación y desarrollo

Se necesita Node 20 o más nuevo.

```bash
npm install          # también copia el runtime de ONNX Runtime Web a public/ort (comprimido)
npm run dev          # servidor de desarrollo en http://localhost:5173
npm run build        # verifica los tipos y genera dist/
npm run preview      # sirve dist/ en http://localhost:4173
npm test             # pruebas unitarias (Vitest)
```

Los modelos ya convertidos están en `public/models/` (unos 545 MB entre todas las variantes; cada usuario baja solo los que necesita). CodeFormer está partido en trozos de 45 MB porque GitHub no acepta archivos de más de 100 MB.

### Publicar en un servidor

`dist/` es un sitio estático. Para usar **varios hilos** en WebAssembly, el navegador exige aislamiento entre orígenes, así que el servidor tiene que mandar estas cabeceras:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Si faltan, la app funciona igual, pero con un solo hilo en el modo procesador (WebGPU no se ve afectado).

- **Netlify**: ya incluido en `public/_headers`. (Cloudflare Pages lee el mismo archivo, pero no acepta archivos de más de 25 MB y tres modelos pesan unos 31–33 MB.)
- **Vercel**: `headers` en `vercel.json`.
- **nginx**: `add_header` con las dos cabeceras.
- **GitHub Pages** no permite cabeceras propias, así que ahí queda con un hilo.

Los archivos `.onnx.gz` y `.wasm.gz` se sirven tal cual y se descomprimen en el navegador. No hace falta configurar compresión.

## Cómo funciona

```
cargar (EXIF, orientación) → diagnóstico → motas de polvo → quitar ruido/JPEG (IA)
  → caras con IA (CodeFormer, opcional) → ampliar por teselas (IA) → pegar caras → tono y color clásicos
  → nitidez con máscara + grano fino → intensidad (mezcla con el original)
```

- **Diagnóstico** (`src/core/diagnose.ts`): estima ruido de luminancia y color, calidad JPEG (tablas de cuantización), nitidez, exposición, dominante de color y caras (YuNet). Con eso se arma un **plan** (`src/core/plan.ts`) que decide qué pasos aplicar y con qué fuerza.
- **Motas de polvo** (`src/core/specks.ts`): detecta manchitas chicas y compactas sobre zonas lisas y las rellena con el entorno. Solo actúa si hay muchas (densidad típica de un escaneo con polvo). No toca estrellas, brillos sobre fondo oscuro, texturas ni caras.
- **Ruido y JPEG**: SCUNet con WebGPU (y también sin WebGPU en fotos chicas, de hasta 0,6 MP). En el resto de los casos se usa realesr-general (x4 → reducción), con fuerza interpolada entre las variantes con y sin denoise (DNI). La fuerza depende del ruido medido, y la microtextura del original se reinyecta donde no hay ruido.
- **Ampliación**: realesr-general-x4v3 (rápido) o Real-ESRGAN x4plus/x2plus (preset Máximo con WebGPU). Se procesa por teselas con solapamiento y mezcla suave, y el detalle del modelo se mezcla al 75 % para no inventar.
- **Caras** (`src/core/facerestore.ts`): con los 5 puntos de YuNet (ojos, nariz, comisuras) cada cara se alinea a 512×512 y se pasa por **CodeFormer**, que redibuja rasgos borrosos. Del resultado se usa solo la luminancia (el detalle): el color sale del original, así no inventa labios pintados ni cambia la luz de la escena. Se pega en la salida solo dentro de un óvalo ajustado a la cara, con borde suave. La **fidelidad** (0–100 %) elige entre más nítido o más parecido a la foto. Se puede desactivar; en modo liviano no se usa.
- **Modo Ultra** (`src/ml/cloud.ts`, opcional): la foto, reducida a ~1,2 MP y en PNG, se manda desde el navegador del visitante a la demo pública de **InvSR** en Hugging Face (`oaoa-invsr.hf.space`, ZeroGPU), que la amplía x4 con un modelo de difusión de un paso que **genera detalle nuevo** (pelo, telas, fondo). No hay servidor propio: se usa la API REST de Gradio (subir → `call/predict` → SSE → bajar el PNG) y cada visitante gasta su propio cupo gratis de GPU, que alcanza para pocas fotos por día; con un token de lectura de Hugging Face (opcional, se guarda solo en ese navegador) el cupo es mayor. Al volver, las caras se reemplazan por las de CodeFormer hechas localmente (InvSR cambia rasgos) y los colores de baja frecuencia se anclan al original. Si se acaba el cupo o la demo está apagada, se muestra un mensaje claro y se puede procesar sin Ultra.
- **Clásico**: niveles y curva suave, balance de blancos moderado (respeta dominantes legítimas como el sepia), saturación con protección de tonos de piel, nitidez con máscara de bordes (sin halos) y grano fino opcional.
- **Intensidad**: la mezcla final se hace en luz lineal. Con 0 % el resultado es idéntico al original.

Toda la IA corre en un **Web Worker** (`src/worker/enhance.worker.ts`), que también codifica la exportación, así la interfaz no se traba. El visor (`src/app/viewer.ts`) usa WebGL2, con Canvas 2D como alternativa.

### Límites de tamaño

| | Normal | Liviano (móviles) |
|---|---|---|
| Foto de entrada | hasta 50 MP | hasta 16 MP |
| Ampliación x4 | si la entrada tiene hasta ~2 MP | igual |
| Salida | hasta ~36 MP | hasta 12 MP |

El modo liviano se activa solo en móviles y se puede cambiar en *Opciones avanzadas*.

## Modelos y licencias

| Modelo | Uso en la app | Descarga (comprimido) | Licencia | Origen |
|---|---|---|---|---|
| realesr-general-x4v3 + wdn-x4v3 | Ampliación rápida y ruido sin WebGPU | 2,3 MB por variante de fuerza | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| Real-ESRGAN x4plus | Ampliación x4 de alta calidad (Máximo + WebGPU) | 31 MB | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| Real-ESRGAN x2plus | Ampliación x2 de alta calidad (Máximo + WebGPU) | 31 MB | BSD-3-Clause | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| SCUNet (color, real, PSNR) | Ruido y artefactos JPEG (WebGPU) | 33 MB | Apache-2.0 | [cszn/SCUNet](https://github.com/cszn/SCUNet) |
| InvSR (en la nube, no se descarga) | Modo Ultra: ampliación generativa x4 | — (corre en Hugging Face) | **S-Lab 1.0: solo uso no comercial** | [zsyOAOA/InvSR](https://github.com/zsyOAOA/InvSR) · demo [OAOA/InvSR](https://huggingface.co/spaces/OAOA/InvSR) |
| CodeFormer | Restauración de caras (opcional) | 174 MB, en 4 partes | **S-Lab 1.0: solo uso no comercial** | [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer) |
| YuNet 2023mar | Detección de caras (para alinearlas y protegerlas) | 0,2 MB | MIT | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) |
| ONNX Runtime Web 1.31 | Motor de inferencia | 7,1 MB (WebGPU) o 3,8 MB (WASM) | MIT | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |

Cada modelo tiene dos variantes del mismo tamaño: `fp16` (cálculo en fp16 para GPUs con `shader-f16`) y `w16` (pesos en fp16 y cálculo en fp32, para WASM y el resto de las GPUs). La app baja solo la que corresponde.

**Modelos descartados y por qué** (detalle en `docs/etapa1/INVESTIGACION.md`):

- **GFPGAN**: incluye componentes con licencia no comercial de NVIDIA, y da caras más "plásticas" que CodeFormer.
- **RestoreFormer++**: pesos entrenados con FFHQ, un dataset no comercial.
- **SwinIR**: el doble de lento que x4plus sin mejor calidad.
- **HAT** y **Restormer**: demasiado pesados para el navegador.
- **FBCNN**: 8 veces más pesado que SCUNet para una mejora mínima.
- **NAFNet**: SCUNet ya cubre ruido y JPEG con menos peso.
- **SPAN**: no hay pesos "real-world" con licencia permisiva.

**Nota legal:** los pesos de restauración se entrenaron con datasets académicos (DIV2K, Flickr2K, etc.). Se distribuyen con la licencia indicada por sus autores, pero el estado legal de pesos entrenados con datos de uso no comercial no está resuelto. Si vas a usar la app comercialmente, revisalo. Ver `THIRD_PARTY_NOTICES.md`.

### Regenerar los modelos

```bash
npm run models:download   # baja los pesos originales a .cache/weights (URLs en scripts/models/sources.json)
pip install -r scripts/models/requirements.txt
npm run models:convert    # PyTorch → ONNX fp16/w16, comprimido, con sha256 en public/models/manifest.json
```

## Pruebas y evaluación

- `npm test`: pruebas unitarias del pipeline, los filtros, EXIF (limpieza de GPS y orientación, inyección en JPEG/PNG/WebP), el codificador PNG, el ZIP y las motas.
- `npx tsx scripts/dev/run-case.ts [caso]`: procesa el set de prueba (`test/images/`) en Node y guarda IA, clásico y original en `test/out/node`.
- `python3 scripts/eval/metrics.py test/out/node`: PSNR, SSIM y LPIPS contra las referencias.
- `node scripts/eval/run_eval.mjs --url http://localhost:4173`: corre el pipeline en Chromium con WebGPU y WASM y mide los tiempos.
- `node scripts/eval/ui_e2e.mjs --base http://localhost:4173`: prueba de punta a punta de la interfaz con Playwright, sobre `npm run preview`. Cubre carga, diagnóstico, diálogo de descarga, proceso, comparador, intensidad, exportaciones con y sin EXIF, lote con ZIP, tema oscuro, móvil, accesibilidad (axe) y que no haya pedidos externos.

Los resultados y la evidencia visual de cada etapa están en `docs/`.

## Limitaciones conocidas

- **Navegadores**: se probó a fondo solo en Chromium (Chrome/Edge). En Firefox y Safari la app debería usar el camino WASM (o WebGPU en Safari 18+ y Firefox 141+ en Windows), pero no se pudo probar en este entorno.
- **Velocidad**: sin WebGPU, una foto de 12 MP puede tardar minutos en un equipo modesto. Sin WebGPU, SCUNet solo se usa en fotos chicas y x4plus no se usa.
- **Los tiempos de GPU se midieron con un emulador por software**, no con una GPU real. En una GPU real debería ser mucho más rápido.
- **Caras**: CodeFormer *inventa* rasgos a partir de lo poco que hay. Con caras muy borrosas, de perfil o tapadas el resultado puede no parecerse a la persona; para eso está el control de fidelidad, o se puede desactivar. Caras de menos de 24 px no se tocan.
- **Modo Ultra**: depende de una demo pública de terceros en Hugging Face; puede estar apagada, saturada o cambiar su API sin aviso. El cupo gratis por visitante es chico (en una prueba se agotó tras una foto). La foto sale del equipo: la página lo avisa al activar el modo. Fotos de más de ~1,2 MP se reducen antes de subirlas, así que la salida queda en ~20 MP como máximo. Para no depender de esa demo se puede duplicar el Space en una cuenta propia y cambiar `CLOUD_SPACE` en `src/ml/cloud.ts`.
- **Uso comercial**: CodeFormer tiene licencia S-Lab 1.0, que solo permite uso **no comercial**. Si la web se usa para ganar dinero, hay que desactivarlo o sacarlo (borrar `codeformer` de `public/models/manifest.json`). Lo mismo vale para InvSR (modo Ultra).
- **Texturas aleatorias con ruido** (pasto, piedra): la IA mejora poco frente al ajuste clásico.
- **Escaneos**: se quitan motas de polvo chicas, pero no rayas largas, roturas ni manchas grandes.
- **HEIC/HEIF**: solo si el navegador los decodifica (Safari). En otros navegadores hay que convertirlos antes.
- **Memoria**: fotos muy grandes en móviles pueden quedarse sin memoria. Por eso existe el modo liviano y se reduce la entrada.
- **Perfiles de color**: se trabaja en sRGB. El navegador convierte a sRGB al decodificar las fotos con perfil (Display P3, Adobe RGB), y se exporta en sRGB, así que se pierde la gama amplia.
- **Fotos de prueba**: el set usa fotos Kodak y CC0 con degradaciones sintéticas. No se ajustó con fotos propias del usuario.

## Licencia

El código de este proyecto se publica bajo licencia ISC (ver `package.json`). Los modelos y bibliotecas de terceros mantienen sus licencias (ver `THIRD_PARTY_NOTICES.md`).
