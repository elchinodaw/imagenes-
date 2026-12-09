# Avisos de terceros

FotoMejora incluye o descarga en tiempo de ejecución los siguientes componentes de terceros. Cada uno conserva su licencia original; los textos completos están en los repositorios de origen.

## Modelos

### Real-ESRGAN (realesr-general-x4v3, realesr-general-wdn-x4v3, RealESRGAN_x4plus, RealESRGAN_x2plus)
- Origen: https://github.com/xinntao/Real-ESRGAN
- Licencia: BSD 3-Clause. Copyright (c) 2021, Xintao Wang. All rights reserved.
- Cambios: convertidos de PyTorch a ONNX (fp16 y pesos fp16 con cálculo fp32), sin reentrenar. Las variantes `compact-dn0/50/100` son interpolaciones lineales de pesos (DNI) entre realesr-general-x4v3 y su versión wdn, como describe el propio proyecto.

### SCUNet (scunet_color_real_psnr)
- Origen: https://github.com/cszn/SCUNet (pesos publicados en https://github.com/cszn/KAIR)
- Licencia: Apache License 2.0. Copyright Kai Zhang y colaboradores.
- Cambios: convertido de PyTorch a ONNX (fp16 y pesos fp16 con cálculo fp32) con tamaño de tesela fijo de 256 px.

### CodeFormer
- Origen: https://github.com/sczhou/CodeFormer
- Licencia: **S-Lab License 1.0**. Copyright 2022 S-Lab. Permite la redistribución y el uso **solo con fines no comerciales**, conservando este aviso.
- Cambios: convertido de PyTorch a ONNX (fp16 y pesos fp16 con cálculo fp32), con la fidelidad `w` como entrada; la búsqueda en el codebook se expresa con argmax + gather (equivalente en inferencia). El archivo comprimido se parte en trozos de 45 MB.
- Texto completo de la licencia: `licenses/CodeFormer-S-Lab-License-1.0.txt` (también se publica junto a la web en `licenses/`).

### InvSR (modo Ultra, servicio remoto)
- Origen: https://github.com/zsyOAOA/InvSR · demo pública usada: https://huggingface.co/spaces/OAOA/InvSR
- Licencia: **S-Lab License 1.0** (solo uso no comercial). El modelo no se distribuye con esta web: se usa a través de la demo de Hugging Face, sujeta a sus términos de uso.

### YuNet (face_detection_yunet_2023mar)
- Origen: https://github.com/opencv/opencv_zoo
- Licencia: MIT. Copyright (c) 2020 Shiqi Yu.
- Sin cambios (solo comprimido).

## Bibliotecas

### ONNX Runtime Web 1.31.1
- Origen: https://github.com/microsoft/onnxruntime
- Licencia: MIT. Copyright (c) Microsoft Corporation.
- Se distribuye el runtime WebAssembly (comprimido con gzip) en `public/ort/`.

## Datos de entrenamiento

Los pesos de restauración fueron entrenados por sus autores con datasets de uso académico (por ejemplo DIV2K, Flickr2K, OutdoorSceneTraining). Las licencias de arriba cubren el código y los pesos publicados, pero no resuelven el estado legal del uso comercial de modelos entrenados con esos datos. Si vas a usar la aplicación con fines comerciales, consultá con un profesional.

## Imágenes de prueba

Las fotos de `test/images/_src/` vienen de Kodak Lossless True Color Image Suite (uso libre) y de KoalaAI/StockImages-CC0 (CC0). Las degradaciones de cada caso se generaron con `scripts/testset/make_testset.py`.
