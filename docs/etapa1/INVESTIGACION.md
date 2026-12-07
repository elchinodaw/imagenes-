# Etapa 1 — Investigación y selección de modelos (7-dic-2026)

## Cómo se midió
- Pesos oficiales descargados de los repos de cada autor (GitHub Releases); licencias leídas del archivo LICENSE de cada repo.
- Exportados a ONNX (opset 17) con PyTorch 2.15 + spandrel 0.4.2. Todos exportan sin operadores personalizados.
- Velocidad: ONNX Runtime 1.32 en CPU nativa de 4 hilos (no es navegador). En el navegador, WASM suele ser entre 1,5 y 3 veces más lento; WebGPU suele ser entre 10 y 50 veces más rápido según la GPU. Los tiempos con WebGPU **se medirán en la etapa 2**.
- Calidad: 4 imágenes de referencia de scikit-image, degradadas artificialmente. Métricas PSNR↑ / SSIM↑ / LPIPS↓ (LPIPS ≈ diferencia percibida).
  - A) SR x4: reducción bicúbica ÷4 + ruido σ6 + JPEG q60.
  - B) Ruido: σ20 + JPEG q50 a la misma resolución.
  - C) JPEG q15.

## Resultados medidos

### A) Super-resolución x4
| Modelo | PSNR | SSIM | LPIPS |
|---|---|---|---|
| bicúbica (base) | 25.23 | 0.685 | 0.567 |
| Real-ESRGAN general-x4v3 (compact) | 24.58 | 0.711 | 0.326 |
| Real-ESRGAN general-wdn-x4v3 | 24.88 | 0.666 | 0.308 |
| RealESRGAN_x4plus (RRDB) | 24.41 | 0.694 | **0.239** |
| SwinIR-M real x4 GAN | 24.16 | 0.680 | **0.238** |
| SwinIR-M real x4 PSNR | **25.96** | **0.743** | 0.365 |
| SCUNet → compact | 24.28 | 0.709 | 0.348 |

### B) Ruido + JPEG
| Método | PSNR | SSIM | LPIPS |
|---|---|---|---|
| entrada | 26.14 | 0.611 | 0.403 |
| NL-means clásico | 29.42 | 0.818 | 0.161 |
| **SCUNet real PSNR** | **31.88** | **0.906** | **0.071** |
| FBCNN | 28.38 | 0.710 | 0.283 |
| compact x4 → reducir ÷4 | 29.04 | 0.848 | 0.118 |

### C) JPEG q15
| Método | PSNR | SSIM | LPIPS |
|---|---|---|---|
| entrada | 27.80 | 0.804 | 0.176 |
| SCUNet | 30.01 | 0.872 | 0.151 |
| FBCNN | **30.39** | **0.882** | **0.133** |

## Tabla de decisión

Los tiempos son en CPU nativa. "s/MP" son segundos por megapíxel de salida.

| Modelo | Tarea | Parámetros | ONNX fp32 → fp16 | CPU s/MP | Calidad | Licencia | Decisión |
|---|---|---|---|---|---|---|---|
| **realesr-general-x4v3** | SR x4, también x1/x2 por reducción | 1,2 M | 4,9 → **2,4 MB** | **0,3** | Buena, natural | BSD-3 | ✅ **Principal** en todos los dispositivos y fallback WASM |
| realesr-general-wdn-x4v3 | Igual, con "denoise" | 1,2 M | 4,9 → 2,4 MB | 0,4 | Similar | BSD-3 | ✅ Solo para interpolar pesos (DNI) y controlar la fuerza del denoise |
| **SCUNet color real PSNR** | Ruido real + JPEG | 17,9 M | 95 → **~36 MB** | 16,7 | **La mejor** | Apache-2.0 | ✅ Denoise/deblock con WebGPU |
| **RealESRGAN x4plus / x2plus** | SR de alta calidad | 16,7 M | 67 → **~33 MB** c/u | 4,5 | Mejor LPIPS, pero inventa más | BSD-3 | ✅ Solo en el preset "Máximo" con WebGPU, protegiendo caras |
| SwinIR-M real GAN | SR | 11,7 M | 58 → 29 MB | 8,8 | ≈ x4plus | Apache-2.0 | ❌ 2 veces más lento que x4plus sin mejor calidad; la atención por ventanas es más frágil en WebGPU |
| SwinIR-M real PSNR | SR | 11,7 M | 58 MB | 9,2 | Mejor PSNR, pero borroso | Apache-2.0 | ❌ Aspecto blando |
| FBCNN | JPEG | 71,9 M | 288 MB | 8,7 | Apenas mejor que SCUNet en JPEG | Apache-2.0 | ❌ Pesa 8 veces más que SCUNet para una ganancia mínima |
| HAT / HAT-L real | SR | 20,8 M+ | ~80 MB+ | ≫ 10 | Excelente | Apache-2.0 | ❌ Inviable en navegador por la atención pesada |
| SPAN | SR | ~2 M | ~8 MB | rápido | Los pesos oficiales son bicúbicos, no "real-world" | Apache-2.0 | ❌ Sin pesos reales con licencia permisiva; las variantes de la comunidad son CC-BY |
| NAFNet (SIDD) | Ruido | 29–116 M | 110–440 MB | lento | Buena con ruido de sensor | MIT | ❌ SCUNet cubre ruido + JPEG con menos peso |
| Restormer | Ruido/desenfoque | 26 M | ~100 MB | muy lento | Muy buena | MIT | ❌ Demasiado lento en navegador |
| CodeFormer | Caras | — | ~370 MB | — | — | **S-Lab (no comercial)** | ❌ Licencia |
| GFPGAN v1.4 | Caras | ~80 M | ~340 MB | — | — | Apache, con componentes **NVIDIA StyleGAN2 y DFDNet no comerciales** | ❌ Licencia ambigua |
| RestoreFormer++ | Caras | ~70 M | ~280 MB | — | — | Código Apache-2.0; pesos entrenados con FFHQ (dataset CC-BY-NC-SA) | ⚠️ Opcional y experimental, solo si lo aprobás |
| **YuNet** (OpenCV Zoo) | Detección de caras | 0,08 M | **0,23 MB** | ms | Buena | MIT | ✅ Para proteger caras |

Notas sobre licencias:
- Todos los pesos de restauración están entrenados con datasets de uso académico (DIV2K, Flickr2K, FFHQ, etc.). El código y los pesos se publican con la licencia indicada, pero el estado legal de un peso entrenado con datos no comerciales no está resuelto. Se documentará en el README.
- Para el resto de los modelos, la licencia del repo cubre los pesos que publica el mismo repo.

## Puntos clave del análisis
1. **Inventar caras es el riesgo principal.** En una cara de unos 40 px, todos los modelos GAN deformaron rasgos, y RealESRGAN x4plus fue el peor (ver `A_superresolucion_x4.png`). Por eso, en las zonas con caras se usa el camino conservador y se mezcla más con el original.
2. **Todos los denoisers aplanan la microtextura** (ver la crema en `B_ruido.png`). Para compensarlo: intensidad adaptada al ruido estimado, reinyección de alta frecuencia del original donde no hay ruido y grano fino opcional.
3. **SCUNet en WASM no es viable con fotos grandes**: 12 MP tardarían unos 200 s en CPU nativa y más en WASM. El fallback sin WebGPU será compact x4 → reducir (LPIPS 0.118, muy superior al clásico) y filtro guiado para fotos enormes.
