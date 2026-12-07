# Etapa 2: prototipo del pipeline, resultados

## Métricas contra la referencia limpia (solo restauración, sin ajuste tonal)

PSNR/SSIM: más alto es mejor. LPIPS: distancia perceptual, más bajo es mejor.

| Caso | Original (bicúbica) | Clásico (bicúbica + ajuste) | **Pipeline IA** |
|---|---|---|---|
| 01 nocturna con ruido | 20.21 dB · 0.488 · 0.497 | 20.64 · 0.642 · 0.318 | 20.39 · 0.651 · **0.210** |
| 02 desenfocada | 20.09 · 0.582 · 0.510 | 20.20 · 0.588 · 0.492 | **21.17 · 0.629 · 0.379** |
| 03 640 px → x2 | 26.78 · 0.865 · 0.219 | 26.94 · 0.870 · 0.197 | **27.11 · 0.875 · 0.122** |
| 04 JPEG fuerte (q12) | 29.42 · 0.805 · 0.314 | 30.00 · 0.828 · 0.291 | **30.13 · 0.863 · 0.200** |
| 05 paisaje nublado | 25.59 · 0.922 · 0.055 | 25.64 · 0.924 · 0.054 | 25.62 · 0.920 · 0.056 |
| 06 retrato chico x2 | 25.10 · 0.778 · 0.337 | 25.12 · 0.779 · 0.330 | **25.16 · 0.783 · 0.214** |
| 07 texto x2 | 30.75 · 0.762 · 0.647 | 30.83 · 0.762 · 0.632 | **31.20 · 0.768 · 0.529** |
| 08 escaneo antiguo | 18.07 · 0.766 · 0.565 | 18.08 · 0.767 · 0.560 | 18.10 · 0.773 · 0.532 |
| 09b foto buena reducida → x2 | 26.50 · 0.747 · 0.370 | 26.52 · 0.743 · 0.337 | 25.14 · 0.675 · **0.255** |
| 10a piedra con ruido | 29.78 · 0.947 · 0.054 | 30.01 · 0.955 · 0.039 | 29.94 · 0.952 · 0.044 |
| 10b piel con ruido | 30.37 · 0.880 · 0.372 | 30.36 · 0.880 · 0.374 | **30.80 · 0.932 · 0.245** |
| 10c pasto con ruido | 30.56 · 0.923 · 0.091 | 30.96 · 0.939 · 0.054 | 30.16 · 0.925 · 0.065 |
| **Promedio** | 26.10 · 0.789 · 0.336 | 26.27 · 0.806 · 0.307 | 26.24 · 0.812 · **0.238** |

## Foto ya buena (09)

- Intensidad sugerida por el diagnóstico: **57 %**.
- A esa intensidad, el cambio de aspecto frente al original es ΔE OKLab medio de **0,83** y p95 de 2,0. Solo el **1,5 %** de los píxeles cambia de forma visible (ΔE > 3).
- Con la misma foto reducida a la mitad y ampliada x2, la IA queda más cerca del original nítido que la bicúbica (LPIPS 0,37 → 0,26).

## Navegador (Chromium, Playwright)

- WASM y WebGPU dan el mismo resultado: 62,8 dB entre sí, y la diferencia máxima es de 7 niveles en algún píxel.
- No hay errores de consola. Solo aparecen avisos de rendimiento de GL.
- No hay costuras entre teselas: los saltos de gradiente máximos están en los bordes de la imagen, no en los límites de tesela.
- El slider de intensidad se verificó leyendo el canvas. A 0 % la salida es idéntica al original. A 30 % y 60 % coincide con la mezcla en luz lineal, con un error medio de 0,25 niveles.
- WebGPU acá corre sobre SwiftShader, que es software, y tarda 454 s. **No es representativo**: para eso está `bench.html`, que se mide con tu GPU.

## Tiempos de referencia (Node, CPU de 4 núcleos, no navegador)

Los casos sin SCUNet tardan entre 2 y 16 s. Con SCUNet en CPU, entre 20 y 63 s. En WASM el plan solo usa SCUNet hasta 0,6 MP; por encima de eso usa el denoise clásico guiado.

## Cambios de esta etapa tras medir

- **Fuerza de SCUNet**: ahora es 0,3 + 0,5·dn^1,5. Con ruido moderado es más suave y ya no aplana el pasto ni la piedra. Con eso el LPIPS de la piedra mejoró de 0,072 a 0,044 y el del pasto de 0,110 a 0,065.
- **Detalle del modelo a x1**: pesa la mitad cuando el problema es ruido y no desenfoque.
- **Detalle del modelo en ampliaciones**: se usa al 75 %. Así se gana +1 dB de PSNR con casi el mismo LPIPS, es decir, menos detalle inventado.

## Limitaciones honestas detectadas

- **Pasto y piedra con ruido**: la IA queda cerca del clásico, pero no lo supera en LPIPS (0,065 contra 0,054 en el pasto). En texturas aleatorias el beneficio de la IA es limitado.
- **Foto buena al 100 %**: si el usuario sube la intensidad al máximo, la ampliación regulariza un poco la textura de la grava. La intensidad sugerida evita ese efecto.
- **Escaneo antiguo**: se respeta el sepia como dominante legítimo. No hay quitado de polvo ni rayas; las motas quedan. Sería un agregado de la etapa 4, por ejemplo con detección de motas más inpainting chico.
- **Fotos tuyas**: todavía no llegaron, así que todo lo anterior está medido sobre el set de dominio público.
