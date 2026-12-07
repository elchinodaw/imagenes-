# Etapa 4: motas de polvo, evaluación final y entrega

## Quitado de motas de polvo

`src/core/specks.ts`, activado por defecto y desactivable en *Opciones avanzadas*.

- **Qué detecta**: manchitas chicas y compactas, mucho más claras u oscuras que su entorno 7×7, rodeadas de una zona lisa.
- **Cómo las rellena**: con el promedio del anillo que las rodea, ponderado por distancia.
- **Qué no toca**:
  - texturas, porque el entorno no es liso;
  - puntos claros sobre fondo oscuro, como estrellas o luces;
  - caras;
  - bordes de la foto.
- **Cuándo actúa**: solo si hay muchas motas, al menos 25 y además 30 por MP u 80 en total. Con pocas, una manchita puede ser contenido real.
- **Dónde se aplica**: sobre la entrada, antes de todo lo demás, así la reinyección de textura del original no vuelve a traerlas.

| Caso | Motas quitadas | LPIPS IA antes → después | PSNR | SSIM |
|---|---|---|---|---|
| 08_escaneada | 155 | 0,532 → **0,478** | 18,10 → 18,10 dB | 0,773 → 0,777 |
| Los otros 12 casos | 0 | sin cambios, bit a bit | — | — |

![motas](motas_escaneo.png)

En el recorte se ven quitadas las motas blancas del brazo, y el lunar real se conserva porque es más grande que una mota. Quedan algunas motas sobre la tela estampada: ahí el entorno no es liso y, a propósito, no se tocan.

## Métricas finales (set de prueba, preset Equilibrado)

PSNR (dB) / SSIM / LPIPS contra la referencia. En LPIPS, menos es mejor.

| Caso | Original | Clásico | IA |
|---|---|---|---|
| 01 nocturna | 20,21 / 0,488 / 0,497 | 20,64 / 0,642 / 0,318 | 20,39 / 0,651 / **0,210** |
| 02 desenfocada | 20,09 / 0,582 / 0,510 | 20,20 / 0,588 / 0,492 | 21,17 / 0,629 / **0,379** |
| 03 640 px (x2) | 26,78 / 0,865 / 0,219 | 26,94 / 0,870 / 0,197 | 27,11 / 0,875 / **0,122** |
| 04 JPEG fuerte | 29,42 / 0,805 / 0,314 | 30,00 / 0,828 / 0,291 | 30,13 / 0,863 / **0,200** |
| 05 paisaje nublado | 25,59 / 0,922 / 0,055 | 25,64 / 0,924 / **0,054** | 25,62 / 0,920 / 0,056 |
| 06 retrato | 25,10 / 0,778 / 0,337 | 25,12 / 0,779 / 0,330 | 25,16 / 0,783 / **0,214** |
| 07 texto | 30,75 / 0,762 / 0,647 | 30,83 / 0,762 / 0,632 | 31,20 / 0,768 / **0,529** |
| 08 escaneada | 18,07 / 0,766 / 0,565 | 18,09 / 0,771 / 0,511 | 18,10 / 0,777 / **0,478** |
| 09b perfecta x2 | 26,50 / 0,747 / 0,370 | 26,52 / 0,743 / 0,337 | 25,14 / 0,675 / **0,255** |
| 10a piedra | 29,78 / 0,947 / 0,054 | 30,01 / 0,955 / **0,039** | 29,94 / 0,952 / 0,044 |
| 10b piel | 30,37 / 0,880 / 0,372 | 30,36 / 0,880 / 0,374 | 30,80 / 0,932 / **0,245** |
| 10c pasto | 30,56 / 0,923 / 0,091 | 30,96 / 0,939 / **0,054** | 30,16 / 0,925 / 0,065 |
| **Promedio** | 26,10 / 0,789 / 0,336 | 26,28 / 0,807 / 0,302 | 26,24 / 0,812 / **0,233** |

La IA gana en LPIPS en 9 de 12 casos. En paisaje, piedra y pasto queda cerca del clásico, sin empeorar el original de forma visible.

## Tiempos

Medidos en Node con CPU de 4 núcleos (ONNX Runtime nativo, planificando como si hubiera WebGPU), en ms por foto:

| Caso | Salida | Pasos de IA | ms |
|---|---|---|---|
| 01 nocturna | 1200×734 | SCUNet + nitidez | 55 972 |
| 04 JPEG fuerte | 768×512 | SCUNet + nitidez | 22 339 |
| 06 retrato | 512×768 | nitidez | 2 375 |
| 09 perfecta | 2400×1600 (x2) | ampliación | 16 195 |
| 10c pasto | 1200×800 | SCUNet + nitidez | 61 131 |

En el navegador con GPU real, SCUNet es varias veces más rápido. Los tiempos de navegador medidos en la etapa 2 (`docs/etapa2`) son con GPU emulada por software.

## Regresión de la interfaz

`scripts/eval/ui_e2e.mjs` sobre el build de producción: **23 de 23 comprobaciones OK** (`pruebas_ui.json`). La verificación de exportaciones da **TODO OK**: JPEG q95, PNG con sRGB, WebP y ZIP; EXIF sin GPS y con orientación 1. Tampoco hay errores de consola ni pedidos externos.
