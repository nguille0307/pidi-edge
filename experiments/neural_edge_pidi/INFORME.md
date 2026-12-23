# Informe final · PiDi-Edge (Neural Edge), 2026-12-15

## Resumen en cuatro frases

1. **En BIPEDv2 superamos a TEED** con los tres tamaños, y el claim principal A4 (Nano frente a TEED) da **+0,027 de ODS, IC 95 % [+0,016, +0,044]**.
2. **En BSDS perdemos frente a PiDiNet** en los tres tamaños (A1–A3), por **−0,010 a −0,013**, con intervalos enteros por debajo de cero.
3. Nuestros modelos tienen **exactamente la arquitectura y el coste de PiDiNet**, así que las diferencias son solo de receta de entrenamiento.
4. Todo se decidió con reglas fijadas antes de mirar los datos, y el test se abrió **una sola vez** (commit `0a3341b`).

## Qué se quería demostrar

Una familia de detectores de bordes ligeros para CPU (Nano / Small / Base), comparada de forma justa con la literatura:

| Claim | Comparación | Test | Coste |
|---|---|---|---|
| A1 | Nano frente a PiDiNet-Tiny | BSDS (200) | igual |
| A2 | Small frente a PiDiNet-Small | BSDS (200) | igual |
| A3 | Base frente a PiDiNet | BSDS (200) | igual |
| A4 | Nano frente a TEED | BIPEDv2 (50) | Nano 1,5× los GMAC de TEED |

Las reglas del veredicto se fijaron antes de abrir los tests:
- **Supera:** el IC 95 % del bootstrap pareado está entero por encima de 0.
- **Empate:** el IC contiene el 0.
- **Pierde:** el IC está entero por debajo de 0.

## Cómo se llegó aquí

| Etapa | Qué se hizo | Resultado |
|---|---|---|
| Evaluador | Reimplementación en Python del protocolo de Berkeley (NMS, emparejamiento, ODS/OIS/AP) | Reproduce los números de MATLAB de PiDiNet con ±0,001 |
| Rivales | Pesos oficiales de PiDiNet (6 variantes) y TEED medidos en nuestro arnés | Los 6 ODS de PiDiNet coinciden con su paper (±0,0015) |
| Arquitectura | Pilotos en CPU: canales laterales como PiDiNet, sin tallo de color ni cabeza fina | Mismo coste que PiDiNet en cada tamaño |
| E1–E3 | Aumento completo, VOC Context, longitud y EMA, sobre la receta mezclada | Las tres rechazadas por la regla; BSDS saturado en ~0,737 |
| Auditoría | ¿Por qué no llegábamos a PiDiNet en BSDS val? | Era la receta, no el modelo: solo BSDS + aumento completo + 40k pasos sube a 0,756 |
| R1 | Una receta por dataset, como hace la literatura | BSDS: 2/3 BSDS + 1/3 VOC, `full`, 40k. BIPED: solo BIPEDv2, `rot90`, 40k |
| E4–E8 | 7 ideas cribadas (autodestilación, focal, un anotador, dilatación profunda, color, label lift, destilar DiffusionEdge) | **Ninguna pasa** la regla; quedan como negativos prerregistrados |
| E9 | 18 corridas finales en Colab T4 (~27,8 h de GPU), train+val, semillas 0–2 | Todas completas y verificadas por hash |
| Test | Abierto una vez, 216 min de puntuación | Tablas de abajo |

## Resultados del test

### Claims principales (ODS)

| # | Nosotros (media de semillas ± DE) | Rival | Δ [IC 95 %] | Veredicto |
|---|---|---|---|---|
| A1 | Nano BSDS 0,7801 ± 0,0013 | PiDiNet-Tiny 0,7905 | −0,0103 [−0,0153, −0,0059] | pierde |
| A2 | Small BSDS 0,7853 ± 0,0007 | PiDiNet-Small 0,7985 | −0,0131 [−0,0187, −0,0079] | pierde |
| A3 | Base BSDS 0,7951 ± 0,0005 | PiDiNet 0,8076 | −0,0125 [−0,0178, −0,0077] | pierde |
| **A4** | **Nano BIPED 0,8862 ± 0,0006** | **TEED 0,8592** | **+0,0270 [+0,0157, +0,0442]** | **supera** |

### Secundarios (se informan, sin veredicto)

- **BIPEDv2 frente a TEED:**
  - Small 0,8915 (+0,032 [+0,020, +0,049]);
  - Base 0,8981 (+0,039 [+0,026, +0,061]).
- **UDED-29** (nosotros no entrenamos con ninguna de sus imágenes; 25 de las 29 sirvieron de guarda en el desarrollo, y la lista de entrenamiento publicada de PiDiNet incluye 3 de ellas; corregido el 2026-12-21):

| Modelo | UDED-29 |
|---|---|
| TEED | 0,828 (el mejor) |
| Nuestra fila BIPED | 0,809–0,817 |
| Nuestro modelo general | 0,755–0,766 |
| Nuestra fila BSDS | 0,702–0,728 |
| PiDiNet | 0,698–0,701 |

  Nuestra fila BSDS generaliza mejor que PiDiNet, entrenado con los mismos datos.

### Coste (CPU Ryzen AI 5 340, 1280×720, 6 hilos)

| Modelo | Parámetros | GMAC | Latencia |
|---|---|---|---|
| Nano = PiDiNet-Tiny | 88 k | 9,7 | 750 ms (igual) |
| Small = PiDiNet-Small | 189 k | 20,2 | 1.018 ms (igual) |
| Base = PiDiNet | 721 k | 74,6 | 2.457 ms (igual) |
| TEED | 59 k | 6,4 | **358 ms** |

## Conclusión

**Lo que sí se demostró:**
1. **PiDi-Edge supera a TEED en BIPEDv2** de forma clara y estable: las 8 semillas de la fila BIPED están entre 0,886 y 0,898, frente a 0,859. Hay que decirlo con su coste: Nano usa 1,5× los GMAC de TEED y tarda 2× más en CPU, así que no es "mejor compromiso", es "más preciso a mayor coste".
2. **Con la misma arquitectura que PiDiNet, el entrenamiento cuesta ~0,01 en BSDS.** El de PiDiNet sigue siendo mejor ahí. En BIPED ganamos a TEED, pero cambian la red y la receta a la vez, así que no se puede atribuir solo a la receta. (Corregido el 2026-12-21: antes citaba una auditoría que se ha retirado.)
3. **El proceso es reproducible y honesto:**
   - evaluador validado contra MATLAB;
   - rivales re-medidos en el mismo arnés;
   - 7 ideas negativas publicadas;
   - test abierto una sola vez, con código y mapas de rivales fijados antes por hash.

**Lo que no se demostró:**
- **Superar a PiDiNet en BSDS.** Faltan ~0,01 en los tres tamaños. Sospechosos, sin probar:
  - nuestra VOC reconstruida (el paquete original desapareció);
  - el aumento y la mezcla que aplicamos a esa VOC, y el relleno negro del aumento;
  - el entrenamiento a imagen completa.

  No se investigará con este test, que ya está gastado.

**Valor para el paper (Zenodo):**
- un benchmark justo a igual coste;
- ~~la auditoría de receta (+0,046 frente a la receta de PiDiNet trasladada a nuestro modelo)~~ **retirada el 2026-12-21**: nuestra copia de esa receta tenía un fallo (ver README, "Resultado de la auditoría");
- el resultado en BIPEDv2;
- la generalización a UDED;
- los negativos prerregistrados.

El titular honesto: *"misma arquitectura que PiDiNet: una receta por dataset gana a TEED en BIPEDv2, pero no lo alcanza en BSDS"*.

## Siguientes pasos

Ver `CONCLUSIONS.md` (conclusiones y correcciones al 2026-12-23) y `MEJORAS_V2.md` (plan de mejora).

Archivos de referencia: `README.md` (sección "Resultado de E9"), `test/results.json`, `test/latency.json` y `test/OPENED.json`.
