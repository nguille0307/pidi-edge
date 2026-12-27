# Neural Edge · PiDi-Edge

**Estado (2026-12-10):** fase 0 (entorno) terminada. No se ha entrenado nada; todas las cifras
de abajo usan pesos aleatorios y solo miden coste.

**Objetivo:** una familia de detectores de bordes (Nano / Small / Base) muy rápida en CPU,
comparada con la literatura usando el protocolo oficial (BSDS500 ODS/OIS/AP y test oficial de
BIPED) y publicada como demo en Hugging Face. Unión 512 (ResU-Net de 5,08M) hace de profesor para
la destilación.

## Workflow

| Fase | Contenido | Estado |
|---|---|---|
| 0 · Entorno | venv, arquitectura, tests, perfil de coste | ✅ |
| 1 · Datos | BIPED, BSDS500, pseudo-etiquetas de Unión, licencias | 🔄 falta la destilación en Kaggle |
| 2 · Baselines + protocolo | TEED, PiDiNet y DexiNed con su código oficial; métrica congelada | — |
| 3 · Train / test | Kaggle T4, formato `code/` + `kernels/<modo>/run.py` | — |
| 4 · Optimización | reparametrización (ya implementada), INT8, ORT | — |
| 5 · Benchmark + Space | calidad frente a latencia, demo Gradio + ORT | — |

## Arquitectura (`src/pidiedge/pidi_edge.py`)

- **Pixel Difference Convolutions** (PiDiNet, Su et al. 2021): cd, ad y rd aprenden
  operadores de gradiente. `reparameterize()` las convierte en `Conv2d` normales; está
  verificado que el resultado es exacto, así que no cuestan nada extra en inferencia.
- 4 etapas con anchos C / 2C / 4C / 4C. Cada etapa tiene 4 bloques depthwise-PDC → ReLU →
  pointwise, con residual y patrón cd/ad/rd/cv. No hay decoder U-Net.
- Una salida lateral por etapa (CDCM + CSAM + 1×1). Se suben con bilineal y se fusionan con 1×1.
- Añadidos para Neural Edge (hipótesis que se validarán por ablación):
  - `color_stem`: RGB pasa a color oponente y luego a una PDC agrupada por canal, pensada para
    los bordes isoluminantes.
  - `crisp_head`: una cabeza ligera a resolución completa, para conseguir bordes más finos
    antes de `thin-v2`.
  - `input_channels` admite 3 o 6, para poder medir si las guías clásicas aportan.
- La salida es solo la probabilidad de borde. El color siempre lo copia el render.

## Perfil de coste (fase 0)

Una tesela de 512², ORT 1.29 FP32, CPU de 12 hilos con hilos automáticos, mediana de 10
repeticiones (`python manage.py profile` → `runs/neural_edge_pidi/profile_phase0.json`):

| Modelo | Parámetros | GMAC | ms/tesela | vs Unión |
|---|---:|---:|---:|---:|
| Unión ResU-Net (6 canales) | 5.078.276 | 95,3 | 1.486 | 1× |
| PiDi-Edge Nano | 119.460 | 5,7 | 198 | 7,5× |
| PiDi-Edge Small | 233.000 | 10,2 | 341 | 4,4× |
| PiDi-Edge Base | 732.750 | 24,4 | 486 | 3,1× |

Ablación de coste en Small: sin CDCM baja a 143 ms (10×), y sin CDCM ni cabeza crisp a 121 ms
(12×). **El CDCM, con sus dilataciones a resolución completa en la etapa 1, es la pieza más
cara.** Variante a probar: CDCM solo en las etapas 3 y 4. Que convenga o no lo decide la
calidad en la fase 3, no el coste.

## Datos disponibles en Kaggle (verificado con `python manage.py env`)

- `xavysp/biped`: el test oficial (50) es el mismo test interno que se usó desde v1
  (`kaggle/neural_edge_v1/run.py`, `official_test`), así que la comparación con la literatura
  es limpia.
- `balraj98/berkeley-segmentation-dataset-500-bsds500`: imágenes y `.mat` con varios anotadores.
- `soumikrakshit/div2k-high-resolution-images`: base de las pseudo-etiquetas actuales.

## Fase 1 · Datos

Hay tres conjuntos, cada uno con sus manifests congelados en `splits/`. Todos guardan rutas
relativas y SHA-256, y ninguno tiene rutas locales.

| Conjunto | Train | Val | Test | Etiquetas | Uso |
|---|---:|---:|---:|---|---|
| **BIPED** (los de Unión, byte a byte) | 1.211 | 168 | 171 | humanas, pseudo-v3 DIV2K, procedurales | Comparar con Unión y benchmark BIPED (50 humanas = test oficial) |
| **BSDS500** | 200 | 100 | 200 | 4–9 anotadores, consenso | Benchmark BSDS (ODS/OIS/AP) |
| **Destilación Flickr2K** | ~2.650 | — | — | probabilidad de Unión 512 | Solo entrenamiento, pasado por el filtro de cobertura |

- **BIPED:** `data-biped` copia `train/validation/test.jsonl` de v8/v9 y verifica sus hashes
  (`ab41…`, `bc7e…`, `913e…`). Las 250 parejas humanas también están en
  `datasets/biped/` en local, comprobadas por hash.
- **BSDS500:** `data-bsds` lee los `.mat`, calcula el consenso (fracción de anotadores) y lo
  guarda en PNG. El objetivo de entrenamiento sigue a RCF/PiDiNet: borde si lo marca al menos
  un 30 % de los anotadores, fondo si no lo marca ninguno, e ignorado entre ambos. El
  resultado es un 2,0 % de borde y un 4,4 % de píxeles ignorados. **El test solo se hashea y
  no se decodifica.**
- **Destilación:** el kernel `neural-edge-pidi-distill` (T4) reduce cada foto de Flickr2K a
  1.280 px de lado largo y guarda la probabilidad de Unión 512 en PNG de 8 bits. El profesor
  se acepta solo por SHA-256 (`a7716828…`).

### Hallazgo: Unión es mal profesor fuera de su distribución

| Imágenes | Cobertura de Unión a 0,85 (Balanced) | Bordes humanos |
|---|---:|---:|
| BIPED validación (40, 1.280×720) | 6,2 % | — |
| BSDS500 train, nativas 481×321 (6 imágenes) | 37–60 % | 1,3–2,7 % |
| BSDS500 ×2 (bicúbica) | 19–54 % | — |

Mi profesor local reproduce exactamente la cobertura de Kaggle en BIPED (5 decimales), así que
no es un fallo del envoltorio: es el límite ya conocido con fotos pequeñas o comprimidas, y es
grave. Consecuencias:

- El track BSDS se entrena **solo con etiquetas humanas** de BSDS, sin destilar de Unión.
- **Filtro prerregistrado** para Flickr2K, fijado antes de ver ninguna salida
  (`pidi_data.DISTILL_MAX_COVERAGE_085`): se queda una imagen solo si su cobertura a 0,85 es
  ≤ 15 %. Si sobrevive menos del 50 %, el track de destilación se descarta.

### Licencias

| Fuente | Licencia | Nota |
|---|---|---|
| BIPED | términos de investigación, no comercial | |
| BSDS500 | términos de investigación de UC Berkeley | En Kaggle figura como "other" |
| DIV2K | solo investigación académica | Ya estaba en los manifests de Unión |
| Flickr2K | colección EDSR de fotos de Flickr | Licencia por imagen no registrada |

Los pesos entrenados con estos datos solo sirven para demo o investigación no comercial. Hay
que declararlo así en la model card del Space.

## Límites

- Pesos aleatorios: las cifras de latencia no dicen nada todavía sobre la calidad.
- BIPED, BSDS500 y DIV2K tienen licencias de investigación. Hay que revisarlas antes de
  publicar pesos o un Space.
- Las latencias son de esta máquina y no son comparables con las de otro CPU.

## Uso

```bash
cd Kernelft-model-lab
.venv\Scripts\python experiments\neural_edge_pidi\manage.py env
.venv\Scripts\python experiments\neural_edge_pidi\manage.py profile
.venv\Scripts\python -m pytest tests\test_pidi_edge.py tests\test_pidi_data.py

# fase 1
.venv\Scripts\python experiments\neural_edge_pidi\manage.py data-biped
.venv\Scripts\python experiments\neural_edge_pidi\manage.py data-bsds
.venv\Scripts\python experiments\neural_edge_pidi\manage.py build-distill
.venv\Scripts\python experiments\neural_edge_pidi\manage.py smoke-distill
.venv\Scripts\python experiments\neural_edge_pidi\manage.py upload-code
.venv\Scripts\python experiments\neural_edge_pidi\manage.py launch distill
.venv\Scripts\python experiments\neural_edge_pidi\manage.py fetch distill   # verifica y aplica el filtro
```

`datasets/` (BSDS500 y BIPED descargados de Kaggle) y `runs/` están en `.gitignore`.

El `.venv` del laboratorio usa `--system-site-packages`: reutiliza el torch 2.10 CPU del Python
3.14 del sistema y añade onnx, onnxruntime 1.29 (la misma versión que KernelFT), OpenCV y pytest.

## Prerregistro · opción 1: BIPED + BSDS500 contra la textura (2026-12-11)

Contexto: el filtro prerregistrado rechazó la destilación de Flickr2K. Solo 119 de 2.648 fotos (4,5 %)
tienen cobertura de Unión ≤ 15 % a 0,85; la media es 43 %. Unión marca textura como borde fuera de BIPED.

Experimento controlado en CPU, con el mismo presupuesto que el piloto (400 pasos × 8 recortes de 320², AdamW 2e-3, seed 0):

- **A (ya entrenado):** PiDi Small, solo las 160 humanas de BIPED.
- **B:** PiDi Small, mezcla por lote 50 % BIPED (160) / 50 % BSDS500 train (200, consenso η = 0,3, píxeles dudosos ignorados).

Evaluación con la regla v9 (39 umbrales, thin-v2, 2 px): BIPED validación (40) y BSDS500 validación (100,
verdad = consenso ≥ η). El test de BSDS sigue cerrado.

**B se acepta solo si** se cumplen las dos condiciones:
1. F1 en BSDS validación de B − F1 de A ≥ **+0,02**.
2. F1 en BIPED validación de B − F1 de A ≥ **−0,01**.

Si no se cumplen, la opción 1 no basta y pasamos a la opción 2 (contornos de segmentación) con su propio prerregistro.

## Fase 2 · paso 1: validar el evaluador antes de medir nada nuestro (2026-12-11)

`pidi_eval.py` reimplementa en Python el protocolo de Berkeley:
- NMS de Dollár, adelgazado `bwmorph thin` y emparejamiento uno a uno a 0,0075 × diagonal;
- 99 umbrales y ODS/OIS/AP.

**Criterio de validez, fijado antes de medir:** el evaluador solo es válido si, sobre los **mapas publicados por
PiDiNet** (`generated_maps/table5_pidinet`, sus 200 imágenes de test de BSDS), reproduce sus números de MATLAB
(`pidinet_pr_curves/BSDS/PiDiNet_bdry.txt`: ODS 0,8066 · OIS 0,8228 · AP 0,8345) con un error de **±0,005**.

Para eso se decodifica la verdad del test de BSDS. Solo la ven mapas de terceros: ninguna predicción de
PiDi-Edge toca el test de BSDS ni el de BIPED hasta que sus umbrales e hiperparámetros estén congelados con hash.
No se ejecuta código de PiDiNet; solo se leen sus PNG y sus TXT (repo clonado en `datasets/baselines/`, ignorado por git).

### Resultado · opción 1 (2026-12-11): **aceptada**

F1 refinado (regla v9) en la validación de BSDS (100 imágenes) y en la de BIPED (40 imágenes):

| Modelo | BSDS val | BIPED val | Píxeles marcados como borde en BSDS (humanos: 1,9 %) |
|---|---|---|---|
| Unión 512 | 0,258 | 0,706 | 16,7 % |
| Nano (solo BIPED) | 0,479 | 0,679 | 2,4 % |
| Small (solo BIPED) = A | 0,467 | 0,681 | 2,6 % |
| Base (solo BIPED) | 0,478 | 0,694 | 2,5 % |
| **Small mezcla 50/50 = B** | **0,518** | 0,678 | 2,1 % |

- BSDS: B − A = **+0,051**, por encima del umbral de +0,02.
- BIPED: B − A = **−0,003**, dentro del límite de −0,01.

Por tanto, la mezcla BIPED + BSDS pasa a ser la receta de datos. La opción 2 (COCO, ADE20K) queda como posible mejora adicional, que se medirá contra B y no contra A.

Con solo BIPED, el ancho apenas cambia el resultado en BSDS: Nano 0,479, Small 0,467, Base 0,478. El límite lo pone el dominio de los datos, no la capacidad del modelo.

### Resultado · paso 1 (2026-12-11): **evaluador válido**

`bench-validate` sobre los 200 mapas publicados de PiDiNet (test de BSDS). Tardó 284 s con 12 procesos.

| | ODS | OIS | AP |
|---|---|---|---|
| Nuestro `pidi_eval.py` | 0,8076 | 0,8238 | 0,8351 |
| MATLAB (`PiDiNet_bdry.txt`) | 0,8066 | 0,8228 | 0,8345 |
| Diferencia | +0,0010 | +0,0010 | +0,0006 |

Las tres diferencias caen dentro de ±0,005, así que desde ahora `pidi_eval.py` es el evaluador oficial del proyecto. Queda un sesgo de unas +0,001: la parte de MATLAB que empareja los píxeles minimiza la distancia total, mientras que nosotros solo maximizamos cuántos pares se emparejan. Este sesgo afecta igual a todos los modelos que medimos con este código.

### Competencia re-medida · PiDiNet oficial (2026-12-11)

`manage.py bench-pidinet` mide los pesos oficiales sobre las 200 imágenes de test de BSDS, a una sola escala, con nuestro evaluador ya validado.
- Pesos cargados con `weights_only=True`.
- Velocidad: CPU de esta máquina con 12 hilos, imagen de 1280×720, mediana de 5 repeticiones.
- GMAC: todas las convoluciones contadas en el modelo ya convertido a convoluciones normales.

| Modelo | Parámetros | GMAC 1280×720 | CPU (ms) | ODS | OIS | AP | ODS del paper |
|---|---|---|---|---|---|---|---|
| PiDiNet | 720.709 | 74,6 | 1.866 | 0,808 | 0,824 | 0,836 | 0,807 |
| PiDiNet-L | 621.849 | 46,8 | 1.340 | 0,801 | 0,815 | 0,829 | 0,800 |
| PiDiNet-Small | 189.043 | 20,2 | 813 | 0,798 | 0,815 | 0,828 | 0,798 |
| PiDiNet-Small-L | 164.229 | 13,2 | 653 | 0,794 | 0,809 | 0,823 | 0,793 |
| PiDiNet-Tiny | 87.997 | 9,7 | 616 | 0,790 | 0,807 | 0,820 | 0,789 |
| PiDiNet-Tiny-L | 76.889 | 6,6 | 487 | 0,787 | 0,804 | 0,817 | 0,787 |

- Los 6 ODS coinciden con el paper con un margen de ±0,0015.
- Nuestros mapas de PiDiNet difieren de los publicados en 2,5 niveles de gris de media; aun así dan el mismo ODS.

**Coste de PiDi-Edge hoy:**

| Variante | GMAC | Rival comparable | GMAC del rival |
|---|---|---|---|
| Nano | 20,2 | PiDiNet-Tiny | 9,7 |
| Small | 35,9 | PiDiNet-Small | 20,2 |
| Base | 85,7 | PiDiNet | 74,6 |

Casi todo el exceso está en los cabezales laterales a resolución completa (`side_channels` de 16 y 20, frente a los 8 y 12 de PiDiNet) y en la cabeza fina. Si igualamos los canales laterales, Nano baja a 11,4 GMAC y Small a 24,2.

## Prerregistro · piloto "lean" (coste igual al de PiDiNet), 2026-12-11

**Comparación** (mismo presupuesto que la opción 1: 400 pasos, recorte de 320, lote de 8, lr 2e-3, semilla 0, mezcla BIPED/BSDS 50/50):
- A = `small_mix`: Small actual, `side_channels` 20, cabeza fina de 12 canales, **35,9 GMAC**.
- B = `small_lean`: Small con `side_channels` 12 (como PiDiNet-Small), cabeza fina de 12 canales, **24,2 GMAC**.

**Regla de aceptación:** B se acepta si cumple las dos condiciones:
- F1 en BSDS val (regla v9) de B ≥ F1(A) − 0,01;
- F1 en BIPED val de B ≥ F1(A) − 0,01.

Si se acepta, las tres variantes pasan a usar canales laterales iguales a los de PiDiNet: Nano 8, Small 12 y Base 24.

### Hallazgo · versiones de BIPED (2026-12-11)

El dataset de Kaggle trae dos versiones de las etiquetas: `BIPED/BIPED` (v1) y `BIPEDv2/BIPEDv2/BIPED` (v2). Las 50 etiquetas de test **son distintas en las dos versiones**.

Los papers de la familia (DexiNed, LDC, TEED) usan **BIPEDv2**. Nuestros splits actuales apuntan a v1, así que en el entrenamiento final y en cualquier comparación hay que usar v2. Los pilotos en CPU siguen siendo válidos entre sí, porque todos usan la misma versión.

El paper de TEED (arXiv 2308.06468) no publica números sobre el test de BIPED: su tabla principal es UDED (ODS 0,828). Por eso `bench-teed` mide a TEED en el test de BIPEDv2 sin un número publicado contra el que comparar. Nuestro evaluador ya quedó validado en BSDS.

## Ablaciones nocturnas en CPU (2026-12-11, exploratorias)

Todas con el mismo presupuesto que el piloto lean y midiendo F1 en BSDS val y en BIPED val:
- `nano_lean`: Nano con `side_channels` 8 (igual que PiDiNet-Tiny), **11,4 GMAC**. Se compara con Nano solo-BIPED.
- `small_lean_nocrisp`: Small lean sin cabeza fina, **20,6 GMAC** (igual que PiDiNet-Small). Mide cuánto aporta la cabeza fina, que hoy cuesta el 10 % del cómputo.

Son exploratorias: informan el diseño final, pero no deciden nada por sí solas.
- `small_lean_nocolor`: Small lean con un tallo `cd` normal sobre RGB, en lugar del tallo de color oponente. Mide cuánto aporta el color.

### Resultado · piloto lean (2026-12-11): **aceptado**

| | GMAC | BSDS val | BIPED val |
|---|---|---|---|
| A = `small_mix` | 35,9 | 0,518 | 0,678 |
| B = `small_lean` | 24,2 | 0,516 | 0,674 |
| B − A | −33 % | −0,002 | −0,005 |

Las dos diferencias quedan dentro del margen de −0,01. Desde ahora, todas las variantes usan los mismos canales laterales que PiDiNet: Nano 8, Small 12 y Base 24.

### Resultados · ablaciones nocturnas y TEED (2026-12-11)

F1 refinado con la regla v9. Una sola semilla y 400 pasos en CPU; todos los modelos de la tabla se entrenaron con la mezcla BIPED/BSDS al 50 %. Las diferencias de alrededor de ±0,005 están dentro del ruido esperable.

| Modelo | GMAC 1280×720 | BSDS val | BIPED val |
|---|---|---|---|
| `small_mix` (Small original) | 35,9 | 0,518 | 0,678 |
| `small_lean` (laterales a 12) | 24,2 | 0,516 | 0,674 |
| `small_lean_nocrisp` | 20,6 | 0,519 | 0,670 |
| `small_lean_nocolor` | 23,8 | **0,524** | **0,679** |
| `nano_lean` (laterales a 8) | 11,4 | 0,514 | 0,675 |

Conclusiones provisionales:
- **Tallo de color oponente:** no ayuda. Quitarlo da igual o mejor resultado en los dos datasets y simplifica la red, así que se elimina.
- **Cabeza fina:** su efecto es nulo dentro del ruido (+0,003 en BSDS, −0,004 en BIPED) y cuesta el 15 % del cómputo. Se decide en la ablación con GPU.
- **Nano lean** casi iguala a Small lean con la mitad de cómputo. Con este presupuesto de entrenamiento, el límite no es la capacidad del modelo.

**TEED en el test de BIPEDv2** (`bench-teed`, checkpoint `5/5_model.pth`, 50 imágenes, con su propio post-proceso de normalización min-max):
- 58.910 parámetros, 6,4 GMAC y 271 ms en CPU.
- **ODS 0,859 · OIS 0,869 · AP 0,894.**

Es la referencia a batir en el lado de BIPED.

## Prerregistro · entrenamiento en Kaggle (2026-12-11)

Todo lo de esta sección queda fijado **antes** de lanzar nada. Las reglas de decisión no se cambian después de ver resultados.

### Receta congelada

Viene de los pilotos en CPU. Está en `RECIPE` (`manage.py`), con hash `9af7a80f…`, y cada plan la copia.

| | |
|---|---|
| Datos | BIPEDv2, 160 imágenes humanas de train (`data-biped2`: mismas imágenes que v1, etiquetas v2) + BSDS500 train (200, consenso η 0,3), mezcla 50/50 por lote |
| Arquitectura | sin tallo de color; canales laterales Nano 8, Small 12, Base 24; la cabeza fina se decide en el diag |
| Optimización | AdamW, lr 2e-3, lote 8, recorte 320, warmup 5 % y coseno, igual que los pilotos |
| Pérdida | BCE ponderada (RCF) en 6 mapas + 0,3 × Tanimoto |
| Selección | **último checkpoint**, sin early stopping |

El kernel no lee ninguna imagen de validación ni de test. Toda la puntuación se hace en local con el evaluador validado (`score-train`).

### Tres kernels, en orden

1. **probe** (unos 15–20 min de GPU): 300 pasos de Nano, Small y Base, en fp32 y en AMP, más Small sin cabeza fina. Mide la velocidad y si AMP es estable.
   - **AMP** se usa si todas las corridas AMP terminan con pérdida finita y Small en AMP es ≥ 1,25× más rápido que en fp32.
   - **Pasos S:** el mayor múltiplo de 2.000 con el que diag + final, proyectados con la velocidad medida y un 10 % de margen, quepan en 8,5 h. Si S sale por debajo de 8.000, el final usa 2 semillas en lugar de 3.
2. **diag** (semilla 0): `small_quarter` (S/4 pasos), `small` (S), `small_nocrisp` (S) y `nano` (S). Se guardan checkpoints cada S/4.
   - **Cabeza fina:** se mantiene solo si `small` − `small_nocrisp` ≥ +0,005 en la media del ODS oficial sobre BIPEDv2 val y BSDS val. Si no, se quita, porque cuesta un 15 % del cómputo.
   - **Datos o entrenamiento** (informativo): ganancia de `small_quarter` a `small`, la curva de checkpoints y la brecha train/val (`score-train --train-gap`, 40 imágenes de train por dataset). Si val se estanca mientras train sigue subiendo, el límite son los datos.
   - **Capacidad** (informativo): `nano` frente a `small`.
3. **final:** Nano, Small y Base × semillas 0, 1 y 2, con S pasos. Se informa la media ± desviación estándar.

Los tests (BIPEDv2 test y BSDS test) se abren **una sola vez**, después del final, con el protocolo estándar (ODS, OIS y AP).

### Referencias y expectativa honesta

- En BSDS, PiDiNet entrena con BSDS aumentado + PASCAL VOC. Nosotros solo usamos BSDS train (200) + BIPED, así que es probable quedar por debajo en BSDS. Eso se informará tal cual.
- En BIPEDv2 la referencia es TEED: ODS 0,859 con 6,4 GMAC.

### Ajuste antes de lanzar (2026-12-11): diag con la cuota de esta semana

Quedan 2 h 20 min de GPU esta semana, y el usuario pidió lanzar hoy el probe y el diag. Si se acaba la cuota, Kaggle mata la sesión y se pierde la salida. Por eso el diag no se dimensiona con la regla de 8,5 h, sino así:

- **S del diag:** el mayor múltiplo de 1.000 con el que el diag, proyectado con la velocidad del probe más un 15 % de margen y 5 min de carga, quepa en la cuota que quede tras el probe menos 30 min de reserva.
- **Orden de las corridas:** `small`, `small_nocrisp`, `nano`, `small_quarter`. Así, si falta tiempo, lo que se pierde es lo menos importante.
- Las reglas de decisión no cambian. El final se dimensiona aparte el día 12, con la cuota nueva y la regla original.

### Resultado del diag (2026-12-11)

Kernel `train-diag`: Tesla T4, AMP, S = 10.000 pasos, 1,22 h de GPU. Las 4 corridas terminaron. Hashes y manifiesto de código verificados (`fetch-train`).

Puntuación oficial (ODS, 99 umbrales, NMS + emparejamiento) del último checkpoint, con `score-train --train-gap`:

| Corrida | BIPEDv2 val | BSDS val | Media val | BIPEDv2 train40 | BSDS train40 | Pasos/s (T4) |
|---|---|---|---|---|---|---|
| small | 0,8601 | 0,7338 | 0,7970 | 0,8772 | 0,7789 | 6,80 |
| small_nocrisp | 0,8565 | 0,7369 | 0,7967 | 0,8761 | 0,7754 | 7,67 |

**Decisión preregistrada sobre la cabeza fina:** `small` − `small_nocrisp` = +0,0002 en la media de val, por debajo del umbral de +0,005. **Se quita la cabeza fina** (el final se construye con `--no-crisp`). Además, sin ella el entrenamiento es un 13 % más rápido y usa 1,0 GB en lugar de 1,8 GB.

Observación (informativa): la brecha train/val en BSDS ya es de ≈ 0,04 (0,78 frente a 0,73), mientras que en BIPEDv2 es de ≈ 0,02. Con solo 200 imágenes de BSDS, el límite en BSDS apunta a los datos más que al entrenamiento. Nano, `small_quarter` y la curva de checkpoints se añaden cuando termine la puntuación.

#### Curva completa del diag (ODS oficial, val / train40)

| Paso | small BIPEDv2 | small BSDS | nocrisp BIPEDv2 | nocrisp BSDS | nano BIPEDv2 | nano BSDS |
|---|---|---|---|---|---|---|
| 2.500 | 0,838 / 0,852 | 0,715 / 0,732 | 0,832 / 0,847 | 0,714 / 0,716 | 0,834 / 0,848 | 0,711 / 0,721 |
| 5.000 | 0,850 / 0,863 | 0,728 / 0,758 | 0,848 / 0,865 | 0,730 / 0,754 | 0,842 / 0,855 | 0,722 / 0,742 |
| 7.500 | 0,855 / 0,874 | 0,733 / 0,774 | 0,854 / 0,874 | 0,738 / 0,773 | 0,848 / 0,866 | 0,729 / 0,764 |
| 10.000 | 0,860 / 0,877 | 0,734 / 0,779 | 0,857 / 0,876 | 0,737 / 0,775 | 0,850 / 0,866 | 0,729 / 0,768 |

`small_quarter` (2.500 pasos con su propio coseno): BIPEDv2 0,834, BSDS 0,714. Es igual que el checkpoint de 2.500 del programa largo.

**Lectura (informativa):**
- **BSDS está limitado por los datos.** Val se estanca desde 7.500 pasos (+0,001 de 7.500 a 10.000) mientras train sigue subiendo, y la brecha llega a 0,04.
- **BIPEDv2 aún mejora algo con más pasos.**
- **Capacidad:** Small aventaja a Nano en +0,007–0,010.

**Diagnóstico con la literatura** (informe del deep research del 2026-12-11): con el mismo split, PiDiNet entrenado solo con BSDS train y una sola escala da 0,747 / 0,752 / 0,757 (Tiny / Small / Normal) en BSDS val. Nos faltan el aumento estándar de BSDS (16 rotaciones × 3 escalas × volteo), PASCAL VOC (+0,018) y más muestras vistas. El siguiente bloque de trabajo es la infraestructura: reanudación para Colab, aumento completo y pseudo-test entre datasets. Después vienen los experimentos preregistrados de datos.

## Prerregistro · plan de mejora (2026-12-11, aprobado por el usuario)

Origen: informe del deep research "Técnicas para detectores de bordes ligeros" (2026-12-11). Este commit fija las reglas **antes** de ejecutar ningún experimento.

### Reglas de decisión

- **Métrica principal:** ODS oficial (SEval: NMS de Dollár, 99 umbrales, `maxDist` 0,0075, una escala) en el val del dataset objetivo. BSDS val (100) para cambios dirigidos a BSDS; BIPEDv2 val (40) para los dirigidos a BIPED. En E1 el objetivo es BSDS val.
- **Adopción:** un cambio se adopta solo si ΔODS ≥ **+0,003** y el intervalo bootstrap pareado al 95 % (1.000 remuestreos de imágenes, umbral ODS re-elegido en cada uno) excluye el cero.
- **Salvaguardas:** ni el otro val ni el pseudo-test UDED-dev pueden bajar más de 0,003. En cambios de arquitectura, además, la latencia en CPU no puede empeorar.
- **Métricas secundarias** (solo se informan, no deciden): OIS, AP, CEval (sin NMS) y AC (nitidez).
- **Criba:** Small, una semilla. **Confirmación final:** 3 semillas en Nano y Small, 2 en Base.
- **Unidad de coste U:** una corrida de 10.000 pasos de Small. Se mide en la primera corrida de Colab.
- **Cómputo:** por decisión del usuario, Colab es por ahora la plataforma principal, con entrenamiento reanudable (`resume_every`). Kaggle se usa cuando haya cuota.
- **Tests oficiales** (BSDS test, BIPEDv2 test, UDED-30 completo): cerrados hasta E9; se abren una sola vez.

### Pseudo-test cruzado

**UDED-dev** son 25 de las 30 imágenes de UDED (`splits/uded/all.jsonl`, `dev: true`). Ninguna imagen de UDED está en nuestro train.

Las 5 excluidas coinciden exactamente con imágenes de nuestros splits:
- de BSDS test: 35028, 196062 y 335094;
- de BSDS val: 167062;
- de BIPED test: RGB_029.

Solo se puntúan en el benchmark final (UDED-30). Las 3 imágenes de PASCAL-Context de UDED se excluirán del entrenamiento si se añade VOC (E2). Multicue y NYUDv2 sin entrenar con ellos son pseudo-tests secundarios cuando estén disponibles. Ningún hiperparámetro se ajusta sobre ellos.

### Experimentos, en orden

| # | Experimento | Cambio | Estado |
|---|---|---|---|
| E0 | Evaluador e infraestructura | Sanity check de PiDiNet. CEval + AC, bootstrap pareado, UDED en `score-train`, barrido de `maxDist` (0,0025 / 0,0075 / 0,011), arnés de latencia en CPU. | Sanity check **superado**: `table5_pidinet` da 0,808 (paper: 0,807), ver la tabla de baselines. El resto, en curso. |
| E1 | Aumento completo | `augment="full"`: 16 rotaciones × 3 escalas (0,5 / 1 / 1,5) × volteo, en BSDS y BIPED, más el jitter de brillo y contraste actual. | Implementado (`d68e88f`). |
| E2 | PASCAL VOC Context | Mezcla por dataset (1:1 y 1:2), sin las 3 imágenes de UDED | — |
| E3 | Longitud | 10k / 30k / 60k pasos con EMA | — |
| E4 | EMA + autodestilación momentum | EMA 0,999 y objetivo blando del EMA, con peso 0 → 0,8 | — |
| E5 | Destilación offline de DiffusionEdge | Mapas blandos precalculados; peso 0,3–0,5 | — (candidata a novedad) |
| E6 | Pérdidas y etiquetas baratas | Focal híbrida; tracing en la fusión; un anotador por iteración; label lift +0,2 en BIPED | — |
| E7 | Arquitectura orientada a CPU | Ramas DBB dentro de las PDC; CDCM/CSAM solo en etapas profundas | — |
| E8 | Tallo de color oponente | Con y sin, en los tres tamaños, juzgado en UDED-dev | — (candidata a novedad) |
| E9 | Confirmación final | Receta fija, BSDS train+val (300) + BIPEDv2 200, semillas, competidores reentrenados, tests una vez | — |

**Desviación respecto al informe:** el "label lift +0,2" de TEED pasa de E1 a E6, porque cambia las etiquetas y no el aumento. Así E1 mide solo la geometría. Cada experimento se compara con el mejor anterior adoptado (en E1, con el diag: Small sin cabeza fina, 10k pasos, `augment="rot90"`).

### Resultado de E1 (2026-12-12): rechazado

Colab gratis, Tesla T4, AMP, 10.000 pasos en 26 min (6,45 pasos/s). **U ≈ 26 min de T4.** Salida verificada con `fetch-colab` (hashes y manifiesto de código correctos). Decisión con `compare-train`: bootstrap pareado de 1.000 remuestreos, contra el diag `small_nocrisp/state_010000`.

| Conjunto | Línea base | E1 (`augment="full"`) | ΔODS | IC 95 % |
|---|---|---|---|---|
| BSDS val (objetivo) | 0,7369 | 0,7245 | **−0,0125** | [−0,021, −0,004] |
| BIPEDv2 val | 0,8565 | 0,8502 | −0,0063 | [−0,012, +0,002] |
| UDED-dev | 0,7690 | 0,8041 | **+0,0351** | [+0,016, +0,055] |

**Decisión preregistrada: se rechaza.** El objetivo baja de forma significativa y la salvaguarda de BIPEDv2 cae más de 0,003. La línea base para E2 sigue siendo la del diag (`augment="rot90"`).

Observación (informativa, no cambia la decisión): en UDED-dev la mejora es grande y significativa (+0,035). El aumento completo generaliza mejor fuera de distribución, pero con 10.000 pasos empeora dentro de distribución. Hipótesis por comprobar: falta de entrenamiento para una distribución más difícil, la escala 0,5 (solo ~30 % de píxeles válidos en BSDS) o el desajuste de las rotaciones no múltiplos de 90° con fotos que siempre están derechas. La curva de checkpoints y la brecha train/val de E1 se añaden cuando termine la puntuación. Cualquier nueva variante de aumento se prerregistrará como experimento nuevo.

**Brecha train/val de E1** (último checkpoint):
- BSDS train40: 0,742 frente a 0,775 de la línea base. La brecha con val baja de 0,038 a 0,017.
- BIPEDv2 train40: 0,870 frente a 0,876.

El aumento reduce el sobreajuste, pero con 10.000 pasos el modelo no ajusta bien la distribución aumentada.

**Análisis de precisión y recall** (BSDS val): la precisión baja de 0,730 a 0,692 y el recall sube de 0,744 a 0,760. E1 marca más bordes finos, algo que BSDS penaliza y UDED premia.

**Densidad de etiquetas:** rotar 22,5° apenas la cambia (+2–5 %). A escala 0,5 se multiplica por 2,2, y en BSDS solo queda válido el 32 % del recorte. La sospechosa principal es la reducción de escala.

### Prerregistro · E1b y brazo extra de E3 (2026-12-12, aprobado por el usuario)

**E1b: aumento sin reducción de escala.** Dos corridas en una sesión de Colab. Misma receta que la línea base del diag (Small sin cabeza fina, 10k pasos, AMP, semilla 0); solo cambia el aumento:

| Corrida | `augment` | Ángulos | Escalas |
|---|---|---|---|
| `small_rot16` | `rot16` | 16 (múltiplos de 22,5°) | 1,0 |
| `small_rot16_up` | `rot16_up` | 16 | 1,0 y 1,5 |

**Regla de decisión:**
- Cada corrida se compara con la línea base del diag (`small_nocrisp/state_010000`), con la regla general: objetivo BSDS val, ΔODS ≥ +0,003 con IC 95 % > 0, y salvaguardas en BIPEDv2 val y UDED-dev de −0,003 como máximo.
- **Se adopta como mucho una:** la de mayor ΔODS en BSDS entre las que pasen. Las dos se informan.

**E3, brazo adicional:** `augment="full"` con 30.000 pasos, comparado con `rot90` a 30.000 pasos con la misma regla. Comprueba si la caída de E1 era falta de entrenamiento.

**Curva de E1 por checkpoint** (ODS oficial):

| Paso | BSDS val | BSDS train40 | BIPEDv2 val | BIPEDv2 train40 | UDED-dev |
|---|---|---|---|---|---|
| 2.500 | 0,693 | 0,674 | 0,827 | 0,843 | 0,813 |
| 5.000 | 0,716 | 0,710 | 0,839 | 0,856 | 0,810 |
| 7.500 | 0,720 | 0,732 | 0,845 | 0,865 | 0,806 |
| 10.000 | 0,7245 | 0,742 | 0,850 | 0,870 | 0,804 |

- A diferencia de la línea base, que se estanca desde los 7.500 pasos, E1 sigue subiendo al final: +0,0046 en BSDS val entre 7.500 y 10.000. Esto refuerza el brazo de E3 con 30.000 pasos.
- UDED-dev es máximo al principio (0,813 a 2.500 pasos) y baja a medida que el modelo se ajusta a BSDS y BIPED. Es un intercambio dentro/fuera de distribución que conviene vigilar en E3.

### Resultado de E1b (2026-12-12): las dos variantes se rechazan

Colab gratis, T4, ~24 min por corrida (6,9–7,0 pasos/s). Comparación con el diag `small_nocrisp/state_010000` (bootstrap pareado, 1.000 remuestreos):

| Corrida | BSDS val (Δ, IC 95 %) | BIPEDv2 val (Δ, IC 95 %) | UDED-dev (Δ, IC 95 %) |
|---|---|---|---|
| `small_rot16` | 0,7352 (−0,002, [−0,007, +0,004]) | 0,8495 (−0,007, [−0,013, −0,000]) | 0,7686 (−0,000, [−0,007, +0,006]) |
| `small_rot16_up` | 0,7375 (+0,001, [−0,006, +0,008]) | 0,8518 (−0,005, [−0,011, +0,004]) | 0,7640 (−0,005, [−0,014, +0,004]) |

**Decisión preregistrada:** ninguna sube BSDS val en +0,003 con IC por encima de 0, y las dos bajan BIPEDv2 más de 0,003. La línea base para E2 sigue siendo `augment="rot90"`.

**Lectura conjunta de E1 y E1b:**
- Las rotaciones no múltiplos de 90° y la ampliación ×1,5 no aportan nada a 10.000 pasos.
- La reducción ×0,5 explica a la vez la ganancia en UDED-dev (+0,035 en E1) y la pérdida en BSDS (−0,012): sin ella, las dos desaparecen.
- La reducción aporta estructura fina y multiescala. El brazo de E3 (`full`, 30.000 pasos) comprobará si con más entrenamiento se conserva lo bueno sin perder BSDS.

### Prerregistro · E2, detalles fijados antes de entrenar con VOC (2026-12-12)

**Datos.** El archivo VOC Context preparado por RCF y PiDiNet (`mftp.mmcheng.net/…/PASCAL.tar.gz`) ya no existe (404). Se reconstruye desde las fuentes oficiales con una regla explícita (`pidi_voc.py`):
- **Anotaciones:** PASCAL-Context `trainval.tar.gz` (Stanford), comprobado con el SHA-1 publicado (`e1375777…`). Son 10.103 mapas de 459 clases, sin píxeles sin etiquetar.
- **Imágenes:** PASCAL VOC 2010 trainval, servidor oficial de Oxford, bytes JPEG originales. Su SHA-256 se registra al construir el paquete.
- **Regla de borde:** un píxel es borde si su etiqueta difiere de la del vecino derecho o la del inferior. El resultado es un borde de 1 px, con densidad media 0,0168 (BSDS train: 0,0205).
- **Exclusiones:** las 3 imágenes de UDED (2008_002622, 2009_003829, 2010_002838). Quedan 10.100 imágenes.
- **Split congelado:** `splits/voc_context/train.jsonl`, con el hash de los bits de borde por imagen, independiente del codificador PNG. El paquete se construye una vez en Colab (CPU) y se comprueba bit a bit al construirlo y al cargarlo.
- **Imágenes con algún lado menor de 320 px** (658): se rellenan por reflexión y el relleno se ignora en la pérdida.

Diferencia con RCF: sus bordes VOC se obtuvieron con su propio procedimiento, no publicado en detalle. El nuestro es más simple, y por eso se documenta.

**Corridas** (Small sin cabeza fina, 10.000 pasos, AMP, semilla 0, `augment="rot90"`, la línea base del diag). BIPEDv2 se mantiene en el 50 % de los batches; la otra mitad se reparte entre VOC y BSDS:

| Corrida | BIPEDv2 | BSDS | VOC | VOC:BSDS |
|---|---|---|---|---|
| `small_voc11` | 0,50 | 0,25 | 0,25 | 1:1 |
| `small_voc12` | 0,50 | 0,333 | 0,167 | 1:2 |

**Regla de decisión:** la general. Objetivo BSDS val con ΔODS ≥ +0,003 e IC 95 % > 0; salvaguardas BIPEDv2 val y UDED-dev con caída máxima de 0,003; frente a `small_nocrisp/state_010000`. Se adopta como mucho una (la de mayor ΔODS en BSDS) y se informan las dos.

### Resultado de E2 (2026-12-12): las dos mezclas se rechazan

Colab gratis, T4, ~23 min por corrida (7,4 pasos/s). Paquete VOC verificado: 10.100 imágenes, VOC tar sha256 `1af4189c…`, paquete `335f0551…`.

| Corrida | BSDS val (Δ, IC 95 %) | BIPEDv2 val (Δ, IC 95 %) | UDED-dev (Δ, IC 95 %) |
|---|---|---|---|
| `small_voc11` (VOC:BSDS 1:1) | 0,7354 (−0,002, [−0,006, +0,003]) | 0,8555 (−0,001, [−0,004, +0,002]) | 0,7739 (+0,005, [−0,001, +0,012]) |
| `small_voc12` (VOC:BSDS 1:2) | 0,7358 (−0,001, [−0,005, +0,003]) | 0,8546 (−0,002, [−0,004, +0,000]) | 0,7679 (−0,001, [−0,009, +0,008]) |

**Decisión preregistrada:** ninguna mejora BSDS val; las salvaguardas se cumplen. VOC no entra en la receta. E3 se construye con `--e2-winner none`.

Observación (informativa): el AP de BSDS sube un poco (0,754 → 0,765). Con 10.000 pasos, VOC le quita a BSDS una parte de los batches sin compensarla. Su efecto con entrenamientos largos no se ha medido; de momento no hay presupuesto para ello.

### Prerregistro · E3, detalles (2026-12-12, antes de entrenar)

Receta: la línea base del diag (Small sin cabeza fina, BIPEDv2/BSDS 50/50, `rot90`, AMP, semilla 0), con **EMA 0,999** (ramp-up `(1+t)/(10+t)`). Los checkpoints guardan los pesos EMA, que son los que se evalúan.

| Corrida | Pasos | Aumento |
|---|---|---|
| `small_ema_10k` | 10.000 | rot90 |
| `small_ema_30k` | 30.000 | rot90 |
| `small_ema_30k_full` | 30.000 | full (brazo de E1) |
| `small_ema_60k` | 60.000 | rot90 |

**Reglas de decisión:**
1. **Longitud.** Cada corrida rot90 se compara con la línea base (`small_nocrisp/state_010000`) con la regla general. Entre las que pasen, se adopta la **más corta** cuyo ODS en BSDS val quede a menos de 0,003 de la mejor que pase (el coste de E4–E9 crece con la longitud). Si no pasa ninguna, se queda en 10.000 pasos sin EMA.
2. **EMA.** `small_ema_10k` frente a la línea base aísla el efecto de EMA. Si pasa la regla, la EMA se adopta.
3. **Brazo full.** `small_ema_30k_full` se compara con `small_ema_30k` (misma longitud y EMA) con la regla general. Si pasa, el aumento completo entra en la receta con esa longitud.

### Resultado de E3 (2026-12-12): las cuatro corridas se rechazan

Colab de pago, T4, 7,36 pasos/s (`full`: 6,69). La sesión se cortó de noche en el paso 34.250 de la corrida de 60k; se reanudó y terminó (hashes correctos). Comparación con el diag `small_nocrisp/state_010000` (bootstrap pareado, 1.000 remuestreos); el brazo `full` se compara con `small_ema_30k`.

| Corrida | BSDS val (Δ, IC 95 %) | BIPEDv2 val (Δ, IC 95 %) | UDED-dev (Δ, IC 95 %) |
|---|---|---|---|
| `small_ema_10k` | 0,7374 (+0,001, [−0,001, +0,002]) | 0,8559 (−0,001) | 0,7655 (−0,004, [−0,010, +0,001]) |
| `small_ema_30k` | 0,7358 (−0,001, [−0,007, +0,004]) | **0,8655 (+0,009, [+0,005, +0,015])** | 0,7480 (**−0,021**, [−0,031, −0,012]) |
| `small_ema_60k` | 0,7302 (−0,007, [−0,015, +0,001]) | **0,8676 (+0,011, [+0,004, +0,019])** | 0,7305 (**−0,039**, [−0,055, −0,025]) |
| `small_ema_30k_full` frente a `small_ema_30k` | 0,7402 (+0,004, [−0,003, +0,014]) | 0,8574 (−0,008, [−0,016, −0,002]) | 0,7818 (**+0,034**, [+0,012, +0,053]) |

**Decisiones preregistradas:**
- **Longitud:** ninguna pasa en BSDS val, así que se queda en 10.000 pasos.
- **EMA:** a 10k no aporta (+0,0005), así que no se adopta.
- **Brazo full:** no pasa, porque el IC de BSDS cruza el 0 y BIPEDv2 cae −0,008.

**Lectura** (informativa):
1. **BSDS está saturado** en ~0,737 con esta receta y 200 imágenes de entrenamiento. Entrenar más no lo mueve, y a 60k empieza a bajar.
2. **BIPEDv2 sí mejora con la longitud**, de forma significativa (+0,009 a 30k, +0,011 a 60k).
3. **Más pasos degradan mucho la generalización** (UDED −0,021 / −0,039): el modelo se especializa en el estilo de BIPED.
4. **El aumento completo compensa esa pérdida de generalización** (+0,034 en UDED a 30k). Frente a la línea base, `small_ema_30k_full` queda en BSDS 0,7402 (+0,003), BIPEDv2 0,8574 (+0,001) y UDED 0,7818 (+0,013). Es una comparación no preregistrada y no se adopta, pero apunta a la combinación de más longitud y aumento completo.
5. La distancia con PiDiNet-Small entrenado solo en BSDS (0,752 en el mismo split) sigue sin explicar. **Siguiente paso: auditar la receta** antes de E4.

### Auditoría de la receta (diagnóstico, 2026-12-12)

**Pregunta:** ¿por qué el Small se queda en 0,737 en BSDS val, cuando PiDiNet-Small entrenado solo con BSDS train da 0,752 (Tabla 3 del paper, mismo split, una escala)? Su línea base con convoluciones normales da 0,738, justo nuestro valor.

**Arquitectura revisada contra PiDiNet carv4:**
- los operadores cd/ad/rd/cv y su patrón por etapa;
- los bloques PDC (convolución en profundidad, ReLU, 1×1 y atajo);
- CDCM (dilataciones 5/7/9/11), CSAM y la fusión 1×1 iniciada a 0,25.

Todo coincide. Diferencias menores: entrada en [0, 1] sin normalizar con la media y la desviación de ImageNet, y la fusión supervisada dos veces sin cabeza fina. Por tanto, la auditoría mira la receta.

**Diferencias de receta con PiDiNet:**
- solo BSDS, frente a nuestra mezcla 50/50 con BIPED;
- aumento completo;
- ~270.000 imágenes completas vistas, frente a ~40.000 recortes de BSDS en 10.000 pasos;
- Adam con lr 0,005 y caída ×0,1 a 8/14 y a 12/14, frente a AdamW con 2e-3 y coseno;
- sin Tanimoto.

Es un diagnóstico: no adopta nada por sí mismo. Cualquier cambio de receta que salga de aquí se prerregistra y se valida con la regla general.

| Corrida | Datos | Aumento | Pérdida | Optimizador | Pasos | Qué aísla |
|---|---|---|---|---|---|---|
| `audit_bsds_rot90_10k` | solo BSDS | rot90 | BCE + 0,3 Tanimoto | AdamW 2e-3, coseno | 10k | El efecto de mezclar con BIPED (frente a la línea base) |
| `audit_pidinet_recipe_40k` | solo BSDS | full | BCE (como PiDiNet) | Adam 5e-3, escalonado | 40k | ¿Llega nuestro modelo a ~0,75 con la receta de PiDiNet? |
| `audit_ours_bsds_full_40k` | solo BSDS | full | BCE + 0,3 Tanimoto | AdamW 2e-3, coseno | 40k | Optimizador y pérdida, frente a la anterior |

**Interpretación fijada de antemano:**
- Si `audit_pidinet_recipe_40k` llega a ≥ 0,748 en BSDS val, la distancia era de receta, y la tercera corrida dice qué parte pesa más.
- Si se queda en ~0,737, se revisa el modelo (por ejemplo, la normalización de la entrada) antes de seguir.

**Resultado de la auditoría** (Colab T4, 3,6 h, salida `audit/output_20261212T174321Z`):
- ODS con el evaluador oficial.
- Δ e IC 95 % con bootstrap pareado (1.000 remuestreos) frente a la línea base `small_nocrisp/state_010000`: BSDS 0,7369, BIPEDv2 0,8565, UDED 0,769.

| Corrida | BSDS val | Δ BSDS [IC] | BIPEDv2 val | UDED-dev |
|---|---|---|---|---|
| `audit_bsds_rot90_10k` | 0,7417 | +0,005 [−0,003, +0,012] | 0,7764 | 0,7055 |
| `audit_ours_bsds_full_40k` | **0,7562** | **+0,019 [+0,011, +0,029]** | 0,7548 | 0,7117 |
| `audit_pidinet_recipe_40k` | 0,7102 | −0,027 [−0,037, −0,016] | 0,7810 | 0,7323 |

Comparación directa, nuestra receta frente a la de PiDiNet (ambas solo BSDS, `full`, 40k): +0,046 [+0,036, +0,056] en BSDS.

> **Comparación retirada (2026-12-21).** La copia de la receta de PiDiNet tenía un fallo nuestro. PiDiNet suma la BCE sobre los píxeles; `pidi_train.py` la promedia, pero `adam_step` mantuvo el L2 acoplado de Adam en 1e-4, que pasó a dominar el gradiente. Al final, el 85,0 % de los pesos de `audit_pidinet_recipe_40k` está por debajo de 1e-4 (0,0 % en `audit_ours_bsds_full_40k`). Ese 0,7102 no mide la receta de PiDiNet. Las corridas con AdamW, incluidas las finales, no están afectadas. Falta repetirla con `weight_decay=0`.

**Conclusiones:**
1. **El modelo no era el límite.** Con nuestra receta, solo BSDS, aumento completo y 40k pasos, el Small llega a 0,756 en BSDS val. Supera así a PiDiNet-Small entrenado solo con BSDS (0,752) y casi iguala a PiDiNet Normal (0,757), con 184K parámetros.
2. **La distancia era de receta:**
   - mezclar BIPED al 50 % le cuesta a BSDS unos 0,02;
   - doblar solo los batches de BSDS a 10k aporta poco (+0,005, IC cruza 0);
   - la ganancia viene de combinar solo BSDS, aumento completo y más pasos.
   - La auditoría no separa el aumento de la duración.
3. **(Retirada el 2026-12-21, ver el aviso anterior.)** ~~Tanimoto y AdamW con coseno no eran el problema.~~ Con nuestro modelo, la receta de PiDiNet trasladada (Adam 5e-3 escalonado, sin Tanimoto, entrada sin normalizar, recortes de 320) queda 0,046 por debajo. No es una réplica exacta de su entrenamiento: PiDiNet usa imágenes completas, normalización de ImageNet y otro batch efectivo.
4. **Hay que elegir.** Entrenar solo con BSDS hunde BIPEDv2 (−0,10) y el pseudo-test UDED (−0,06). La mezcla da un modelo general, y solo BSDS da el mejor número en BSDS.

**Consecuencia para el benchmark:** cada fila se entrena con la receta de su dataset, como hace la literatura (PiDiNet, TEED y DexiNed entrenan por dataset):
- fila BSDS: solo BSDS (más adelante con VOC), `full`, 40k o más;
- fila BIPED: su propia receta;
- el modelo general de la demo: la mezcla.

Las recetas por dataset se prerregistran antes de entrenarse.

### Recetas por dataset: R1 (prerregistro, 2026-12-12)

**Decisión:** cada fila del benchmark se entrena con la receta de su dataset, como en la literatura, y el modelo general (para la demo y el pseudo-test UDED) sigue con la mezcla. Todo es Small, sin cabeza fina, AdamW 2e-3 con coseno, 0,3 Tanimoto, 40.000 pasos y semilla 0.

| Corrida | Datos por batch | Aumento | Fila | Se compara con |
|---|---|---|---|---|
| `r_bsds_voc11_40k` | 50 % BSDS + 50 % VOC Context | full | BSDS | `audit_ours_bsds_full_40k` (0,7562) |
| `r_bsds_voc21_40k` | 2/3 BSDS + 1/3 VOC Context | full | BSDS | `audit_ours_bsds_full_40k` (0,7562) |
| `r_biped_40k` | 100 % BIPEDv2 | rot90 | BIPED | `e3/small_ema_60k` (0,8676, la mejor en BIPEDv2 val) |

La fila de BIPED usa `rot90` porque el aumento completo bajó BIPEDv2 en E1 y E1b.

**Regla:**
- Se adopta si ΔODS ≥ +0,003 en el val de su fila, con IC 95 % > 0 (bootstrap pareado, 1.000 remuestreos).
- En la fila de BSDS se adopta como mucho una de las dos: la de mayor ODS entre las que pasen.
- Los demás datasets se registran solo a título informativo. Una receta por dataset no necesita generalizar, eso lo cubre el modelo general.
- Si no pasa ninguna, la fila de BSDS queda con solo BSDS, full y 40k, y la de BIPED con la mezcla, 60k y EMA.

**Después (se prerregistra aparte):**
- E4–E8 se criban en la receta mezclada de 10k (26 min por corrida).
- Lo que pase se confirma en largo sobre la receta de cada fila.

**Resultado de R1** (Colab T4, salida `r1/output_20261213T053022Z`, checksums verificados). La voc21 se reanudó desde el paso 24.500 tras una desconexión. Bootstrap pareado de 1.000 remuestreos. Como fijaba el prerregistro, solo cuenta el val de la fila; los demás sets son informativos.

| Corrida | Fila | BSDS val | BIPEDv2 val | UDED-dev | Δ en su fila [IC 95 %] | Decisión |
|---|---|---|---|---|---|---|
| `audit_ours_bsds_full_40k` (referencia) | BSDS | 0,7562 | 0,7548 | 0,7117 | — | — |
| `r_bsds_voc11_40k` | BSDS | 0,7590 | 0,7702 | 0,7382 | +0,0028 [−0,0019, +0,0068] | rechazada |
| `r_bsds_voc21_40k` | BSDS | **0,7599** | 0,7689 | 0,7384 | **+0,0037 [+0,0001, +0,0068]** | **adoptada** (por muy poco) |
| `e3/small_ema_60k` (referencia) | BIPED | 0,7302 | 0,8676 | 0,7305 | — | — |
| `r_biped_40k` | BIPED | 0,6899 | **0,8756** | **0,8143** | **+0,0081 [+0,0048, +0,0115]** | **adoptada** |

**Notas:**
- `compare-train` marca `r_biped_40k` como "reject" porque aplica los guardas generales: BSDS baja −0,040. Por el prerregistro de R1, esos guardas no aplican a una receta por dataset, así que la decisión es adoptarla.
- La adopción de voc21 es justa: el límite inferior del IC es +0,0001. Se confirmará con semillas en E9.
- VOC aporta poco en BSDS (+0,003/+0,004), pero mejora con claridad BIPED (+0,014) y UDED (+0,027): hace el modelo más general.
- **Sorpresa:** entrenar solo con BIPED da el mejor UDED-dev hasta ahora, 0,814, frente a 0,769 de la mezcla de referencia y 0,804 de E1. UDED son 25 imágenes, así que hay que tomarlo con cautela. Aun así, sugiere que el modelo general debería apoyarse más en BIPED. Es una hipótesis para prerregistrar.

**Recetas adoptadas:**
- **Fila BSDS:** 2/3 BSDS + 1/3 VOC Context, `full`, 40k.
- **Fila BIPED:** solo BIPEDv2, `rot90`, 40k.
- El modelo general queda pendiente.

**Modelo general, decisión del 2026-12-13, sin corridas nuevas:**
- Se queda la receta mezclada (50 % BIPEDv2 + 50 % BSDS). Su duración y su aumento se fijan en E9.
- Se descartó una búsqueda específica (G1): tres modelos ya empatan en ~0,793 de media en los tres val, y otra ronda de comparaciones contra los mismos val inflaría las cifras sin dar garantías.
- El UDED alto de `r_biped_40k` queda como observación, no como receta.
- Siguiente bloque: cribado de E4–E8 sobre la receta mezclada de 10k.

### Cribado E4–E8, lote A: S1 (prerregistro, 2026-12-13)

Hay **una variante por idea**, para no inflar los val con muchas comparaciones. Todas usan la receta mezclada de 10k: Small sin cabeza fina, 50 % BIPEDv2 + 50 % BSDS, `rot90`, AdamW 2e-3 con coseno, 0,3 Tanimoto y semilla 0. Cada corrida se compara con el diag `small_nocrisp/state_010000` (BSDS 0,7369, BIPEDv2 0,8565, UDED 0,769) con la regla general.

| Corrida | Exp. | Cambio único |
|---|---|---|
| `s_e4_selfdistill` | E4 | EMA 0,999 más el término w(t)·BCE(final, prob. del EMA), con los pesos de clase de la etiqueta. w sube linealmente de 0 a 0,8. El checkpoint guarda los pesos EMA. |
| `s_e6_focal` | E6 | Focal híbrida en los 6 mapas: cada píxel × (0,5 + 0,5·(1 − p_t)²). Los difíciles conservan su peso RCF y los fáciles bajan a la mitad. |
| `s_e6_annotator` | E6 | BSDS con un anotador al azar por muestra (sus `Boundaries` del .mat, verificado por SHA-256), en lugar del consenso η = 0,3 con píxeles ignorados. |
| `s_e7_deepdilation` | E7 | CDCM + CSAM solo en las etapas 3–4. Las etapas 1–2 usan una salida lateral 1×1, que es más barata en CPU. |
| `s_e8_color` | E8 | Tallo de color oponente activado (`color_stem=True`). |

**Regla:**
- Se adopta si ΔODS ≥ +0,003 en BSDS val con IC 95 % > 0 (bootstrap pareado, 1.000 remuestreos), y ni BIPEDv2 val ni UDED-dev caen más de 0,003.
- **E7 tiene una regla propia:** se adopta si no empeora (ΔODS ≥ −0,003 en los tres sets) y reduce la latencia en CPU, que se mide en local.
- **E8 se juzga en UDED-dev**, como estaba previsto, con los mismos guardas en BSDS y BIPED.
- Las adoptadas pasan a la confirmación en largo, sobre la receta de cada fila. Si varias pasan, se combinan allí, no aquí.

### Cribado E4–E8, lote B: S2 (prerregistro, 2026-12-13)

Misma receta y misma regla que S1, con una variante por idea.

| Corrida | Exp. | Cambio único |
|---|---|---|
| `s_e6_labellift` | E6 | Label lift de TEED en versión de etiqueta dura: en BIPED es borde todo `gt > 25` (gt/255 > 0,1), en vez de `gt ≥ 128`. TEED hace `gt[gt > 0.1] += 0.2` sobre la etiqueta blanda. |
| `s_e5_diffusionedge` | E5 | Destilación offline: 0,4·BCE(final, mapa de DiffusionEdge), con los pesos de clase de la etiqueta y solo en píxeles válidos. |

**Maestro (E5):**
- DiffusionEdge (Ye et al., AAAI 2024, Apache-2.0), commit `b03617e8`, con sus checkpoints oficiales `bsds.pt` y `biped.pt` (release v1.1) y su `demo.py` en ventana deslizante, 1 paso de muestreo.
- Corre una sola vez en Colab, solo sobre las imágenes **train** congeladas (200 BSDS y 160 BIPEDv2).
- El pack `diffusionedge-teacher-v1.zip` guarda el SHA-256 de cada mapa y de los pesos, y rechaza mapas invertidos.

**Contaminación:** el checkpoint BIPED de DiffusionEdge se entrenó con el train oficial de BIPED, que incluye nuestras 40 imágenes de BIPEDv2 val. Su checkpoint BSDS pudo usar BSDS train+val; el paper no lo aclara. El alumno nunca ve esas imágenes, solo los mapas del maestro sobre nuestro train, así que la fuga sería indirecta. Aun así, una ganancia de E5 en BIPEDv2 val o en BSDS val se mira con cautela: **UDED-dev y los tests (E9) están limpios** y serán los que la confirmen. Se informará en el paper.

### Resultado de S1 (2026-12-13)

Colab T4, las 5 corridas completas (hashes y manifiesto de código `8bb1cdb83edd` verificados). Puntuado con `score-train s1 --last-only`. Decisión con `compare-train --target bsds_val` contra el diag `small_nocrisp/state_010000`, bootstrap pareado de 1.000 remuestreos (Δ ODS e IC 95 %).

| Corrida | BSDS val | BIPEDv2 val | UDED-dev | Decisión |
|---|---|---|---|---|
| base (diag) | 0,7369 | 0,8565 | 0,769 | — |
| `s_e4_selfdistill` | 0,7379 · +0,0010 [−0,0010, +0,0030] | 0,8559 · −0,0007 | 0,7663 · −0,0027 | rechazada: no llega a +0,003 |
| `s_e6_focal` | 0,7354 · −0,0015 [−0,0049, +0,0018] | 0,8561 · −0,0004 | 0,7620 · −0,0070 | rechazada |
| `s_e6_annotator` | 0,7334 · −0,0036 [−0,0082, +0,0010] | 0,8551 · −0,0015 | 0,7712 · +0,0022 | rechazada |
| `s_e7_deepdilation` | 0,7371 · +0,0002 [−0,0039, +0,0044] | 0,8582 · +0,0017 | 0,7544 · −0,0146 [−0,0271, −0,0037] | rechazada: UDED cae (no inferioridad falla) |
| `s_e8_color` | 0,7315 · −0,0054 [−0,0099, −0,0007] | 0,8509 · −0,0056 | 0,7602 · −0,0088 [−0,0148, −0,0020] | rechazada: empeora en UDED, su set objetivo |

**Latencia de E7** (CPU local, torch eager, 1 imagen, mediana de 3×15 pasadas alternadas, checkpoints reales): 0,83× la base con 1 hilo (320 y 512 px) y 0,77× con 6 hilos. Es un 17–23 % más rápida, pero la regla exige además no empeorar, y en UDED-dev cae −0,015 con el IC entero por debajo de 0. Se rechaza. Queda anotado como compromiso velocidad/calidad para el paper, no como receta.

**Lectura:**
- Ninguna idea del lote A mejora la receta de 10k. La pérdida, la etiqueta y el tallo actuales se quedan como están.
- E4 es la única con Δ positivo en BSDS, pero +0,001 está dentro del ruido.
- El tallo de color (E8) empeora en los tres sets: la versión gris de la entrada no es la limitación.
- Sigue S2 (label lift y DiffusionEdge). Lo que salga de ahí decide qué entra en la confirmación en largo.

### Resultado de S2 (2026-12-13)

Colab T4 (hashes y manifiesto `299acee42631` verificados). El primer intento del maestro falló porque el notebook usaba la copia no-EMA del checkpoint, que en `bsds.pt` solo guarda `scale_factor`. Se corrigió en `a5324ad` con `use_ema: True`, como hace el demo oficial. El zip de código no cambió.

El maestro generó 160 mapas BIPEDv2 y 200 BSDS, sin redimensionar y con los SHA-256 de los pesos guardados en el pack. Los mapas tienen media 0,025 y 0,022, y la fracción de píxeles blandos es de 0,03 en BIPED y 0,09 en BSDS: son mapas finos y casi binarios. `s_e6_labellift` se reanudó en el paso 4.250 tras una desconexión.

| Corrida | BSDS val | BIPEDv2 val | UDED-dev | Decisión |
|---|---|---|---|---|
| base (diag) | 0,7369 | 0,8565 | 0,769 | — |
| `s_e6_labellift` | 0,7372 · +0,0003 [−0,0014, +0,0022] | 0,8563 · −0,0002 | 0,7666 · −0,0024 | rechazada |
| `s_e5_diffusionedge` | 0,7345 · −0,0024 [−0,0050, +0,0006] | 0,8556 · −0,0009 | 0,7606 · −0,0084 [−0,0198, +0,0003] | rechazada |

**Cierre del cribado E4–E8:**
- Ninguna de las 7 variantes pasa la regla prerregistrada. La receta queda como estaba: pérdida RCF + 0,3 Tanimoto, consenso η = 0,3, sin destilación y con tallo gris.
- La posible contaminación de E5 no cambia nada, porque no hubo ganancia.
- No se reajustan estas ideas (otro peso, otro maestro, más pasos), para no sobreajustar a val. Quedan como resultados negativos para el paper.
- Las recetas por fila de R1 ya están confirmadas en largo (40k), así que no hace falta otra confirmación. Lo siguiente es E9.

## E9 · confirmación final (prerregistro, 2026-12-13)

Todo lo de esta sección queda fijado **antes** de entrenar. Nada se cambia después de ver resultados, y los tests se abren **una sola vez**.

### Entrenamiento

- **Datos:** train + validation, el protocolo de los baselines publicados. Son BSDS 300 (consenso η = 0,3) y BIPEDv2 200, que es el train oficial de BIPEDv2. El test nunca entra: `load_training_data` lo rechaza.
- **Común a todas las corridas:** sin cabeza fina, AdamW 2e-3 con coseno, 0,3 Tanimoto, lote 8, recorte 320, AMP y 40.000 pasos.
- **Solo se guarda el checkpoint final.** No hay val con el que elegir otro.
- **Nano y Base heredan las recetas del Small.** Se renuncia al ajuste de longitud por tamaño que permitía el plan: costaría corridas extra con val, y R1 ya mostró que de 20k a 40k el Small apenas cambia (0,759 → 0,760). Es una limitación que se declara.

| Fila | Receta (R1) | Tamaños × semillas | Paquete |
|---|---|---|---|
| BSDS | 2/3 BSDS + 1/3 VOC Context, aumento `full` | Nano ×3, Small ×3, Base ×2 | E9a (8 corridas, ~14 h, ~18 u) |
| BIPED | solo BIPEDv2, `rot90` | Nano ×3, Small ×3, Base ×2 | E9b |
| General | 50 % BIPEDv2 + 50 % BSDS, `rot90` (la receta del cribado) | Nano ×1, Small ×1 | E9b (10 corridas en total, ~16 h, ~21 u) |

- Las semillas 0, 1 y 2 siguen la regla del prerregistro de Kaggle: 3 en Nano y Small, 2 en Base.
- Dentro de cada paquete corre primero la semilla 0 de cada tamaño.
- Paquetes: E9a `2a40dabd3983` y E9b `7ae2a4cdab53`.
- `score-train` se niega a puntuar estos planes en val, porque ya han visto esas imágenes.

**Coste, igualado con el rival** (parámetros y GMAC a 1280×720, convoluciones reparametrizadas):

| Nuestro | Parámetros | GMAC | Rival | Parámetros | GMAC |
|---|---|---|---|---|---|
| Nano | 84.477 | 9,7 | PiDiNet-Tiny | 87.997 | 9,7 |
| Small | 183.763 | 20,2 | PiDiNet-Small | 189.043 | 20,2 |
| Base | 710.149 | 74,6 | PiDiNet | 720.709 | 74,6 |
| Nano | 84.477 | 9,7 | TEED | 58.910 | 6,4 |

### Rivales

Se usan los **checkpoints oficiales**, porque ya están entrenados con los mismos datos que nuestras filas:
- PiDiNet: BSDS train+val + VOC.
- TEED: el train de BIPEDv2, las mismas 200 imágenes.

**Desviación respecto a la tabla de experimentos.** Se elimina "competidores reentrenados". Reentrenar solo era necesario si sus datos diferían, y no difieren. Además, reentrenar con su código añade riesgo sin hacer la comparación más justa. Los checkpoints oficiales son su mejor versión publicada, lo que juega a su favor.

### Tests (se abren una vez, cuando E9a y E9b hayan terminado)

- **BSDS test** (200) y **BIPEDv2 test** (50): SEval, una escala, `maxDist` 0,0075, con el mismo evaluador validado (PiDiNet 0,808 frente a 0,807 del paper).
- **UDED-29:** UDED-30 sin la imagen 167062. Esa imagen es de BSDS val, y ahora es train para nosotros y para PiDiNet. Las tres de BSDS test siguen dentro. Se aplica igual a todos los modelos.
- El código de `score-test` y los mapas de los rivales se fijan y se commitean **antes** de puntuar nuestros modelos.

### Afirmaciones principales (4, declaradas ahora)

| # | Comparación | Test |
|---|---|---|
| A1 | Nano frente a PiDiNet-Tiny | BSDS |
| A2 | Small frente a PiDiNet-Small | BSDS |
| A3 | Base frente a PiDiNet | BSDS |
| A4 | Nano (fila BIPED) frente a TEED | BIPEDv2 |

**Cómo se calcula cada veredicto:**
- Δ = media del ODS de nuestras semillas − ODS del rival.
- El IC 95 % sale de un bootstrap pareado: 1.000 remuestreos de las imágenes del test, re-eligiendo en cada remuestreo el umbral ODS de cada semilla y del rival.

| Veredicto | Condición |
|---|---|
| **Supera** | IC entero > 0 |
| **Empate estadístico** | el IC contiene el 0 |
| **Pierde** | IC entero < 0 |

- Se informan siempre las semillas una a una y la desviación estándar.
- **Coste:** para todos los modelos se miden parámetros, GMAC y latencia en CPU con un mismo arnés en esta máquina (1280×720, convoluciones reparametrizadas, mediana tras calentamiento, 1 hilo y todos los hilos).
- **"Mejor compromiso"** solo se afirma si el veredicto no es "pierde" y la latencia es menor.

**Secundario** (se informa y no da veredicto): UDED-29 para todos los modelos, incluidos el general, PiDiNet y TEED. También Small y Base frente a TEED en BIPEDv2, que no están igualados en coste, y OIS, AP y AC.

### Qué se dirá en cada caso (fijado ahora)

- **Supera:** "PiDi-Edge X supera a Y en Z con el mismo coste", con Δ e IC.
- **Empate:** "PiDi-Edge X iguala a Y en Z", más la latencia si es menor. No se presenta como victoria.
- **Pierde:** se publica tal cual, con Δ e IC. El paper se apoya entonces en lo que sí se demostró: el benchmark justo, la auditoría de receta, los 7 negativos prerregistrados, el coste y UDED.

**No se hará** después de abrir los tests:
- tocar modelos, recetas o semillas;
- elegir la mejor semilla;
- cambiar el umbral o el `maxDist`;
- añadir multiescala solo donde convenga;
- reentrenar a un rival.

### Herramientas del test (fijadas antes de abrir, 2026-12-14)

- **`rival-maps --mode test`:** genera los mapas de PiDiNet-Tiny, PiDiNet-Small, PiDiNet y TEED en los tres tests. Cada rival usa su pipeline de test publicado. PiDiNet usa la imagen entera a una escala y su salida sigmoide. TEED sigue su `TestDataset` y su `save_image_batch_to_disk`: amplía ×1,5 si un lado mide menos de 512, redondea a múltiplo de 8, resta la media de cada dataset, aplica min-max por imagen y vuelve al tamaño original. En BIPEDv2 (1280×720) la imagen pasa sin cambios, igual que en `bench-teed` (0,859). Los hashes de los mapas y de los pesos quedan en `test/rival_maps_test.json`, que se commitea antes de puntuar. Generar estos mapas no puntúa nada.
- **`score-test --mode test`:** no arranca si el código de puntuación (`manage.py`, `pidi_eval.py`, `pidi_edge.py`, `pidi_train.py`, `pidi_data.py`), este README o el manifiesto de rivales tienen cambios sin commitear.
  - Escribe `test/OPENED.json` con el commit **antes** de leer cualquier etiqueta de test para nuestros modelos.
  - Se niega a correr una segunda vez. `--resume` solo termina una puntuación interrumpida con el mismo commit.
  - Puntúa los 18 checkpoints finales de E9 y los 4 rivales, con los conteos por imagen. Después calcula A1–A4 y S1–S2 con `multi_seed_bootstrap` (1.000 remuestreos, semilla 0) y escribe `test/results.json`.
  - **Alcance de la puntuación (decidido el 2026-12-15, antes de abrir):** cada modelo se puntúa solo en el test de su claim más UDED-29, que es lo prerregistrado. La fila BSDS y los 3 PiDiNet se puntúan en BSDS test + UDED-29. La fila BIPED y TEED, en BIPEDv2 test + UDED-29. El modelo general, solo en UDED-29. Los cruces (por ejemplo, la fila BSDS en BIPEDv2) no se puntúan. Así la puntuación tarda ~4 h en vez de ~8 h y no aparecen números fuera del prerregistro.
- **`score-test --mode rehearsal`:** es el mismo camino sobre val y UDED-dev con checkpoints del cribado. Sirve para comprobar el código sin tocar el test.
- **`latency`:** un solo arnés para los 7 modelos.
  - Entrada aleatoria fija de 1280×720 y convoluciones reparametrizadas o convertidas. Se mide forward + sigmoide.
  - 3 rondas de calentamiento y luego 20 rondas intercaladas entre modelos, para que la deriva térmica afecte a todos por igual. Se informan la mediana y los cuartiles.
  - **Aclaración:** "todos los hilos" significa los 6 núcleos físicos de esta máquina (Ryzen AI 5 340, 6 núcleos / 12 hilos), que es también el valor por defecto de PyTorch aquí. Con los 12 hilos lógicos la medida es más ruidosa.

## Resultado de E9 · tests abiertos una vez (2026-12-15)

**Entrenamiento.** E9a (fila BSDS, 8 corridas) y E9b (fila BIPED + general, 10 corridas): Colab T4, AMP, 40.000 pasos cada una, ~27,8 h de GPU en total (estimado como pasos ÷ pasos/s de cada corrida). Todas terminaron y se reanudaron bien tras las desconexiones. Hashes y manifiesto de código verificados con `fetch-colab` (E9a `output_20261214T160957Z`, E9b `output_20261215T115053Z`).

**Apertura.** `test/OPENED.json`: commit `0a3341b`, 2026-12-15 11:51 UTC. Se abrió una sola vez; la puntuación tardó 216 min (6 procesos, 6 hilos). Resultado completo en `test/results.json`.

**Comprobación de los rivales en el mismo arnés:** PiDiNet 0,8076 en BSDS test (paper 0,807; validación previa 0,808) y TEED 0,8592 en BIPEDv2 test (`bench-teed` 0,859). Los dos reproducen sus números de referencia.

### Afirmaciones principales

ODS, una escala, `maxDist` 0,0075. Δ = media de nuestras semillas − rival; IC 95 % por bootstrap pareado (1.000 remuestreos, umbral re-elegido).

| # | Nuestro (semillas) | Media ± DE | Rival | Δ [IC 95 %] | Veredicto |
|---|---|---|---|---|---|
| A1 | Nano BSDS (0,7805 / 0,7812 / 0,7787) | 0,7801 ± 0,0013 | PiDiNet-Tiny 0,7905 | −0,0103 [−0,0153, −0,0059] | **pierde** |
| A2 | Small BSDS (0,7861 / 0,7849 / 0,7850) | 0,7853 ± 0,0007 | PiDiNet-Small 0,7985 | −0,0131 [−0,0187, −0,0079] | **pierde** |
| A3 | Base BSDS (0,7947 / 0,7954) | 0,7951 ± 0,0005 | PiDiNet 0,8076 | −0,0125 [−0,0178, −0,0077] | **pierde** |
| A4 | Nano BIPED (0,8866 / 0,8855 / 0,8864) | 0,8862 ± 0,0006 | TEED 0,8592 | **+0,0270 [+0,0157, +0,0442]** | **supera** |

Según lo fijado: "PiDi-Edge Nano supera a TEED en BIPEDv2". El coste **no es igual**: Nano tiene 1,5× los GMAC de TEED (9,7 frente a 6,4) y es más lento en CPU (750 frente a 358 ms con 6 hilos), así que no se afirma "mejor compromiso". En BSDS, los tres tamaños pierden contra su PiDiNet por ~0,01–0,013 y se publica tal cual.

### Secundario (sin veredicto)

| | BIPEDv2 test (media) | Δ vs TEED [IC 95 %] |
|---|---|---|
| S1 · Small BIPED | 0,8915 ± 0,0006 | +0,0322 [+0,0202, +0,0493] |
| S2 · Base BIPED | 0,8981 ± 0,0004 | +0,0389 [+0,0257, +0,0607] |

**UDED-29** (ODS, media de semillas):

| Modelo | UDED-29 |
|---|---|
| TEED | **0,828** |
| Fila BIPED: Small / Nano / Base | 0,817 / 0,811 / 0,809 |
| General: Nano / Small (1 semilla) | 0,766 / 0,755 |
| Fila BSDS: Nano / Small / Base | 0,728 / 0,717 / 0,702 |
| PiDiNet-Tiny / Small / PiDiNet | 0,701 / 0,698 / 0,698 |

**Coste** (`test/latency.json`, CPU Ryzen AI 5 340, 1280×720, mediana de 20 rondas intercaladas):

| Modelo | Parámetros (convertido) | GMAC | 1 hilo | 6 hilos |
|---|---|---|---|---|
| PiDi-Edge Nano / PiDiNet-Tiny | 87.997 | 9,7 | 1.118 / 1.126 ms | 750 / 763 ms |
| PiDi-Edge Small / PiDiNet-Small | 189.043 | 20,2 | 1.704 / 1.744 ms | 1.018 / 1.025 ms |
| PiDi-Edge Base / PiDiNet | 720.709 | 74,6 | 4.979 / 4.973 ms | 2.457 / 2.483 ms |
| TEED | 58.910 | 6,4 | 810 ms | 358 ms |

**Corrección a la tabla de coste del prerregistro.** Nuestros modelos tienen exactamente la arquitectura de cada PiDiNet: 84.477 / 183.763 / 710.149 parámetros en forma de entrenamiento y 87.997 / 189.043 / 720.709 una vez convertidos (la conversión a convoluciones normales añade parámetros a las PDC `rd`). La tabla del prerregistro comparaba nuestra cifra de entrenamiento con la convertida de PiDiNet. El coste es idéntico, así que ningún veredicto cambia.

### Lectura

1. **Misma arquitectura, otra receta.** Con el coste idéntico, las diferencias con PiDiNet son solo de entrenamiento y datos.
2. **BSDS:** la receta de PiDiNet (BSDS aumentado + su VOC) sigue ~0,01 por delante. Nuestra VOC se reconstruyó con una regla propia porque el paquete original ya no existe; es la sospechosa principal, junto con el aumento y la mezcla que le aplicamos, el relleno negro del aumento y el entrenamiento a imagen completa. La normalización de entrada queda casi descartada: los filtros de la primera capa suman cero.
3. **BIPED:** nuestra receta por dataset (solo BIPEDv2, `rot90`, 40k) supera a TEED con holgura en los tres tamaños. Usa los mismos datos que TEED pero una red más grande y más lenta, así que la ganancia es de arquitectura y receta juntas; no se separaron (no entrenamos TEED con nuestra receta). Tampoco se ablacionó qué parte de la receta aporta.
4. **Generalización:** la fila BSDS generaliza a UDED mejor que PiDiNet (+0,02–0,03), y la fila BIPED queda cerca de TEED (−0,01–0,02), que fue diseñado con UDED como referencia.
5. **Límite declarado:** los números de BIPEDv2 de otros papers no se comparan directamente (versiones de etiquetas y protocolos distintos); solo TEED se midió en este arnés.

## Ola 1 · mejoras para la v2 (prerregistro, 2026-12-21)

Fijado **antes** de entrenar. Los tests oficiales están gastados y no se tocan: todo se decide en validación. Informe de partida: "Mejoras para PiDi Edge v2".

Todas las corridas son Small, solo train, 40.000 pasos y semilla 0. Cada una copia el plan de su control y cambia una cosa (`tests/test_pidi_wave1.py` lo comprueba clave a clave).

| Corrida | Control (ODS de su fila) | Único cambio | Regla |
|---|---|---|---|
| `w1_port_wd0` | `audit_pidinet_recipe_40k` (BSDS val 0,7102) | `weight_decay` 1e-4 → 0 | Comprobación: ≥ 0,745 en BSDS val indica que el fallo explicaba la caída |
| `w1_voc_official` | `r_bsds_voc21_40k` (0,7599) | VOC como en PiDiNet: original + volteo, 41,2 % y mezcla imagen a imagen | M |
| `w1_reflect` | `r_bsds_voc21_40k` (0,7599) | Fuera de la foto se ve su reflejo, no negro | M |
| `w1_selfdistill` | `r_bsds_voc21_40k` (0,7599) | Etiqueta = (1−w)·real + w·profesor en todas las salidas; w de 0 a 0,8 | M |
| `w1_slim` | `r_biped_40k` (BIPEDv2 val 0,8756; UDED-dev 0,8143) | Anchos 32-64-96-96, 8 canales laterales y CDCM de la etapa 1 a media resolución | N |

**Reglas** (bootstrap pareado, 1.000 remuestreos, `state_040000`):
- **M** (`compare-train --rule row`): Δ ≥ +0,003 en BSDS val y todo el IC 95 % por encima de 0. Como en R1, los otros sets son informativos.
- **N** (`compare-train --rule noninferior`): el límite inferior del IC en BIPEDv2 val queda por encima de −0,003 y UDED-dev no cae más de 0,003. Además, con los pesos entrenados, debe ser más rápido que Small en ONNX Runtime con 1 y con 6 hilos (mediana, 1280×720).
- Con una semilla **no se adopta nada**. Lo que pase va a la ola 4: semillas 1 y 2 de la corrida y de su control.
- Tres corridas se juzgan sobre las mismas 100 imágenes de BSDS val, que ya han decidido más de diez variantes. Se publican las cinco, pasen o no.

**Detalles fijados ahora:**
- **`w1_voc_official` cambia tres cosas de VOC a la vez**, a propósito. Si pasa, se separan después. Las etiquetas siguen siendo las nuestras.
- **`w1_reflect` usa reflejo y no recorte interior.** A escala 0,5 una foto de BSDS mide 240×160, así que no cabe un recorte de 320 sin relleno. Las etiquetas, los píxeles ignorados y los sorteos son idénticos a los del control; solo cambia lo que ve la red fuera de la foto. No corrige que a esa escala solo cuente el 32 % de los píxeles.
- **`w1_selfdistill`:** el profesor es la media móvil (0,9995) del alumno. Se puntúan los pesos del alumno, como en el control; los de la media se guardan y son informativos. Los pesos de clase y Tanimoto siguen con la etiqueta real. No incluye el aumento de imagen que el código de PEdger añade sin mencionarlo en el artículo.
- **`w1_slim`:** 132.585 parámetros y 14,41 GMAC, frente a 189.043 y 20,24. Es un paquete de tres cambios; el resultado no dirá cuál pesa más.
- **`w1_port_wd0`** conserva las demás diferencias con PiDiNet (recortes, lote, entrada en [0, 1], betas de Adam). No es una réplica exacta.

**Desviación declarada.** Al cerrar E4–E8 escribimos que esas ideas no se reajustarían. `w1_selfdistill` se aparta de ese compromiso. Motivo: E4 no reproducía el método, porque sumaba la señal del profesor a una sola salida en vez de reemplazar la etiqueta en todas, y duraba 10.000 pasos. Es el último intento: si no pasa, la idea se cierra.

**Diferencia de plataforma** (sustituido por la enmienda del 24 de diciembre, más abajo)**.** Los controles se entrenaron en Colab (T4) y la ola 1 corre en Kaggle (T4). Las versiones de software de cada corrida quedan en `environment*.json`. Los controles no se repiten; la ola 4 sí los entrena en la misma plataforma que el finalista.

**Orden de lanzamiento en Kaggle.** Cada paso se niega a seguir si falta el anterior:
1. `upload-code`: sube este código exacto al dataset privado.
2. `launch voc-pack`: en CPU y sin gastar cuota de GPU, descarga VOC 2010 y PASCAL-Context, comprueba que son los mismos archivos que usó el control y empaqueta los bordes. Las fotos no pasan por este PC.
3. `launch train-w1check` y `fetch-train w1check`: ensayo en Kaggle, las mismas nueve corridas con 300 pasos.
4. `launch train-w1`: entrena en dos T4 a la vez, un proceso por GPU.
5. `fetch-train w1`, `score-train w1 --last-only`, `speed-w1` y `decide-w1`.

### Enmienda del 2026-12-24 (antes de entrenar nada)

Al auditar la medición aparecieron tres problemas del texto del 21 de diciembre. Se corrigen aquí, antes de lanzar. **Donde esta enmienda contradice lo anterior, manda la enmienda.** Los cinco cambios que se prueban siguen siendo los mismos.

**1. Los controles se entrenan otra vez, en la misma sesión de Kaggle.** Los antiguos salieron de Colab con otras versiones (torch 2.14.1 y cuDNN 9.29; en Kaggle, torch 2.11.0 y cuDNN 9.27) y `r_bsds_voc21_40k` se interrumpió y reanudó. Comparar contra ellos mezclaría la mejora con el cambio de plataforma. Se añaden cuatro corridas: `c_bsds_s0` y `c_bsds_s1` (copia de `r_bsds_voc21_40k`, semillas 0 y 1), `c_biped_s0` y `c_biped_s1` (copia de `r_biped_40k`). Total: nueve corridas. `w1_port_wd0` no necesita control nuevo porque su umbral es absoluto.

**2. Contra qué se compara.** Δ = ODS del candidato − media de sus dos controles de Kaggle. El bootstrap sortea las mismas fotos para los tres y vuelve a elegir el umbral de cada uno.
- **Regla M:** no cambia (Δ ≥ +0,003 en BSDS val y todo el IC por encima de 0). Si los dos controles difieren entre sí más de 0,003, un «no pasa» se informa como **no decidido**.
- **Regla N:** el margen pasa de 0,003 a **0,005**, tanto para el límite inferior del IC en BIPEDv2 val como para la caída en UDED-dev. Motivo: el IC entre modelos parecidos mide ±0,0036 a ±0,0065 en BIPEDv2 val, así que con 0,003 un modelo *idéntico* al control pasaría solo un 20 % de las veces. Con 0,005 pasa cerca del 50 %, y uno que pierda 0,005 de verdad, un 2 %. `decide-w1` publica también qué habría dicho la regla antigua. La exigencia de velocidad no cambia.

**3. Lo que estas reglas pueden y no pueden ver** (simulado con el ruido medido entre semillas y entre fotos):

| Mejora real en BSDS val | Probabilidad de pasar la regla M |
|---|---|
| 0 (falso positivo) | 6 % |
| +0,003 | 44 % |
| +0,005 | 79 % |
| +0,008 | 99 % |

Son tres candidatos con regla M y comparten controles, así que la probabilidad de que alguno pase por suerte es mayor que ese 6 % (hasta un 17 % si fueran independientes). Por eso una semilla sigue sin adoptar nada. «No pasa» tampoco significa «no sirve»: una mejora de +0,003 se escapa más de la mitad de las veces.

**Se informa siempre:** la diferencia entre semillas del control y la diferencia Kaggle − Colab de la misma receta y semilla.

**Seguros del lanzamiento.** `launch train-w1` se niega si quedan menos de 10 h de cuota, si el ensayo de este código exacto no pasó o si proyecta más de 10 h por carril. El kernel se detiene si la máquina no tiene dos GPU. Cada carril empieza por un control. `decide-w1` no decide nada si falta alguna corrida o falla algún hash.

**Comprobado antes de lanzar.** El código actual reproduce bit a bit los primeros pasos de los tres controles entrenados con el código antiguo. Al volver a puntuar los tres controles antiguos (5 fotos de cada set de validación) salen los mismos conteos.

### Resultado de la ola 1 (2026-12-26)

Nueve de nueve corridas completas (T4x2, 8,54 h, hashes correctos). Salida: `train/w1/output_20261226T153306Z`; veredictos en `decision_w1.json`. **Con una semilla no se adopta nada.**

| Corrida | Set que decide | Δ [IC 95 %] | Veredicto |
|---|---|---|---|
| `w1_port_wd0` | BSDS val | ODS 0,7606 (umbral 0,745; antes 0,7102) | comprobado: el fallo era nuestro `weight_decay` |
| `w1_voc_official` | BSDS val | +0,0022 [−0,0010, +0,0057] | no pasa |
| `w1_reflect` | BSDS val | −0,0015 [−0,0051, +0,0019] | no pasa |
| `w1_selfdistill` | BSDS val | −0,0043 [−0,0074, −0,0014] | no pasa y empeora; la idea se cierra |
| `w1_slim` | BIPEDv2 val | −0,0031 [−0,0050, −0,0012]; UDED-dev −0,0007 | **pasa por el límite**; con la regla del 21 de diciembre no pasaba |

- **Ruido:** entre semillas del control, +0,0009 en BSDS val y +0,0004 en BIPEDv2 val. Kaggle − Colab, −0,0007 y +0,0010. Los controles son estables, así que los «no pasa» no quedan como «no decidido».
- **Velocidad de `w1_slim`** (ONNX Runtime, 1280×720, pesos entrenados, mediana): 905 ms frente a 1.806 con 1 hilo y 367 frente a 677 con 6.
- **El pase de `w1_slim` es frágil.** El límite inferior es −0,004997 y el margen −0,005. Al repetir el bootstrap con 20 sorteos distintos (diagnóstico posterior, no cambia el veredicto) solo pasa en 8; con los 20.000 remuestreos juntos el límite es −0,00502. Además, todo el intervalo está por debajo de 0: la pérdida de precisión existe, aunque es pequeña.
- **Receta de PiDiNet corregida (exploratorio, sin regla previa).** Solo con BSDS llega a 0,7606, frente a 0,7562 de nuestra receta solo con BSDS (`audit_ours_bsds_full_40k`, entrenada en Colab): +0,0043 [−0,0009, +0,0094]. No hay base para decir que nuestra receta es mejor en BSDS.
