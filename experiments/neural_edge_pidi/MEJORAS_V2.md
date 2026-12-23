# Arregla los datos antes de rediseñar PiDi-Edge

> Informe de investigación del 2026-12-21. Es el punto de partida de la ola 1, que está preparada y sin lanzar (`README.md`, sección "Ola 1"). Las mediciones propias están en `local_measurements/`.

PiDi-Edge puede mejorar sin inventar una red nueva: con la misma arquitectura que PiDiNet perdemos unas 0,01 de ODS en BSDS500, así que esa distancia es de entrenamiento y datos. (ODS es la nota F, de 0 a 1, usando un único umbral para todo el dataset; más alto es mejor.) **Lo siguiente son cuatro cosas.** Primero, repetir la receta de PiDiNet con nuestro fallo corregido, porque la comparación que teníamos no vale. Segundo, corregir cómo usamos PASCAL VOC (las 10.000 fotos extra) y quitar los bordes negros del aumento de datos: son los dos sospechosos principales. Tercero, probar bien la autodestilación, es decir, que la red aprenda también de una copia promediada de sí misma. Cuarto, entrenar un Small más estrecho, con un 30 % menos de parámetros y la mitad de tiempo en una prueba de velocidad con pesos aleatorios. Todo cabe en una primera ola de **unas 9 horas de GPU T4**. Ninguna mejora está garantizada: a cada una de esas mejoras le damos un 30-40 % de probabilidad, y es una estimación nuestra. Los tests oficiales de BSDS500 y BIPEDv2 ya están gastados, así que todo se decide en validación y cualquier afirmación pública nueva necesita un test sin abrir.

## En igualdad de condiciones ganamos a TEED en BIPEDv2 y perdemos con PiDiNet en BSDS

Solo se pueden ordenar modelos medidos con el mismo evaluador. Esta tabla cumple esa condición: pesos oficiales de los rivales, una sola escala, NMS (adelgazar cada borde a una línea) y la tolerancia estándar de 0,0075 de la diagonal. El IC 95 % sale de un *bootstrap pareado*: se repite la comparación 1.000 veces re-sorteando las mismas imágenes para ambos modelos.

**Tabla A. Medido por nosotros (test, media de 3 semillas; 2 en Base)**

| Test | PiDi-Edge | Rival | Diferencia [IC 95 %] | Resultado |
|---|---|---|---|---|
| BSDS500 | Nano 0,7801 | PiDiNet-Tiny 0,7905 | −0,0103 [−0,0153, −0,0059] | Pierde |
| BSDS500 | Small 0,7853 | PiDiNet-Small 0,7985 | −0,0131 [−0,0187, −0,0079] | Pierde |
| BSDS500 | Base 0,7951 | PiDiNet 0,8076 | −0,0125 [−0,0178, −0,0077] | Pierde |
| BIPEDv2 | Nano 0,8862 | TEED 0,8592 | +0,0270 [+0,0157, +0,0442] | Gana, a mayor coste |
| BIPEDv2 | Small 0,8915 | TEED 0,8592 | +0,0322 [+0,0202, +0,0493] | Gana, a mayor coste |
| BIPEDv2 | Base 0,8981 | TEED 0,8592 | +0,0389 [+0,0257, +0,0607] | Gana, a mayor coste |
| UDED-29 (entrenado en BIPED) | Nano 0,8111 / Small 0,8172 / Base 0,8089 | TEED 0,8282 | −0,017 / −0,011 / −0,019 (sin IC) | Por debajo; comparación asimétrica |

El coste en GMAC (miles de millones de multiplicaciones por imagen de 1280×720) es idéntico al de cada PiDiNet: 9,7, 20,2 y 74,6. TEED usa 6,4 GMAC y 58.900 parámetros.

**Tabla B. Declarado por otros. No es un ranking y no se mezcla con la tabla A**

| Modelo | Parámetros | ODS declarado | Por qué no es comparable | ¿Pesos públicos? |
|---|---|---|---|---|
| [PEdger++](https://arxiv.org/html/2508.11961v1) | 315K / 487K / 716K | BSDS+VOC 0,819 / 0,828 / 0,835 | Sin semillas ni intervalos | No |
| [PEdger](https://arxiv.org/html/2508.11961v1) | 734K | BSDS+VOC 0,821 | Igual | [Sí](https://github.com/ForawardStar/PEdger) |
| [XYW-Net](https://github.com/PXinTao/XYW-Net) | ~0,8M | BSDS [0,812](https://raw.githubusercontent.com/PXinTao/XYW-Net/main/Matlab_results/BSDS500/eval_bdry.txt); BIPED [0,887](https://raw.githubusercontent.com/PXinTao/XYW-Net/main/Matlab_results/BIPED/eval_bdry.txt) | Datos y versión de etiquetas sin verificar. Un tercero la reentrena y da [0,899 en BIPEDv2, sin NMS](https://arxiv.org/html/2504.15770v1) | Solo BSDS |
| [UHNet / UHNet-M](https://arxiv.org/html/2408.04258) | 42K / 233K | BSDS 0,784 / 0,793; BIPED 0,882 / 0,889 | No dice qué versión de BIPED usa; su repositorio da error 404 | No |
| [CPD-Net Tiny](https://arxiv.org/html/2409.04272) | 0,63M | BSDS sin VOC 0,775 | Otros datos de entrenamiento | No |
| [LED-Net](https://xiaochenyuan.netlify.app/publication/ji-led-2025) | 50K | UDED 0,839 | Solo pudimos leer el resumen | No encontrados |
| [PiDiNet Tiny-L / Small / Normal reentrenados en BIPED](https://arxiv.org/html/2308.06468) | 73K / 184K / 710K | UDED 0,821 / 0,821 / 0,812 | Lo miden los autores de TEED | No |
| [BCNet](https://github.com/StarkLuo/BCNet) (2026) | Tiny ≤ ~0,24M, inferido del tamaño del archivo | El resumen no da ODS | Artículo de pago | **Sí, MIT** |
| [BVRF-Net](https://api.openalex.org/works/doi:10.1109/tcsvt.2026.3666481) (2026) | 0,358M | El resumen no da ODS | Artículo de pago | No encontrados |

**Podemos afirmar** que Nano supera a los pesos oficiales de TEED en BIPEDv2 con 1,5 veces sus GMAC. También que pasar Nano de PyTorch a ONNX Runtime (un motor de inferencia más rápido) divide su tiempo por 2,3 con 6 hilos: de 693 a 297 ms, sin cambio apreciable de ODS en validación (medido en Small y en un Nano de diagnóstico).

**No podemos afirmar** cuatro cosas. No somos "el mejor de menos de 1M en BIPEDv2", porque el 0,899 de XYW-Net sigue sin contrastar. No generalizamos mejor que TEED. No somos los primeros en usar intervalos ([ya hay un caso en 2026](https://arxiv.org/html/2610.38530)) ni semillas ([SynShapes entrena TEED con tres](https://vision-cidis.github.io/SynShapes/)). Y **no somos más rápidos que TEED**. En PyTorch, TEED tarda la mitad que Nano (347 frente a 693 ms). En ONNX Runtime parece lo contrario (507 frente a 297 ms), pero 214 ms de TEED se van en una operación que no hace nada, `PixelShuffle(1)`. Restándola, empatan con 6 hilos y TEED gana con uno; es una resta, no una medición.

La forma barata de ampliar la tabla A es volver a puntuar pesos públicos: [LDC](https://github.com/xavysp/LDC) y [DexiNed](https://github.com/xavysp/DexiNed) en BIPEDv2 y UDED, y XYW-Net, PEdger y BCNet-Tiny donde corresponda. No gasta tests, porque no ajusta nuestros modelos. Conviene publicar los parámetros de NMS: el autor de TEED [recomienda otros](https://github.com/xavysp/TEED/issues/21) y dice que cambian bastante el ODS de DexiNed.

## La mejora más creíble está en los datos; la arquitectura da milésimas

### Entrenamiento: VOC nos aporta cinco veces menos que a PiDiNet

En validación de BSDS, añadir VOC sube a PiDiNet de [0,757 a 0,776](https://ar5iv.labs.arxiv.org/html/2108.07009), es decir, **+0,019**. A nuestro Small lo sube de 0,7562 a 0,7599, **+0,004**. Los tamaños no coinciden, así que es una pista fuerte y no una prueba. Hay tres diferencias concretas. PiDiNet usa VOC [solo en original y volteado](https://github.com/hellozhuo/pidinet/blob/master/data/BSDS500/bsds_pascal_train_pair.lst); nosotros la giramos y escalamos. VOC es el 41 % de sus datos, mezclado foto a foto; en los nuestros es el 33 %, en lotes separados. Y sus etiquetas vienen de un archivo que ya no está en su enlace original.

El segundo sospechoso es el relleno negro que aparece al girar o encoger. A escala 0,5, **solo el 32 % de los píxeles del recorte cuenta para aprender**, y el negro crea contrastes falsos. El protocolo original [recorta el mayor rectángulo sin relleno](https://arxiv.org/pdf/1504.06375).

La alternativa de entrenamiento con mejor evidencia es la autodestilación de PEdger++: el profesor promediado, por sí solo, sube el ODS de [0,811 a 0,828 con VOC](https://arxiv.org/html/2508.11961v1). Nuestra prueba anterior dio +0,001, pero no era fiel: sumaba la señal del profesor a una sola salida, cuando PEdger **reemplaza la etiqueta en todas**, y duró mucho menos. Tampoco hay que creer su cifra entera, porque no da semillas y [su código](https://github.com/ForawardStar/PEdger/blob/HEAD/main.py) incluye un aumento de imagen que el artículo no menciona. La otra opción es usar nuestro Base como profesor de Nano. Hay 0,015 de margen entre ambos en BSDS, pero no encontramos precedentes en bordes por debajo de 1M.

### Menos parámetros: el peso y el tiempo están en sitios distintos

Las etapas 3 y 4 guardan el 75 % de los parámetros. En cambio, solo la salida lateral de la etapa 1 (un mapa de bordes intermedio, a resolución completa) consume el **26 % de los GMAC de Small**. Por eso el candidato cambia dos sitios. Usa anchos 32-64-96-96 en vez de 30-60-120-120. Y calcula a media resolución el CDCM de la etapa 1, el bloque de convoluciones dilatadas que mira el contexto lejano. Resultado: **132.585 parámetros (−30 %) y 14,4 GMAC (−29 %)**.

Con pesos aleatorios tarda 271 ms en ONNX Runtime, frente a 529 ms de Small. Eso solo prueba velocidad, nunca precisión. La ganancia supera a la de los GMAC, y la explicación probable es que ONNX Runtime [trabaja en bloques de canales](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.29.0/onnxruntime/core/optimizer/nchwc_transformer.cc): 32 encaja y 30 no.

La salida de la etapa 1 quizá sobre entera. Al quitarla sin reentrenar, BSDS cambia +0,0001 [−0,0005, +0,0006] y BIPEDv2 pierde 0,0028 [−0,0044, −0,0012]. Reentrenar podría recuperar esa pérdida. Si nada de esto funciona, queda un ahorro menor: cambiar el atajo de la etapa 4 por una identidad, un 7,7 % menos de parámetros en Small.

### Arquitectura: mezclar convoluciones es lo único gratis al desplegar

PiDiNet asigna a cada capa un solo tipo de convolución de diferencias (filtros que comparan píxeles vecinos). La alternativa es entrenar cada capa con una mezcla de tipos y luego fundirla en una convolución normal, **sin coste final**. En detección de objetos salientes, la mezcla [supera a PiDiNet en las 18 comparaciones](https://arxiv.org/html/2507.01182). Pero en redes estrechas, varias ramas normales ganan casi lo mismo. Sin ese control no sabríamos si el mérito es de las diferencias.

Un camino que baje contexto de las etapas profundas a las primeras queda en reserva: a tamaño parecido aporta [+0,003](https://arxiv.org/html/2409.04272), nivel de ruido. No cuentes con el +0,023 de [FINED](https://arxiv.org/pdf/2012.08392): es supervisar las salidas intermedias, y ya lo hacemos.

### Métodos clásicos: sirven como señal de entrenamiento, no como filtros fijos

Cambiar la primera capa por filtros clásicos (Gabor o derivadas de gaussiana) apenas ahorra: son 810 parámetros, el 0,4 % de Small, y esa capa ya es una diferencia central. Lo aprovechable es la idea de los detectores Pb: [tratar bien la textura](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/papers/mfm-pami-boundary.pdf). Se traduce en una pérdida que castiga las respuestas en zonas de textura y deja un margen alrededor de los bordes. En [CATS](https://arxiv.org/pdf/2011.09808), un solo término da entre +0,002 y +0,006; en [EBT](https://arxiv.org/html/2507.06569), con NMS, el efecto va de −0,005 a +0,010 según la red. Coste al desplegar: cero.

Una base de filtros por canal dentro del CDCM ahorraría 18.400 parámetros y 5,6 GMAC en Small, pero su efecto en bordes es solo hipótesis. Agrupar regiones (OWT-UCM) aporta [entre 0 y +0,01 en detectores antiguos](https://ar5iv.labs.arxiv.org/html/1412.4181) y es caro en CPU.

## Diez experimentos en olas de unas 10 horas

Cada corrida cambia una cosa y se compara con un *control*, el mismo entrenamiento sin el cambio. Usamos dos reglas:

| Regla | Para qué | Condición en validación |
|---|---|---|
| **M** (mejora) | Subir ODS | Δ ≥ +0,003 y todo el IC 95 % por encima de 0 |
| **N** (no inferioridad) | Abaratar sin empeorar | El límite inferior del IC queda por encima de −0,003 |

El *falsador* es el resultado que nos haría abandonar la idea. Salvo el 10, que entrena Nano, todo es Small, con 40.000 pasos y semilla 0. Las horas y probabilidades son **estimaciones nuestras**. UDED-dev (25 imágenes) solo actúa como alarma: salta si el ODS cae más de 0,003, porque su intervalo es demasiado ancho para demostrar nada. La regla N también es exigente: con los intervalos habituales de BIPEDv2, de ±0,003, solo pasa un modelo que casi empate.

| Orden | Único cambio | Control y valor | Horas T4 | Prob. | Regla de decisión | Falsador |
|---|---|---|---|---|---|---|
| **Ola 1** | | | **9,0** | | | |
| 1 | Receta de PiDiNet con `weight_decay=0` en `adam_step`. **Comprobación, no mejora** | Copia rota 0,7102; nuestra receta 0,7562 (BSDS val, sin VOC) | 1,7 | 75 % | ≥ 0,745: el fallo explicaba la caída | < 0,745: quedan más errores en la copia |
| 2 | VOC a la manera oficial: original + volteo, 41 %, mezclada por foto | 0,7599 (BSDS val) | 1,7 | 40 % | M | Δ < +0,003: ni la geometría ni la mezcla son la causa |
| 3 | Aumento sin relleno negro (recorte interior o reflejo) | 0,7599 | 1,7 | 35 % | M | Δ < +0,003: el negro no cuesta ODS |
| 4 | Autodestilación fiel: etiqueta = (1−w)·real + w·profesor, w de 0 a 0,8, en todas las salidas | 0,7599 | 2,2 | 35 % | M | Δ < +0,003: se cierra la idea |
| 5 | Small estrecho 32-64-96-96, con salidas laterales de 8 canales y CDCM de etapa 1 a media resolución (un paquete) | 0,8756 (BIPEDv2 val); 0,8143 (UDED-dev) | 1,7 | 30 % | N, sin alarma y más rápido con pesos reales | Falla N o salta la alarma |
| **Ola 2** | | | **8,5** | | | |
| 6 | Entrenar sin la salida lateral de la etapa 1 | 0,8756; 0,8143 | 1,7 | 35 % | N, sin alarma | Pierde como al quitarla sin reentrenar |
| 7 | Mezcla de convoluciones de diferencias; segundo brazo con ramas normales | 0,7599, más el brazo de ramas normales | 3,4 | 20 % | M frente al control; para atribuirlo a las diferencias, M también frente a las ramas normales | Empata con las ramas normales: el mérito no es de las diferencias |
| 8 | Pérdida que penaliza la textura | 0,7599 | 1,7 | 20 % | M | Δ < +0,003 |
| 9 | BIPED con un tercio de recortes a escala 0,5 | 0,8143 (UDED-dev); 0,8756 (BIPEDv2 val) | 1,7 | 35 % | M en UDED-dev y BIPEDv2 no cae más de 0,003 | UDED-dev no sube: la ganancia previa venía de BSDS |
| **Ola 3** | | | **7,7-8,7** | | | |
| 10 | Base enseña a Nano sobre el mismo recorte | Nano sin profesor: **aún no existe**, se entrena aquí | 6-7 | 40 % | M | Δ < +0,003: no se alarga a 80.000 pasos |
| 11 | Combinar 2 y 3, si alguno promete | 0,7599 | 1,7 | — | M | No supera al mejor de los dos |
| **Ola 4** | Semillas 1 y 2 del finalista y de su control | Control con la misma semilla | **6,8 por finalista** | — | La regla se mantiene con 3 semillas | El efecto desaparece |

Las tres primeras olas suman **25-26 horas**; con un finalista confirmado, unas 32-33. El experimento 2 cambia tres cosas de VOC a propósito: primero se comprueba si importa y solo entonces se separan. En el 10, el Base debe entrenarse sin las imágenes de validación, porque los Base finales ya las vieron. Si fallan 2 y 3, el siguiente paso es reetiquetar VOC con un modelo entrenado solo en BSDS (~2 h) o acumular tres lotes por paso (~5 h).

Dos avisos estadísticos. Con una semilla, estimamos que la regla M detecta una mejora real de +0,005 el 83 % de las veces, pero una de +0,003 solo el 42 %: **un rechazo no demuestra que la idea no sirva**. Y las 100 imágenes de validación de BSDS ya han juzgado más de diez variantes, así que alguna pasará por suerte. Por eso nada entra en la receta sin la ola 4. Además, al cerrar el cribado anterior escribimos que no reajustaríamos las ideas rechazadas. Repetir la autodestilación **se aparta de ese compromiso**; lo justifica que la primera prueba no reproducía el método, y hay que declararlo antes de lanzarla.

## Lo que no merece más GPU

| Idea | Motivo |
|---|---|
| INT8 (pesos de 8 bits) con los anchos actuales | Nano es 1,47 veces más lento con 6 hilos y pierde hasta 0,039 en UDED-dev; solo encoge el archivo |
| Inhibición del entorno como posproceso | Las seis configuraciones empeoran BSDS val |
| Mejorar la orientación en el NMS | Incluso con la orientación de las etiquetas reales pierde 0,006 en BSDS y 0,004 en BIPEDv2 |
| Podar canales sin reentrenar | Quitar el 10 % menos útil ya cuesta 0,004-0,006 |
| Reducir la entrada a 0,75× | UDED-dev cae 0,042 |
| Convoluciones 1×1 en grupos | No ahorran tiempo en la prueba de velocidad |
| Quitar CDCM y CSAM (atención por píxel) de las etapas 1 y 2 | UDED-dev cae 0,015 |
| Destilar DiffusionEdge con mapas guardados | No pasó la regla; sus mapas son casi binarios y añaden poco a la etiqueta |
| Pérdida focal híbrida | −0,0015, con IC que cruza 0 |
| Un anotador al azar por paso | −0,0036: convierte en fondo los bordes de los demás |
| Promediar pesos sin profesor | +0,0005; sale gratis dentro del experimento 4 |
| Subir las etiquetas de BIPED, como TEED | ±0,0002 en BIPEDv2 val |
| Entrada en colores oponentes | Peor en los tres conjuntos |
| Cabeza de refinado para bordes nítidos | El ODS con NMS no refleja su beneficio |
| Entrenar 60.000 pasos | BSDS ya se estanca entre 20.000 y 40.000 |
| Copiar el auxiliar de FINED | Ya tenemos esa supervisión |
| Preentrenar con ImageNet | Rompe la comparación "desde cero"; necesitaría otra fila |

## Cuatro errores nuestros que hay que corregir por escrito

**La copia de PiDiNet estaba rota.** PiDiNet [suma el error de todos los píxeles](https://github.com/hellozhuo/pidinet/blob/master/utils.py#L150-L151) y nosotros lo promediamos, pero mantuvimos igual el `weight_decay`, la fuerza que empuja los pesos hacia cero. Esa fuerza pasó a dominar y dejó **el 85 % de los pesos prácticamente en cero**. La afirmación de que nuestra receta supera a la suya por +0,046 queda **retirada**. Los modelos publicados usan otro optimizador, AdamW, y no están afectados.

**UDED no era un test tan limpio como dábamos a entender.** No entrenamos con ninguna de sus imágenes, pero 25 de las 29 nos sirvieron de guarda durante el desarrollo. Además, la [lista de entrenamiento de PiDiNet](https://github.com/hellozhuo/pidinet/blob/master/data/BSDS500/bsds_pascal_train_pair.lst) contiene 3.

**En UDED, TEED juega con ventaja.** Su código oficial amplía 1,5 veces las imágenes con un lado menor de 512 píxeles, y el nuestro no. Afecta a 18 de las 25 de UDED-dev. Al ampliar todas, nuestro Small sube +0,022 [+0,002, +0,038], a 2,25 veces el coste. No demuestra que ganaríamos: falta medir ambos modelos con y sin la misma regla.

**El evaluador de BSDS admite dos respuestas.** Con varios anotadores hay más de una forma válida de emparejar píxeles. Con los mismos mapas obtenemos 0,7599 o 0,7635, **0,0036 de diferencia, más que nuestro umbral de decisión**. El evaluador del proyecto reproduce los seis ODS publicados de PiDiNet con ±0,0015, así que lo mantenemos, siempre el mismo en ambos lados. Diferencias de pocas milésimas con cifras de otros artículos no significan nada.

## Límites y decisiones abiertas

Las mediciones locales usan un solo modelo por tamaño, y el Nano de esas pruebas es uno de diagnóstico, no el final. Los experimentos 2 y 3 necesitan código nuevo, y el 1, exponer `weight_decay` en la configuración. La búsqueda de rivales de 2026 topó con artículos de pago.

| Decisión | Recomendación | Por qué |
|---|---|---|
| ¿Qué test nuevo abrir? | **Multicue, bordes, sin entrenar en él**; NYUDv2 de segundo | Son 100 escenas de 1280×720. BRIND no vale: reutiliza [las imágenes de test de BSDS](https://github.com/MengyangPu/RINDNet). Antes hay que congelar modelos, tolerancia y NMS, buscar solapes con UDED y aclarar la licencia, que no encontramos |
| ¿Bajar las etiquetas PASCAL del [espejo de Baidu](https://github.com/MengyangPu/EDTER#pascal-voc)? | **Todavía no** | No indica licencia, y el experimento 2 funciona con nuestras etiquetas. Solo si falla convendría comparar unas pocas, sin redistribuirlas |
| ¿Añadir BCNet como rival? | **Sí, BCNet-Tiny** | Es el rival nuevo más cercano a Small, con pesos y licencia MIT. Antes hay que contar sus parámetros y averiguar con qué datos se entrenó |

Lo mejorado con el experimento 9 tampoco podrá confirmarse en UDED-29, porque comparte imágenes con UDED-dev. Necesitará el test nuevo.

## Conclusión

La pregunta útil ya no es qué bloque añadir, sino por qué la misma red aprende menos con nuestros datos. Si los experimentos 2 o 3 aciertan, mejoran los tres tamaños de la fila BSDS sin tocar el despliegue. Si fallan, también ganamos: quedarán descartadas dos causas y el foco pasará a las etiquetas de VOC.

El Small estrecho es una apuesta distinta y complementaria. No busca más ODS, sino conservarlo a mitad de tiempo, que es donde un detector para CPU puede distinguirse. Los bloques sueltos ya están publicados por otros; lo que apenas existe por debajo de 200.000 parámetros es evidencia con semillas, intervalos y tiempos de CPU en el mismo banco de pruebas. Ese es el hueco que PiDi-Edge puede ocupar.
