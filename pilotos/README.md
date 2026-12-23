# Pilotos pagos

Para lanzar uno, se escribe su nombre en `pilotos/pedido.txt` y se pushea a una rama `claude/**` de este repo. El
workflow `.github/workflows/pilotos.yml` lo corre en GitHub Actions con el secreto `ANTHROPIC_API_KEY`. Cada piloto
tiene tope de US$2, y antes de cada uno se le avisa a Onnti cuánto cuesta.

| Nombre | Qué corre | Costo estimado |
|---|---|---|
| `sexo-edad` | 300 agentes de train de Córdoba m150 con sexo y edad concreta del Censo 2022, comparados con los mismos sin esos datos | US$0,90 |
| `esfuerzo-alto` | Los mismos agentes que `valores_opc2` (200 de train), con `effort: high` en vez de `low`. Primero 20 para medir cuánto piensa; después el resto, achicado si no entra en el tope | hasta US$2 |
| `emociones` | Los mismos 200 agentes con esfuerzo bajo, pero en vez de "pensá si algo te haría cambiar" dicen qué sienten por cada opción (esperanza, bronca, miedo, rechazo, de 0 a 3) y votan sin justificar. Mismo criterio que `esfuerzo-alto` | ~US$1, hasta US$2 |
| `perfil-eph` | Los mismos 300 agentes que `sexo-edad`, pero cada uno con el perfil completo de una persona anónima de la EPH (sexo, edad, estudio, trabajo, salud, hogar, ingresos y cómo llegó a fin de mes), 3T 2024 a 2T 2025 | US$0,94 |
| `sin-voto-2023` | Los mismos 300 agentes y perfiles que `perfil-eph`, sin decirles qué votaron en 2023 (peso cero) | ~US$0,90 |
| `sensibilidad` | 28 agentes con el bolsillo muy bien o muy mal, dos formas de contarlo y dos consignas (`scripts/piloto_sensibilidad.py`) | US$0,87 |
| `cambio-real` | 95 de los 300 agentes: los que copian a una persona que la EPH encuestó también un año antes. Con y sin lo que cambió en su hogar, y con la consigna replanteada (`scripts/piloto_cambio.py`) | US$0,81 |
| `ancla-contraste` | Consumo de los hogares, total nacional: el nivel sale del último dato de la EPH y el modelo estima solo el cambio de un año. 10 pares de trimestres, dos consignas, 120 consultas (`scripts/piloto_contraste.py`) | ~US$0,75, máximo US$1,80 |
| `trimestral` | Consumo, total nacional: parte del trimestre anterior, suma datos de crédito y sella el 3T 2026. 14 pares de trimestres seguidos, 84 consultas (`scripts/piloto_trimestral.py`) | ~US$0,55, máximo US$1,30 |

Para sumar un piloto: agregar el nombre al `case` de los dos pasos del workflow y una fila acá.

## Criterio fijado antes de correr `esfuerzo-alto` (22/12)

Con esfuerzo bajo, en esos mismos 200 agentes: Schiaretti 2023 → PU 52% (real 90), JxC → LLA 46% (real 81),
UxP → DC+FP 52% (real 71), JxC → Otros 17% (real 18). El voto 2023 explica el 76% de lo que contesta cada agente (R²).

- **Se acerca a lo real** si HNP → PU llega a 70% o más y JxC → LLA a 65% o más, sin borrar a los chicos
  (UxP → DC+FP sigue en 45% o más y JxC → Otros en 8% o más).
- **Usa la identidad** si el R² del voto 2023 baja 10 puntos o más (76% → 66% o menos): gente que votó lo mismo
  en 2023 contesta distinto según quién es.
- Si se acerca a lo real pero el R² sube, no es identidad: el modelo solo contesta más decidido (como el argmax).
- Si no pasa ninguna de las dos, se deja de insistir con el texto de la identidad.

## Resultados (22/12)

| Voto 2023 → 2025 | Real | Referencia (esfuerzo bajo) | Esfuerzo alto | Emociones |
|---|---|---|---|---|
| HNP → PU | 90% | 52% | 43% | 49% |
| JxC → LLA | 81% | 46% | 46% | 39% |
| UxP → DC+FP | 71% | 52% | 52% | 44% |
| R² del voto 2023 | | 76% | 70% (vs 79% en sus agentes) | 70% |

- `esfuerzo-alto` (run 51144129978, ~US$1,1): el modelo pensó ~1.750 tokens por respuesta, así que el tope dejó 46
  agentes en vez de 200. No se acerca a lo real; el R² baja 9 puntos con pocos agentes. No pasa.
- `emociones` (run 51144712261, ~US$0,9): 200 agentes. Se aleja de lo real en las tres filas; el R² baja 6 puntos. No pasa.
- Por el criterio fijado antes: se deja de insistir con el texto de la identidad.

## Criterio fijado antes de correr `perfil-eph` (23/12)

Lo pidió Onnti: votar con los perfiles nuevos, con sexo y edad y toda la versión final. Cambia solo el perfil: el voto
2023, los valores de LAPOP, la consigna, el modelo y el esfuerzo son los de `sexo-edad`, que es la referencia.
La medida es la distancia entre las transiciones 2023 -> 2025 de los agentes y las reales estimadas en train
(`data/cordoba/transicion_2023_2025_train.csv`): variación total, promedio de las cuatro filas de voto 2023.

- **Mejora** si la distancia baja 3 puntos o más y todo el IC 95% de la diferencia queda debajo de cero.
- **Empeora** si todo el IC queda arriba de cero. Cualquier otro caso es "no cambia".
- **Usa el perfil** si el R² del voto 2023 baja 10 puntos o más frente a la referencia.
- Solo si mejora se propone escalar. Si no mejora, no se prueban más textos de perfil para el voto.
- La tabla según cómo llegó el hogar a fin de mes es descriptiva: no decide nada.

## Criterio fijado antes de correr `sin-voto-2023` y sin haber visto `perfil-eph` (23/12)

Onnti pidió probar distintos pesos para el voto 2023. `perfil-eph` es peso 1 y `sin-voto-2023` es peso 0. El resto sale
gratis (`scripts/pesos_voto.py`): p_w proporcional a p_con^w * p_sin^(1-w), con w de 0 a 3 cada 0,25. Entre 0 y 1 le resta
importancia al voto 2023; arriba de 1 le da más de la que le dio el modelo.

- Con p_w se arma la tabla de transición media por voto 2023 (la fila "Otros" sale de `valores_opc2`: no hay agentes en
  el piloto) y se predice cada circuito de train desde su resultado 2023. Error: MAE por circuito ponderado por votos.
- w se elige en 4 grupos de circuitos y se mide en el quinto.
- **Cambiar el peso sirve** si el error con w elegido así es menor que con w = 1 y todo el IC 95% de la diferencia
  (bootstrap de circuitos y de agentes) queda debajo de cero.
- **Control:** promediar dos versiones distintas del modelo ya baja el error aunque las dos sepan el voto 2023. Con
  `valores` y `valores_opc2` baja 0,21 pp. Una mejora de ese tamaño o menor no se puede atribuir al peso del voto.
- **Vale escalar** solo si además no pierde contra la base "elección anterior" (3,54 pp).
- Límite: sin el voto 2023, los valores de LAPOP todavía incluyen la simpatía partidaria, elegida según ese voto. El peso
  cero no es "sin información política".

## Resultados de `perfil-eph` y `sin-voto-2023` (23/12, runs 51371709194 y 51372387416, US$0,91 + US$0,86)

| Voto 2023 → 2025 | Real | Sexo y edad (referencia) | Perfil EPH, peso 1 | Perfil EPH, peso 0 | Perfil EPH, peso 3 |
|---|---|---|---|---|---|
| HNP → PU | 90% | 52% | 53% | 34% | 79% |
| JxC → LLA | 81% | 45% | 43% | 39% | 52% |
| LLA → LLA | 71% | 75% | 74% | 65% | 85% |
| UxP → DC+FP | 71% | 51% | 52% | 46% | 69% |
| Distancia a lo real (pp) | 0 | 31,0 | 30,8 | 38,0 | 24,4 |
| Error por circuito en train (pp) | | | 3,93 | 3,69 | 5,09 |

- **Perfil EPH: no cambia.** Diferencia -0,2 pp, IC95% [-0,7; +0,3]. El R² del voto 2023 sigue en 74%: no usa el perfil.
- **Peso del voto 2023: no pasa.** El peso elegido por CV (0 a 0,25) da 3,71 contra 3,93 con peso 1: -0,22,
  IC95% [-0,44; +0,04], igual al control de promediar dos versiones (-0,21). La base da 3,54.
- Las dos medidas tiran para lados opuestos: más peso acerca las transiciones a lo real pero empeora el error por circuito.
  La hipótesis es que con poco peso hay errores que se compensan entre grupos, como mostró el diagnóstico del 17/12.
- Por el criterio fijado antes, no se escala ni se prueban más textos de perfil para el voto.

## ¿Está mal el planteo? Auditoría y criterio fijado antes de correr `sensibilidad` (23/12)

Onnti duda, con razón, de que cambiar tanto el perfil no mueva nada. Lo que muestra la auditoría gratis de `perfil-eph`:

- Los datos nuevos llegan: están en la consigna y el 82% de los agentes contesta distinto que antes, 5 puntos en promedio.
  Solo el 3% cambia de opción favorita.
- Dentro de cada voto 2023, la economía del hogar explica el 2% de las diferencias en el voto a LLA. Todos los rasgos
  mirados explican el 53%, sobre todo la posición izquierda-derecha.
- El modelo casi no piensa: el 95% de las respuestas son solo los cinco números, aunque la consigna le pide pasos previos.
- La consigna dice "la mayoría de la gente sigue votando en la misma línea" y no conecta el bolsillo con el gobierno: la
  EPH cuenta cómo está el hogar, no si mejoró o empeoró desde 2023.

Medida: P(LLA | bolsillo bien) - P(LLA | bolsillo mal), de a pares. **Responde** si el IC 95% queda arriba de cero y el
efecto es de 10 puntos o más. Es un diagnóstico: que responda no quiere decir que acierte.

- Responde con la foto y la consigna actual: el planteo no tapa la economía; los datos reales varían poco o importan poco.
- Responde solo con "cambio": falta contar cómo cambió el hogar desde 2023, no la foto.
- Responde solo con la consigna replanteada: la consigna tapa la economía.
- No responde en ningún caso: es el modelo.

## Resultado de `sensibilidad` (23/12, run 51378070787, US$0,85): el planteo tapaba la economía

P(LLA) con el bolsillo muy bien menos muy mal, en puntos, 28 agentes de a pares:

| Datos | Consigna actual | Consigna replanteada |
|---|---|---|
| Foto del hogar (como en `perfil-eph`) | 6,9 [4,0; 10,1] | 14,0 [10,6; 17,5] |
| Foto + cómo cambió desde diciembre de 2023 | 20,9 [16,2; 25,6] | **30,6 [25,5; 35,4]** |

- Con la foto y la consigna actual no llega a los 10 puntos fijados, ni con un bolsillo extremo. Con cualquiera de los dos
  arreglos sí. Contar el cambio pesa más (+14,0) que replantear la consigna (+7,0), y se suman.
- La consigna replanteada cambia dos cosas juntas: escribir una razón y sacar "la mayoría sigue igual". No sabemos cuál pesa.
- Son casos extremos: la respuesta con hogares reales va a ser menor. Y que responda no quiere decir que acierte.
- `perfil-eph` y `sin-voto-2023` no prueban que el perfil sea inútil: se corrieron con el planteo que lo tapaba. La regla de
  no probar más textos de perfil se levanta por este motivo, para una prueba con trayectorias reales del panel de la EPH.

## Criterio fijado antes de correr `cambio-real` (23/12)

La prueba de sensibilidad mostró que los agentes responden; esta mide si aciertan. Son 95 agentes y no 300 porque la EPH
rota las viviendas y solo un tercio de las personas copiadas tiene dato de un año antes: la rotación decide quiénes son.
Cada uno contesta de tres formas: foto y consigna vieja (ya pagada), foto y consigna nueva, cambio y consigna nueva.
Medida: distancia a las transiciones reales de train, como en `perfil-eph`, con bootstrap pareado de agentes.

- **Mejora** si el total (cambio y consigna nueva contra foto y consigna vieja) baja 3 puntos o más con todo el IC 95% bajo
  cero. **Empeora** si todo el IC queda arriba de cero. Cualquier otro caso es "no concluyente".
- **Qué se le atribuye a cada uno:** consigna = foto nueva - foto vieja; datos = cambio nuevo - foto nueva. Suman el total.
- **Qué no se puede separar:** la consigna nueva pide una razón y además saca "la mayoría sigue igual"; y no se probó el
  cambio con la consigna vieja, así que no se sabe si los datos ayudan sin ella.
- El cambio es de un año (3T 2023 a 2T 2024 contra 3T 2024 a 2T 2025), no desde diciembre de 2023. El ingreso se compara
  con el IPC nacional y la EPH puede exagerar la mejora, porque captó mejor los ingresos en ese período.
- La tabla según si al hogar le fue mejor o peor es descriptiva.

## Resultado de `cambio-real` (23/12, run 51380388005, US$0,81): empeora

95 agentes de a pares. Distancia a las transiciones reales, en puntos (menos es mejor):

| | Distancia | HNP → PU (real 90) | JxC → LLA (real 81) | R² del voto 2023 |
|---|---|---|---|---|
| Foto, consigna vieja | 31,1 | 54 | 44 | 78% |
| Foto, consigna nueva | 34,6 | 51 | 35 | 65% |
| Cambio real, consigna nueva | 35,2 | 50 | 34 | 67% |

- **Total: +4,1 [+2,3; +5,7]. Empeora** según el criterio. La consigna vieja sigue por defecto.
- **Consigna: +3,5 [+2,0; +5,1].** Casi todo el daño viene de acá. No se sabe si es por pedir la razón o por sacar "la
  mayoría sigue igual", que además es cierto en los datos.
- **Datos: +0,6 [-0,9; +1,9].** No se ve que ayuden ni que dañen.
- Los agentes sí usan el dato: P(LLA) sube 5,9 puntos si al hogar le fue mejor y baja 4,7 si le fue peor. Como hay casi
  tantos hogares que mejoraron (32) como que empeoraron (33), en el promedio se cancela.
- Lectura (hipótesis): lo que falla es el nivel, un sesgo parejo del modelo hacia repartir el voto. Los datos por persona
  mueven a cada agente alrededor de ese nivel, pero no lo corrigen.

## Base + cambio de los agentes (23/12, sin API): los agentes no aportan

`scripts/base_mas_agentes.py`, con las respuestas guardadas de `valores_opc2` en 103 circuitos de train (2.484 agentes). Todo
se elige con validación cruzada anidada y se mide en circuitos fuera del ajuste. La regla se fijó antes de correr y está
en el docstring. Error por circuito ponderado, en puntos (menos es mejor):

| | Error | Contra la base (IC 95%) |
|---|---|---|
| Elección anterior sola (base) | 3,56 | |
| Agentes solos | 3,80 | +0,23 [-0,20; +0,76] |
| **Base + desvío de los agentes (prueba principal)** | **3,71** | **+0,15 [+0,05; +0,26]** |
| Mezcla de la base con cada agente | 3,16 | -0,41 [-0,59; -0,17] |
| Mezcla de la base con el agente promedio (agregada después) | 3,09 | -0,47 [-0,68; -0,24] |
| Fidelidad + agentes, sin base | 3,46 | -0,11 [-0,52; +0,37] |

- **No pasa.** Lo que los agentes saben del circuito por encima de su voto 2023 no baja el error, y no le gana a barajarlo
  al azar entre circuitos (mejor que el 24% de los barajados; el criterio pedía 95%).
- **La mezcla sí le gana a la base, pero no por los perfiles.** Da lo mismo reemplazar a los agentes por una sola tabla con
  cómo se mueve en promedio cada votante de 2023 (diferencia +0,06 [-0,08; +0,22]).
- Límite: es una sola elección y los mismos circuitos de train ya usados muchas veces. La mezcla no está confirmada en
  circuitos limpios.

## Criterio fijado antes de correr `ancla-contraste` (23/12)

**Por qué nacional y no por sexo y edad.** Antes de gastar medimos cuánto hay para ganar. En los pares limpios, el cambio real de
las celdas de sexo y edad es más chico que su ruido muestral (1,1 contra 2,5 puntos). Ni conocer el cambio nacional exacto bajaría
mucho el error (de 2,1 a 1,7). En el total nacional la señal es de 1,6 puntos y el ruido de 0,7.

- **Ajuste:** 5 pares que parten del 1T 2023 al 1T 2024. El modelo pudo haber visto esos resultados. Solo sirven para estimar
  lambda, entre 0 y 1, por mínimos cuadrados sin constante.
- **Examen:** 5 pares que parten del 2T 2024 al 2T 2025, por 5 preguntas: 25 cambios. Los microdatos salieron después del corte
  de Opus 4.6 (agosto de 2025).
- **Prueba principal, `contraste`:** último dato + lambda x cambio contra repetir el último dato (error 1,42). **Pasa** si el error
  baja con todo el IC 95% (bootstrap de los 25 cambios) bajo cero. Si no, no se usa el modelo de lenguaje para consumo.
- **Secundarias:** la misma cuenta para `nivel`, y contraste contra nivel. Si pasa solo `nivel`, es una pista para repetir con el
  3T 2026, no un resultado.
- **Potencia:** con 25 cambios detectamos bien una correlación de 0,8 o más con lo real (93%) y regular una de 0,7 (72%). Una de
  0,5 se nos escapa casi siempre (28%). "No pasa" no prueba que no haya señal.
- **Límites:** es exploratorio, porque ya vimos los datos de 2026 antes de escribir esto. Los trimestres se superponen y las
  preguntas se repiten, así que el IC es algo angosto: por eso se informa también remuestreando preguntas. Falta información de
  crédito (tasas, cuotas), que no tenemos y puede pesar en los préstamos.

## Resultado de `ancla-contraste` (23/12)

Run 51387912738, US$0,62, 120 respuestas de 120. **No pasa (no concluyente)**: no se usa el modelo de lenguaje para consumo.
Error medio en los 25 cambios del examen, en puntos. La diferencia es contra repetir el último dato.

| Predicción | Error | Diferencia [IC 95%] |
|---|---|---|
| Repetir el último dato | 1,42 | |
| Contraste, lambda 0,68 (principal) | 1,34 | -0,08 [-0,59; 0,42] |
| Nivel, lambda 0,57 | 1,33 | -0,09 [-0,45; 0,28] |
| Contraste sin calibrar | 1,70 | +0,28 [-0,30; 0,90] |
| Nivel sin calibrar | 1,69 | +0,27 [-0,20; 0,77] |
| Sumar el cambio medio de los pares de ajuste | 2,06 | +0,64 [-0,05; 1,36] |
| Repetir el cambio del año anterior | 2,50 | +1,08 [0,29; 1,92] |

- Contraste y nivel empatan (0,01 [-0,24; 0,26]). Las dos consignas reciben el último dato.
- La correlación con el cambio real es 0,71 en ajuste y 0,54 en examen (contraste). Con 25 cambios, una señal de ese tamaño se
  nos escapa casi siempre: el piloto no prueba que no la haya.
- Descriptivo, mirado después: el préstamo bancario subió 2,2 puntos en promedio en el examen y contraste previó 0,5.
- Es exploratorio. Para repetirlo con el 3T 2026 hay que fijar antes la regla; un trimestre suma solo 5 cambios.
- Se reproduce sin gastar: `python scripts/piloto_contraste.py --evaluar`.

## Corrección: la vara de `ancla-contraste` era floja (23/12)

Lo que ese piloto llama "último dato" es el mismo trimestre del año anterior. Al predecir ya se conoce el trimestre anterior, y
repetirlo erra la mitad: 0,71 contra 1,42 en los mismos 25 datos (de 2017 a 2026: 0,90 contra 1,70). Contra esa vara el piloto no
empata, **pierde**: 1,34, diferencia +0,63 [0,30; 0,96]. Corregir el trimestre anterior con lo que dijo el modelo tampoco ayuda:
0,77, diferencia +0,07 [-0,06; 0,17]. Sin modelo de lenguaje, el salario, los precios y el uso de tarjeta en supermercados no
mejoran la vara en 21 trimestres: +0,07 [-0,08; 0,21] los tres juntos. Se reproduce con `python scripts/vara_trimestral.py`.

## Criterio fijado antes de correr `trimestral` (23/12)

- **Vara:** repetir el trimestre anterior. Para el 3T 2026 ya está sellada en `data/contraste/sello_consumo_2026T3.json`.
- **Modelo:** trimestre anterior + lambda x cambio previsto. Lambda, entre 0 y 1, sale de 8 pares que llegan hasta el 1T 2025.
- **Puerta, con datos ya vistos:** 5 pares que llegan del 2T 2025 al 2T 2026. Si lambda es 0 o el error no baja de la vara, se
  descarta el modelo de lenguaje para consumo y no se gasta más. Si baja, se sella su predicción del 3T 2026. No es una prueba:
  esos datos ya se miraron.
- **Prueba:** un trimestre suma 5 cambios y no alcanza para decidir. El 4/2/2027 se informa el error de los dos, sin veredicto. Se
  sella cada trimestre siguiente hasta juntar 20 cambios. **Pasa** si el error baja contra la vara con todo el IC 95% bajo cero.
- **Potencia:** el cambio real de un trimestre es de 0,97 puntos (desvío) y el ruido de la encuesta de 0,71. Con 20 cambios se
  detecta casi seguro solo un modelo perfecto (75%); uno con correlación 0,7 con el cambio real, el 31% de las veces.
- **Crédito:** uso de tarjeta en supermercados (INDEC), y saldo real y tasa de los préstamos personales (BCRA,
  `scripts/preparar_credito_bcra.py`), sumados el 23/12 antes de correr. Sin modelo de lenguaje, el saldo y la tasa tampoco
  mejoran la vara: +0,08 [0,00; 0,17].
- Una sola consigna, la de contraste. No se cambia nada después de ver la puerta.

## Resultado de `trimestral` (23/12)

Run 51419900404, US$0,56, 84 respuestas de 84. **Cruza la puerta por 0,009 puntos, o sea que empata con la vara.** Por la regla
fijada antes se sella su predicción del 3T 2026, pero no hay señal de que aporte.

| Examen, 5 trimestres ya vistos | Error | Diferencia [IC 95%] |
|---|---|---|
| Repetir el trimestre anterior | 0,708 | |
| Trimestre anterior + lambda x cambio, lambda 0,14 | 0,699 | -0,009 [-0,06; 0,05] |

- La correlación entre el cambio previsto y el real es 0,20 en ajuste y 0,15 en examen. Sin calibrar, el modelo erra 1,26.
- La predicción sellada se aparta de la vara 0,19 puntos como mucho (V16: 47,31 contra 47,5). El 4/2/2027 no va a separar a los dos.
- Mirado después, hipótesis: los préstamos crecían menos rápido a fines de 2024 y el modelo leyó "menos crecimiento" como "menos
  hogares con préstamo", pero la proporción real siguió subiendo.
- Sellar cada trimestre siguiente cuesta 6 consultas, unos US$0,04.
