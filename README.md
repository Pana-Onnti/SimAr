# SimAR · POC Río Cuarto

Prueba de concepto de la tubería de SimAR: población sintética → agentes generativos → agregación → corrección de sesgo → evaluación contra un test congelado y contra líneas de base.

> **Importante:** por ahora corre sobre un **mundo sintético** con "verdad" conocida. Los números de abajo prueban que la tubería funciona, no que SimAR prediga Río Cuarto. El paso siguiente es enchufar datos reales (ver [`data/FUENTES.md`](data/FUENTES.md)).

## Cómo correrla

```bash
pip install numpy pandas pytest
python -m pytest -q tests
python scripts/correr_poc.py                       # backend simulado, sin costo
pip install anthropic && export ANTHROPIC_API_KEY=...
python scripts/correr_poc.py --backend claude --circuitos 8   # API real, empezá chico
```

## Qué hace cada pieza

| Módulo | Qué hace |
|---|---|
| `simar/mundo.py` | Genera circuitos con marginales censales y resultados "verdaderos" (objetivo y elección anterior). Se reemplaza por datos reales. |
| `simar/poblacion.py` | IPF (raking) para pasar de marginales a una tabla conjunta por circuito, y muestreo estratificado de agentes con su peso censal. |
| `simar/agentes.py` | Biografía del agente, prompt **ciego de partidos** (bloques A/B/C descriptos por plataforma), dos variantes de prompt, ensamble de semillas. Backend `SimuladoSesgado` (LLM de mentira con sesgos conocidos) o `Claude` (API real). |
| `simar/evaluacion.py` | Split de test por hash y congelado, post-estratificación, recalibración estimada solo en train, líneas de base y métricas. |

## Cómo medimos (benchmarks)

Tres niveles, de más barato a más caro:

1. **Distribuciones.** Los agentes tienen que reproducir distribuciones conocidas del aglomerado: EPH (ingresos, empleo, informalidad) y LAPOP (confianza, ideología). Métrica: distancia entre distribuciones (p. ej. Jensen–Shannon) por subgrupo.
2. **Shocks.** Ante un shock (devaluación, salto de inflación), la reacción agregada de los agentes tiene que seguir la dirección y magnitud de las series reales: Índice de Confianza en el Gobierno de UTDT y expectativas del REM del BCRA.
3. **Backtest electoral por circuito.** Resultados DINE 2019 y 2023 por circuito. Es lo que implementa esta POC.

Para el nivel 3, el modelo tiene que ganarle a las líneas de base, no solo "dar parecido":

- **Elección anterior + swing uniforme** (la más difícil de batir).
- **Regresión censal** (ridge sobre covariables del circuito).
- **Promedio de encuestas** (pendiente: necesita encuestas reales).
- **Ingenua** (1/3 cada bloque), solo como piso.

Métricas: MAE y RMSE en puntos porcentuales por circuito, error del total de la ciudad, log-score y % de circuitos con ganador correcto.

**Regla del proyecto:** una capa nueva se queda solo si baja el error fuera de muestra.

## Cómo sacamos el sesgo

Los LLM tienden a dos sesgos medibles: **comprimen** la varianza (todos los agentes opinan parecido) y se **inclinan** hacia ciertas posiciones. La POC los ataca en capas:

1. **Biografías ricas.** Cuanto más contexto real tiene el agente, menos rellena con el estereotipo del modelo.
2. **Ciego de partidos.** El agente ve plataformas, no nombres. Reduce la contaminación por lo que el modelo "sabe" de los partidos y de 2023.
3. **Ensamble.** Promedio sobre semillas y variantes de prompt, para que el resultado no dependa de una redacción.
4. **Post-estratificación.** Cada agente pesa según la celda censal que representa.
5. **Recalibración, estimada solo en train.** Ajuste afín en log-ratios: $z_{\text{real},k} \approx a_k \, z_{\text{sim},k} + b_k$, donde $z_k = \log(p_k / p_C)$. El coeficiente $a_k > 1$ deshace la compresión y $b_k$ la inclinación.

## Resultado en el mundo sintético

21 circuitos de test congelados (huella `7aa5c75ee383fd05`), 39 de train:

| Modelo | MAE por circuito (pp) | Error total ciudad (pp) |
|---|---|---|
| SimAR crudo, 3 semillas | 15,17 | 21,08 |
| **SimAR recalibrado, 3 semillas** | **1,64** | **0,11** |
| SimAR recalibrado, 1 semilla | 2,32 | 0,11 |
| Elección anterior + swing | 1,93 | 1,71 |
| Regresión censal | 3,76 | 1,08 |
| Ingenua | 22,74 | 33,94 |

Lectura honesta: el crudo es inservible, la recalibración hace casi todo el trabajo y el ensamble suma algo. Pero es un caso **optimista**, porque el LLM simulado conoce los efectos locales verdaderos y su sesgo es exactamente del tipo que corrige la recalibración. Con un LLM real hay que esperar bastante menos.

## Trampas que vigilamos

- **Contaminación:** el LLM probablemente vio los resultados de 2023. El backtest con 2023 sirve como chequeo, no como prueba. La validación de verdad es 2027 (predicción sellada antes de la veda) o eventos posteriores al corte de entrenamiento del modelo.
- **Test congelado:** `splits/` guarda la lista de test. Si cambia, el script corta. No se ajusta nada mirando el test.
- **Varias semillas:** toda cifra se reporta con ensamble; nunca una corrida suelta.

## Backtest real: la vara a superar

`scripts/preparar_dine.py` baja a mano los CSV oficiales de la DINE (generales 2019 y 2023, recuento provisorio) a presidente en el **departamento Río Cuarto** (Córdoba, sección 13), agregado por circuito. Quedan en `data/dine_rio_cuarto_{2019,2023}.csv`.

`scripts/backtest_dine.py` evalúa las líneas de base en 12 circuitos de test congelados (huella `05e08edd1f4013f0`, lista en `splits/`), con 27 de train:

| Línea de base | MAE por circuito (pp) | MAE ponderado por votos (pp) |
|---|---|---|
| Promedio del departamento (train) | 5,80 | **3,32** |
| Elección 2019 → 2023 (regresión en log-ratios, train) | 4,43 | 3,55 |
| Regresión censal 2022 (ridge, $\lambda$ por LOO en train) | 7,00 | 4,63 |
| Censo 2022 + elección 2019 (ridge, $\lambda$ por LOO en train) | 6,36 | 3,66 |

Los indicadores censales por circuito salen de `scripts/preparar_censo.py`: Censo 2022 por radio (parquets de [source.coop/nlebovits/censo-argentino](https://source.coop/nlebovits/censo-argentino), procesados de la base REDATAM del INDEC), asignando cada radio al circuito con el que comparte más área. Chequeo: la población total da 277.979, igual a la suma de radios del INDEC. Resultado en `data/censo_circuitos_rio_cuarto.csv` (edad, educación, NBI, informalidad, cobertura de salud, desocupación, jubilados, ruralidad).

Bloques 2023: LLA, HNP, JxC, UxP y otros. Lecciones:

- La vara es baja en absoluto pero difícil de batir: el promedio del departamento ya erra 3,3 pp ponderado.
- 2019 casi no ayuda porque 2023 reordenó el sistema de partidos. Justo ahí es donde agentes con biografías podrían agregar valor.
- Con solo 27 circuitos de train, la regresión censal sobreajusta y **no le gana al promedio**. Una capa censal "a lo bruto" no pasa la regla del proyecto. Los agentes tienen que usar el censo de otra forma (como biografías y pesos), no como regresión.
- El circuito 188 tiene unos 77 mil electores: la ciudad está en pocos circuitos grandes y el resto son localidades del departamento. Dentro de un circuito las mesas van por apellido, así que no hay geografía más fina en los datos de la DINE.

## Primera corrida real con Claude

`scripts/correr_claude_rio_cuarto.py` arma 468 agentes (39 circuitos × 6 celdas de edad y educación × 2), con biografías sacadas del Censo 2022 del circuito: lugar, educación, trabajo registrado o informal, cobertura de salud, NBI y desocupación de la zona. Cada agente responde con `claude-opus-5-5` (esfuerzo `low`, salida estructurada) en dos variantes de prompt, **ciego de partidos**: ve plataformas, no nombres. Después se post-estratifica con pesos censales. Fueron 936 llamadas, sin rechazos, por unos US$ 3,50. Las respuestas quedan en `data/respuestas_claude.jsonl`, así que la corrida se reproduce sin volver a pagar.

| Modelo, mismo test congelado | MAE por circuito (pp) | MAE ponderado (pp) |
|---|---|---|
| Promedio del departamento (base) | 5,80 | **3,32** |
| **SimAR crudo (Claude)** | 5,99 | 3,44 |
| SimAR recalibrado en train | 7,26 | 5,20 |

Total en los circuitos de test (%): real LLA 38,1 · HNP 24,9 · JxC 24,3 · UxP 11,7. SimAR crudo: 40,6 · 26,0 · 20,9 · 9,5.

Lectura:

- Sin ver ningún resultado, los agentes quedan a 0,1 pp de la mejor línea de base y reproducen el orden y el tamaño de los bloques. Es prometedor, pero **todavía no le ganan**.
- **Contaminación:** el modelo casi seguro conoce el resultado de 2023, y la opción "gobernador de Córdoba" es muy identificable. Este número es una cota optimista.
- La recalibración afín por bloque **empeora** con 27 circuitos de train: sobreajusta, sobre todo en "Otros". Desde ahora, aplicar o no una corrección se decide con validación cruzada en train, nunca mirando el test.

## Prueba sin contaminación: legislativas 2025

Diputados nacionales, octubre de 2025, departamento Río Cuarto. Los datos oficiales salen de `datos.mininterior.gob.ar`, en `data/dine_rio_cuarto_2025_diputados.csv`. Bloques: LLA, Provincias Unidas (PU), Defendamos Córdoba (DC), Fuerza Patria (FP) y otros. Mismo split por hash, con 12 circuitos de test (`splits/test_dine_rio_cuarto_2025.txt`). La corrección se elige por validación cruzada en train.

La clave es comparar dos modelos. **Claude Opus 4.6 tiene corte de entrenamiento en agosto de 2025, antes de la elección, así que no conoce el resultado.** Claude Opus 5.5 (corte en junio de 2026) sí lo conoce.

| Modelo, test 2025 | MAE por circuito (pp) | MAE ponderado (pp) | LLA en test (real 45,0) |
|---|---|---|---|
| Elección 2023 → 2025 (base) | 3,07 | **2,91** | |
| Promedio del departamento (base) | 5,37 | 3,20 | |
| SimAR, Opus 4.6 crudo (**sin contaminación**) | 9,36 | 7,63 | 28,4 |
| SimAR, Opus 4.6 con corrección elegida en train (sesgo) | 5,59 | 4,09 | |
| SimAR, Opus 5.5 crudo (contaminado) | 5,57 | 3,78 | 45,7 |

Conclusiones:

- **La contaminación es real y grande.** El modelo que conoce el resultado clava a LLA (45,7 contra 45,0). El que no lo conoce la subestima por 17 puntos. El buen número de 2023 era sobre todo memoria.
- **Sin contaminación, SimAR hoy no le gana a ninguna línea de base**, ni siquiera corregido (4,09 pp contra 2,91). La corrección de sesgo estimada en train ayuda mucho, de 7,63 a 4,09, pero no alcanza.
- El sesgo dominante del modelo limpio es **subestimar al oficialismo libertario y sobreestimar al peronismo** (DC y FP). Es el sesgo conocido de los LLM hacia posiciones más progresistas.
- Regla para 2027: la predicción sellada tiene que hacerse con un modelo y un método **validados sin contaminación**, comparando siempre contra "elección anterior + swing".

## Capas sobre el modelo limpio (Opus 4.6, 2025)

Mismo test congelado. Cada capa se queda solo si baja el error.

| Variante | Crudo (pp pond.) | Con corrección elegida en train (pp pond.) |
|---|---|---|
| Base: elección 2023 → 2025 | | **2,91** |
| Base: promedio del departamento | | 3,20 |
| SimAR sin capas | 7,63 | 4,09 |
| **+ capa 1, voto 2023 del agente, y capa 2, rama de actividad del censo** | 6,85 | **3,51** |
| + capa 3, nivel de encuestas provinciales (sobre sin capas) | 7,86 | |
| + capa 3 (sobre capas 1 y 2) | 7,33 | |

- **Capas 1 y 2 se quedan:** bajan el error de 4,09 a 3,51. Cada agente se abre en una copia por voto 2023, pesada por el resultado real del circuito, así no hay ruido de muestreo. La rama de actividad se sortea según el censo. Fueron 1.122 llamadas por unos US$ 4,80, cacheadas en `data/respuestas_claude_2025_claude-opus-4-6_ancla_rama.jsonl`.
- **La capa 3 se descarta:** las encuestas previas (Delfos, Comparativa y Atlas Intel, en `data/encuestas_cordoba_2025.csv`) daban LLA 22-34% y PU arriba. El resultado real fue LLA 42% en la provincia. Calibrar a encuestas que fallaron empeora todo.
- Aun anclado en su voto de 2023, el modelo hace que muchos votantes de LLA "se vayan". El sesgo del modelo sigue ahí, aunque más chico.
- Todavía no le ganamos a "elección anterior" (3,51 contra 2,91).

## Muestra provincial: 150 circuitos de Córdoba (2025, Opus 4.6)

Datos de toda la provincia en `data/cordoba/`: unos 590 circuitos con censo, DINE 2019, 2023 y 2025, y ramas de actividad. La población asignada da 3.812.064, el 99,2% del total del INDEC. Se sortearon 150 circuitos por hash y quedaron 108 de train y 42 de test (`splits/test_dine_cordoba_2025_m150.txt`). Se descartaron 5 circuitos sin votos válidos antes de congelar el test. Se usaron las capas 1 y 2 (voto 2023 y rama de actividad): 3.582 llamadas por la Batch API, unos US$ 8,40. Comando: `--ambito cordoba --muestra 150 --batch`.

| Modelo, test de 42 circuitos | MAE por circuito (pp) | MAE ponderado (pp) |
|---|---|---|
| Promedio de la muestra (base) | 5,81 | 3,67 |
| Elección 2023 → 2025 (base) | **4,53** | 3,41 |
| SimAR crudo | 7,47 | 7,16 |
| **SimAR con corrección elegida en train (afín)** | 4,93 | **3,26** |
| SimAR + nivel de encuestas | 7,85 | 7,59 |

- Con 108 circuitos de train, la validación cruzada elige la corrección **afín**, que con 27 sobreajustaba. Total en test: real LLA 40,5 · PU 31,8 · DC 8,3. SimAR corregido: 39,4 · 32,3 · 8,4.
- **Empate estadístico con la mejor base.** SimAR corregido menos "elección anterior" da $-0{,}15$ pp ponderado, con IC 95% bootstrap pareado de $[-0{,}82;\ 0{,}68]$. Gana en circuitos grandes y pierde en los chicos.
- El modelo crudo sigue muy sesgado (LLA 26 contra 40,5). Lo que lo arregla es la corrección estimada en train, no los agentes solos.
- Las encuestas vuelven a empeorar el resultado.

### ¿La corrección es estable? (chequeo gratis, `scripts/estabilidad_correccion.py`)

Partimos los circuitos de train en dos mitades por hash, estimamos la corrección en una y la aplicamos en la otra. El test congelado no se toca.

| Bloque | $(a, b)$ en la mitad A | $(a, b)$ en la mitad B |
|---|---|---|
| LLA | 1,06 / +0,55 | 1,36 / +0,42 |
| PU | 6,96 / −4,79 | 9,20 / −6,68 |
| DC | 0,97 / −0,35 | 0,27 / −0,60 |
| FP | 2,32 / +0,34 | 1,58 / +0,06 |
| Otros | 1,86 / +0,61 | 2,15 / +0,50 |

Error ponderado en la otra mitad: sin corrección 7,8 pp, solo sesgo 4,2 a 5,1 pp, afín 2,6 a 3,7 pp.

- El sesgo antilibertario ($b_{LLA} \approx +0{,}5$) es estable entre regiones. Es candidato a sobrevivir en el tiempo.
- El modelo aplana sistemáticamente a PU ($a \gg 1$ en ambas mitades). Es estable pero con mucha amplificación, así que es frágil.
- La pendiente de DC no es estable (0,97 contra 0,27).
- Esto mide estabilidad **entre regiones**, no **en el tiempo**. La prueba temporal real son las elecciones limpias que haya antes de octubre de 2027.

## Capa LAPOP: actitudes de encuestados reales (piloto, Río Cuarto 2025, Opus 4.6)

`--capas ancla_rama_lapop`. A cada uno de los 1.122 agentes de la corrida con voto 2023 + rama se le asigna un
encuestado real del Barómetro de las Américas Argentina 2023 (región Pampeana, 546 casos, campo may-jul 2023,
antes de las PASO). Se elige con la misma franja de edad y el mismo nivel educativo, y con una postura frente al
gobierno de 2023 coherente con su voto. La biografía suma ideología, aprobación del gobierno, evaluación económica,
confianza en partidos, apoyo a la redistribución y si recibía un plan. El microdato no está en el repo (licencia):
ver `data/FUENTES.md`.

| Error ponderado en test (12 circuitos) | Sin LAPOP | Con LAPOP |
|---|---|---|
| SimAR crudo | 6,85 | **8,04** |
| SimAR con corrección elegida en train (sesgo) | 3,51 | 3,52 |
| Elección anterior → 2025 (base) | 2,91 | 2,91 |

**Se descarta.** Empeora el error crudo en 1,2 pp y, con corrección, queda igual. Las actitudes de 2023 (pesimismo
económico, desconfianza y apoyo a la redistribución, que eran casi universales) empujan a los agentes hacia el
peronismo: entre los que votaron a LLA en 2023, la probabilidad media de repetir baja de 45% a 40%. Además, LAPOP
solo distingue oficialismo y oposición, así que los votantes de LLA y de JxC comparten donantes. Costó ~US$ 3,65
(Batch).

These data were supplied by LAPOP Lab at Vanderbilt University, which takes no responsibility for any interpretation of the data.

## Prompt "swing": partir del voto 2023 y preguntar si cambia (Río Cuarto 2025, Opus 4.6)

`--capas ancla_rama_swing`. Son los mismos 1.122 agentes que con voto 2023 + rama; solo cambia la consigna. El agente
identifica qué opción de hoy continúa su voto 2023 y después piensa si algo concreto de estos dos años lo haría
cambiar. No se le dice qué lista es la continuidad (sigue ciego de partidos).

| Error ponderado en test (12 circuitos) | Consigna original | Swing |
|---|---|---|
| SimAR crudo | 6,85 | **5,08** |
| SimAR con corrección elegida en train (sesgo) | 3,51 | 3,60 |
| Elección anterior → 2025 (base) | 2,91 | 2,91 |

**Se queda como consigna por defecto para el modelo crudo**, que es la métrica principal porque en 2027 no habrá
resultados para corregir. LLA crudo en test sube de 26% a 34% (real 45%). Entre quienes votaron a LLA en 2023,
la probabilidad de repetir pasa de 45% a 54%. Con corrección queda igual que antes: la diferencia de 0,09 pp está
dentro del ruido. Sigue sin ganarle a la base. Costó ~US$ 2,60 (Batch).


**En la muestra de 150 circuitos de Córdoba** (42 en test, mismos agentes que la corrida provincial):

| Error ponderado en test | Consigna original | Swing |
|---|---|---|
| SimAR crudo | 7,16 | **5,81** |
| SimAR con corrección elegida en train (afín) | 3,26 | 3,47 |
| Elección anterior → 2025 (base) | 3,41 | 3,41 |

La mejora del crudo se sostiene: −1,35 pp, y sin ponderar baja de 7,47 a 6,42. LLA crudo en test sube de 26% a 30%
(real 40,5%). Corregida, empata con la base: +0,06 pp, IC95% [−0,52; 0,74]. Costó ~US$ 8,30 (Batch).

### Contexto de campaña previo a la veda (`--capas ancla_rama_swing_ctx`, Córdoba m150)

Se suma a la consigna swing un párrafo con hechos públicos anteriores al 26/10/2025, sin nombres: la derrota del
oficialismo en Buenos Aires en septiembre, la tensión cambiaria, el apoyo financiero de EE.UU. y la polarización.

| Error ponderado en test (42) | Swing | Swing + contexto |
|---|---|---|
| SimAR crudo | 5,81 | **6,65** |
| SimAR corregido (afín) | 3,47 | 4,12 |

**Se descarta.** A nivel agente casi no cambia nada: los que votaron a LLA en 2023 repiten un 52% (53% sin contexto) y
los de JxC van a LLA un 38% (40%). El modelo no hace la lectura de voto útil antiperonista. El diagnóstico que deja es
otro: **las probabilidades del agente son demasiado planas**. Nunca pasan de ~55% para su propio voto y reparten
~15% a "Otros", mientras que en la realidad la fidelidad fue mucho mayor. Costó ~US$ 14 (Batch): el contexto
casi triplicó los tokens de salida, y lo había estimado en 8.

### Identidad con valores y polarización (`--capas ancla_rama_swing_valores`, Córdoba m150)

Sobre la consigna swing, cada agente recibe un encuestado real de LAPOP 2023 (región Pampeana) de su edad y
educación. Primero se busca entre quienes simpatizan con el espacio que el agente votó en 2023 (pregunta vb11), y si no
hay, se usa la postura frente al gobierno. La biografía suma simpatía partidaria, confianza en el presidente peronista
de 2023 (proxy de polarización), ideología, religión, aborto, matrimonio igualitario y consumo de noticias y redes. Sin
percepciones económicas de 2023, que fueron las que hundieron la primera capa LAPOP.

| Test (42 circuitos) | Swing | Swing + valores |
|---|---|---|
| SimAR crudo, ponderado | 5,81 | **4,17** |
| SimAR crudo, sin ponderar | 6,42 | **5,61** |
| Elección anterior → 2025 (base), ponderado | 3,41 | 3,41 |
| Promedio del departamento (base), sin ponderar | 5,81 | 5,81 |

**Se queda.** Es la mayor baja del error crudo hasta ahora. Sin ponderar ya le gana al promedio del departamento, y la
validación cruzada en train elige **no corregir** (`ninguno`): el sesgo de nivel casi desapareció. LLA crudo en test
da 38,4% contra 40,5% real, y la fidelidad de quienes votaron a LLA en 2023 sube de 53% a 71%. Todavía no le gana a la
elección anterior: +0,76 pp, IC95% [−0,08; 1,87]. Costó ~US$ 10,60 (Batch).

**Afilado** (`p^g` por agente, `g` elegido en train, cálculo gratis sobre lo guardado): ayuda con la consigna swing
sola (Córdoba 5,81 → 5,21; Río Cuarto 5,08 → 4,66), pero no con la consigna original ni con valores (elige g = 1).
La identidad con simpatía partidaria hace lo que el afilado hacía a la fuerza.

### ¿Dónde pierde y qué pasa si se mezcla con la base? (gratis, sobre la corrida con valores)

Error por bloque en test (pp, ponderado): SimAR crudo le gana a la elección anterior en los dos grandes (LLA 4,45 contra
4,82; PU 5,71 contra 6,33) y pierde en los peronismos chicos (DC 4,81 contra 1,48; FP 2,64 contra 1,62). Sobreestima DC
(12,6% contra 8,3%) y FP (7,2% contra 4,6%).

**Mezcla** en log-ratios, $w \cdot$ SimAR $+ (1-w) \cdot$ base, con $w$ elegido con predicciones de la base fuera de
muestra (5 folds dentro de train): elige $w = 0{,}5$ y da **3,13 pp** ponderado contra 3,41 de la base, $-0{,}28$ con
IC95% $[-0{,}58;\ 0{,}08]$. Es la primera vez que algo con SimAR queda adelante de la base, aunque todavía sin
significancia. Con la consigna swing sin valores, la mezcla elige $w = 0$: los valores son los que hacen útil a SimAR.

Ojo: la base "elección anterior → objetivo" también se estima con resultados del objetivo en train. Para 2027 ni ella
ni el peso de la mezcla se pueden estimar así; habría que trasladarlos desde la elección anterior (supuesto de
estabilidad, a validar).

### Opciones C (DC) y D (FP) redescriptas (`--capas ancla_rama_swing_valores_opc2`, Córdoba m150)

C pasa a ser "una lista nueva y chica, armada por una dirigente que se fue del peronismo cordobés oficial". D pasa a
ser "el kirchnerismo en Córdoba, históricamente minoritario (~13% en 2023)". Son hechos públicos previos a la
elección, y los agentes son los mismos.

| Test (42 circuitos), ponderado | Valores | Valores + C/D v2 |
|---|---|---|
| SimAR crudo | 4,17 | **3,77** |
| SimAR crudo, sin ponderar | 5,61 | **5,17** |
| Mezcla SimAR + base ($w = 0{,}5$, elegido en train) | 3,13 | **2,92** |
| Elección anterior → 2025 (base) | 3,41 | 3,41 |

Totales crudos en test, sin corrección (real / SimAR): LLA 40,5 / 41,2; PU 31,8 / 32,0; DC 8,3 / 7,8; FP 4,6 / 7,2;
Otros 14,9 / 11,8. La mezcla le gana a la base por **$-0{,}49$ pp, IC95% $[-0{,}78;\ -0{,}17]$**: primera diferencia
significativa a favor de SimAR. Costó ~US$ 10,20 (Batch).

**Advertencia de honestidad:** la decisión de reescribir C y D salió de mirar el error por bloque **en test**. Ese test
quedó gastado para esta comparación. La confirmación limpia requiere circuitos que nunca miramos: los ~390 de Córdoba
fuera de la muestra de 150.

## Diagnóstico de identidades (gratis, solo train, `scripts/diagnostico_identidades.py`)

El test de 42 quedó gastado, así que este diagnóstico usa solo los 108 circuitos de train y las respuestas ya guardadas.
`--tablero` da la vara para iterar: error crudo ponderado en train de valores 3,71, valores + C/D v2 3,80 y elección
anterior (5 folds) 3,54. La reescritura de C y D no mejora en train.

**Transiciones 2023 → 2025.** La verdad por persona no existe, así que se estima por inferencia ecológica en train:
en cada circuito, $s^{2025}_k = \sum_j s^{2023}_j \, T_{jk}$, con $T \ge 0$ y filas que suman 1.

| Votó en 2023 | Real (ecológico): va a | SimAR (valores + C/D v2): va a |
|---|---|---|
| LLA | LLA 71%, Otros 19% | LLA 74%, PU 12% |
| HNP (Schiaretti) | **PU 90%**, LLA 0% | **PU 50%, LLA 20%**, DC 10% |
| JxC | **LLA 81%**, Otros 18% | **LLA 49%, PU 27%** |
| UxP | DC 36%, FP 35%, PU 13% | PU 38%, FP 35%, DC 14% |

- **El total de LLA (41 contra 40,5) acierta en parte por las razones equivocadas:** sobra LLA entre los votantes de
  Schiaretti y falta entre los de JxC, y los dos errores se compensan.
- Los votantes de Schiaretti son muy leales en la realidad (90%) y SimAR los reparte. Eso aplana a PU entre circuitos:
  desvío real 15,7 pp contra 3,5 simulado.
- Más allá del voto 2023, la biografía casi no mueve la respuesta: el voto 2023 solo explica el 85% de la variación de
  $p(\text{LLA})$ entre agentes, y edad, educación, trabajo y lugar suman 1 punto. No hay efecto de edad.
- El error de LLA crece donde hay más pobreza e informalidad y menos educación superior (correlación −0,62 con
  educación superior). En lo rural SimAR pone LLA +8 y PU −10.

### Pilotos de consignas sobre las listas (17/12, 300 agentes de train, US$4,43 en total)

`--piloto HNP:100,JxC:100,LLA:50,UxP:50`: 300 agentes de train sorteados por hash. Con las respuestas ya guardadas, el
piloto reproduce las transiciones de la corrida completa: votantes de Schiaretti a PU, 51% contra 50%.

| Votó en 2023 → | Real (ecológico) | Valores + C/D v2 | Puente | Nombres | Fichas | Fichas + contexto |
|---|---|---|---|---|---|---|
| HNP → PU | 90% | 51% | 55% | 54% | 55% | 53% |
| JxC → LLA | 81% | 45% | 39% | 40% | 37% | 39% |

**Ninguna versión pasa a los 150 circuitos.** Decirle que B es el mismo exgobernador, nombrar a los candidatos o darle
fichas con las dos lecturas casi no mueve nada, y con JxC empeora: con nombres, el 32% se va a "Otros" (el PRO fue por
separado).

**Diagnóstico de tibieza** (`scripts/diagnostico_tibieza.py`, gratis): si en vez de promediar probabilidades se toma la
opción más probable de cada agente, las transiciones dan HNP → PU 89% y JxC → LLA 85%, casi las reales. **La identidad
elige bien. El problema es que el agente reparte probabilidad**: nadie pone más de ~0,6 a su opción, y eso no equivale
a la proporción de gente que la vota. Tomar solo el más probable mata a los chicos (Otros 0% contra 16%), así que el
error por circuito empeora (10,7). Afilar solo entre LLA y PU, con la masa de los chicos intacta, baja el error de
valores en train de 3,71 a 3,52 ($g = 1{,}5$), apenas debajo de la base (3,54).

**Validación cruzada del afilado** (`scripts/cv_afilado.py`, 5 folds en train): valores 3,71 → 3,59, diferencia IC95%
$[-0{,}32;\ 0{,}10]$, o sea ruido. Empata con la base (3,54). Con swing sola el afilado ayuda mucho (6,04 → 3,81, $g = 8$), pero
queda peor que valores. **No se queda:** es un retoque de la cuenta, no de la balanza.

### Piloto "voto único" (17/12, mismos 300 agentes, US$0,70)

`--capas ancla_rama_swing_valores_opc2_voto`: el agente devuelve una sola letra en vez de probabilidades.

| Votó en 2023 → | Real (ecológico) | Probabilidades | Voto único |
|---|---|---|---|
| HNP → PU | 90% | 51% | **92%** |
| JxC → LLA / PU / Otros | 81 / 0 / 18 | 45 / 30 / 17 | 61 / 38 / 1 |
| LLA → LLA | 71% | 74% | 100% |
| UxP → PU / DC / FP | 13 / 36 / 35 | 36 / 13 / 38 | 50 / 0 / 50 |

El voto único coincide en un 94% con la opción más probable del mismo agente: es el argmax, no información nueva.
Arregla a los votantes de Schiaretti, pero borra a los chicos (DC 0%, Otros ~0%) y a los libertarios que se fueron.
Cada tipo de agente tiene una sola preferencia; **lo que falta es variedad de identidades dentro de cada voto 2023**:
radicales y PRO dentro de JxC (que fueron con listas propias, "Otros"), delasotistas y kirchneristas dentro de UxP, y
libertarios desencantados dentro de LLA. Además, el modelo cree que un tercio de los votantes de JxC iría a Schiaretti,
y en la realidad no fue casi ninguno.

### Sub-identidades partidarias (17/12, gratis + piloto de US$0,58)

**Chequeo gratis.** Los agentes con valores ya traían la simpatía partidaria de su donante LAPOP ("te sentís cercano/a a
la UCR", al PRO, al kirchnerismo, etc.). Con las respuestas guardadas, separando por esa simpatía, **no cambia nada**:
entre los que votaron a JxC en 2023, los radicales, los del PRO y los "JxC" responden igual (LLA ~45%, PU ~30%, Otros
~17%), y con nombres reales también (los radicales no eligen más la lista de Mestre). Lo mismo pasa con kirchneristas y
peronistas no K.

**Piloto con identidad saliente** (`--capas ancla_rama_swing_valores_nombres_sub`, 100 agentes de JxC y 100 de UxP):
la identidad va al principio y con fuerza ("Ante todo sos radical..."), más el voto en el balotaje 2023 sorteado según
transiciones ecológicas de 2023 (`scripts/transicion_balotaje.py`, datos DINE de la segunda vuelta: el 96% de JxC fue a
Milei). Resultado: JxC → LLA 38% (real 81%), PU 14% (real 0%), Otros 42% (real 18%). Radicales, PRO y JxC siguen
respondiendo igual. **Se descarta.**

**Lectura:** con Opus 4.6 en esfuerzo bajo, la respuesta depende del voto 2023 y de la idea que tiene el modelo sobre
*ese electorado en bloque*, no de la identidad individual escrita en la biografía. Sumar texto de identidad tocó techo.

### Sexo y edad concreta (22/12, GitHub Actions, ~US$0,90)

`--capas ancla_rama_swing_valores_opc2_sexo`: cada agente pasa de "una persona de entre 16 y 29 años" a, por ejemplo,
"una mujer de 28 años". El sexo sale de la proporción de mujeres de su circuito y la edad de la pirámide quinquenal
(Censo 2022, `data/cordoba/censo_sexo_edad.csv`). Mismos 300 agentes de train, sin otro cambio.

| Votó en 2023 → | Real (ecológico) | Sin sexo ni edad | Con sexo y edad |
|---|---|---|---|
| HNP → PU / LLA | 90 / 0 | 51 / 20 | 52 / 19 |
| JxC → LLA / PU | 81 / 0 | 45 / 30 | 45 / 31 |
| LLA → LLA | 71 | 74 | 75 |
| UxP → PU / DC / FP | 13 / 36 / 35 | 36 / 13 / 38 | 36 / 13 / 38 |

**No cambia nada.** Entre mujeres y varones la diferencia es de 4 pp como máximo. Es otra confirmación de que el
modelo no usa los atributos individuales y responde por el voto 2023 en bloque. Corrió con el workflow `Pilotos`
(`pilotos/README.md`).

## Perfiles con personas reales de la EPH (gratis, `scripts/perfiles_eph.py`, 23/12/2026)

Hasta ahora la población sorteaba cada rasgo por separado y usaba una tabla de edad por educación inventada
(`SEMILLA_EDAD_EDUC`). Además, a todo el que no era jubilado le asignaba un trabajo, cuando en Río Cuarto el 24,6% de los
mayores de 16 no trabaja ni está jubilado. Ahora cada agente puede copiar la combinación completa de rasgos de una persona
anónima de la EPH de Río Cuarto. Se construye con 2024 y 2025 y se examina con el 1T y 2T de 2026, sin viviendas repetidas.

El error es la distancia de variación total promedio entre pares de seis rasgos: el porcentaje de gente en el cruce equivocado.

| Población | Error |
|---|---|
| Método actual (con totales de la EPH en lugar del Censo) | 22,7 |
| Rasgos por separado, pero con las cinco situaciones laborales | 15,3 |
| Donantes de Gran Córdoba | 7,6 |
| Donantes de los 31 aglomerados | 6,5 |
| Donantes de Gran Córdoba con totales de Río Cuarto | 4,3 |
| **Donantes de Río Cuarto** | **4,0** |
| Ruido muestral del examen | 3,5 |

**Límite.** Una población más real no predice sola la conducta. En las cinco preguntas de consumo de los hogares, conocer el
perfil completo mejora entre -2,3% y 3,1% el error cuadrático frente a decir el promedio local de 2024-25, y todos los
intervalos del 95% incluyen el cero (`data/contraste/perfiles_eph_consumo.csv`). Todavía no se probó en el voto ni está
conectada a `correr_claude_rio_cuarto.py`. La EPH cubre la ciudad, no los pueblos del departamento.

## Conducta previa de cada hogar (gratis, `scripts/panel_eph.py`, 23/12/2026)

La EPH vuelve a la misma vivienda un año después. Se entrenó con 21.146 pares 2024 -> 2025 y se examinó con 10.497 pares
2025 -> 2026 (348 de Río Cuarto), con el mismo jefe o jefa y sin viviendas compartidas. El número es cuánto baja el error
cuadrático en las cinco preguntas de consumo frente a conocer solo la tasa local del año anterior.

| Qué se sabe del hogar | 31 aglomerados | Río Cuarto |
|---|---|---|
| Perfil | 3,4% [2,6; 4,1] | -0,5% [-3,7; 2,4] |
| Las 5 conductas de hace un año | 3,7% [2,8; 4,7] | -0,6% [-4,2; 3,1] |
| Conductas + perfil | **5,7% [4,6; 6,8]** | -0,1% [-4,4; 4,0] |

Pasa la regla en el país: conducta y perfil suman. En Río Cuarto no se ve mejora y 348 hogares no alcanzan para descartarla.
La regla fijada antes de correr no decía en qué ámbito se aplicaba. Detalle en `data/contraste/panel_eph_*.csv`.

### La vara "elección anterior" (23/12, gratis, exploratorio)

`scripts/vara_transicion.py`, con las respuestas guardadas de `valores_opc2`. La base del repo aprende la relación 2023 → 2025
con resultados de 2025 de otros circuitos, que los agentes no ven y que en 2027 no van a existir antes de votar. Además se
ajusta con todos los circuitos iguales y se evalúa ponderando por votos. Error ponderado, en puntos:

| | Train (103), fuera del ajuste | Test ya gastado (42) |
|---|---|---|
| Agentes solos (no ven 2025) | 3,80 | 3,77 |
| Base del repo (ve 2025) | 3,56 | 3,44 |
| Tabla de transición ponderada por votos (ve 2025) | **2,04** | **2,19** |

- La tabla ponderada le gana a la base: -1,52 [-1,87; -1,05] en train y -1,25 [-1,70; -0,60] en test. Las mezclas que le
  ganaban a la base del repo (3,16 y 2,92) no le ganan a esta. Sin ponderar, la tabla y la base quedan parejas.
- Hacen falta dos varas: una de interpolación (ve 2025) y otra de pronóstico (solo lo que se sabe antes de votar).
- Aun regalándoles el total provincial real, los agentes (2,85) quedan peor que su propia tabla promedio (2,57).
- La participación bajó de 76,2% a 64,9% entre las dos elecciones y los agentes no la simulan.

## Próximos pasos

2. Reemplazar la semilla de IPF por la tabla edad × educación de EPH.
3. Elegir la corrección (ninguna, solo sesgo $b_k$, o afín) por validación cruzada en train.
4. Para separar SimAR de la base hace falta más test: correr toda la provincia (unos US$ 28 en lote) o combinar SimAR con la base (ensamble) y ver si el ensamble le gana a las dos.
4. Agregar la línea de base de encuestas.

### Variedad con datos y el modelo solo para el argmax (22/12, gratis)

`scripts/cv_variedad.py`, respuestas guardadas de `valores_opc2`, 103 circuitos de train con agentes, 5 folds. Nada de
2025 como insumo salvo lambda por CV. Error ponderado (pp): base elección anterior 3,54; crudo 3,80; argmax por agente
10,70; argmax por tipo de votante (voto 2023 x edad x educación x tipo de circuito, 114 tipos) 10,19; mezcla argmax/crudo
y tipo/crudo: el CV elige lambda = 1 (crudo) en los 5 folds; fidelidad 2019→2023 (r = 0,47, sin 2025) 5,21. El argmax
acierta las filas grandes (HNP→PU 89%, JxC→LLA 85%) pero borra DC, FP y Otros, y eso pesa más por circuito. Ninguna
variante le gana al crudo ni a la base: no hay variedad por persona en datos previos a 2025 que el modelo no tenga ya.
