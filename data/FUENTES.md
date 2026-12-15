# Fuentes de datos a enchufar

Todo agregado y anónimo. Los crudos van en `data/raw/` (ignorado por git).

| Dato | Fuente | Para qué |
|---|---|---|
| Marginales por radio/circuito (edad, educación, NBI, ocupación) | INDEC, Censo 2022 (REDATAM) | Población sintética (IPF) |
| Asociación edad × educación × ingreso | INDEC, EPH, aglomerado Río Cuarto | Semilla de IPF y nivel 1 de validación |
| Opinión pública (confianza, ideología) | LAPOP, ronda Argentina | Nivel 1 de validación |
| Confianza en el gobierno | UTDT, Índice de Confianza en el Gobierno | Nivel 2 (shocks) |
| Expectativas macro | BCRA, Relevamiento de Expectativas de Mercado (REM) | Nivel 2 (shocks) |
| Resultados por mesa/circuito 2019 y 2023 | DINE, `argentina.gob.ar/dine/resultados-electorales` (zips `2019-provisorios_generales.zip`, `2023_generales_1.zip`). **Ya cargado**, ver `scripts/preparar_dine.py` | Nivel 3 (backtest) |

| Polígonos de circuitos electorales (cortes 2021 y 2025) | [tartagalensis/circuitos_electorales_AR](https://github.com/tartagalensis/circuitos_electorales_AR), CC BY 4.0. **Ya cargado**: `data/circuitos_rio_cuarto_2021.geojson` (40 circuitos, cruzan 1 a 1 con la DINE) | Cruce circuito ↔ radio censal |

| Censo 2022 por radio | [source.coop/nlebovits/censo-argentino](https://source.coop/nlebovits/censo-argentino) (procesado de REDATAM INDEC; fuente de un tercero, validada contra la población total). **Ya cargado**: `data/censo_circuitos_rio_cuarto.csv` | Población sintética y regresión censal |

| Microdatos de opinión, Argentina 2023 (1.540 casos, campo 31/05 a 21/07/2023) | LAPOP Lab, AmericasBarometer, [vanderbilt.edu/center-for-global-democracy/data](https://www.vanderbilt.edu/center-for-global-democracy/data/) → Directory → "Argentina 2023 Stata" (acceso Free). **No está en el repo**: la licencia prohíbe redistribuirlo y exige que cada usuario lo baje y acepte los términos. Dejarlo en `data/raw/lapop/ARG_2023_LAPOP_AmericasBarometer_v1.0_w.dta`. Uso solo de investigación, no comercial. Ver `scripts/preparar_lapop.py` | Capa 3: actitudes de agentes (ideología, aprobación, economía, confianza) |

Agradecimiento requerido por LAPOP: "These data were supplied by LAPOP Lab at Vanderbilt University, which takes no responsibility for any interpretation of the data."
