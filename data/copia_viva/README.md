# Copia viva de Río Cuarto: precios y actividad

Predecir, sellar, medir y corregir. Un agente entra solo si le gana a estas varas fuera de muestra. No usa API.

## Precios (SEPA, 8 sucursales)

`python scripts/copia_viva_precios.py varas|predecir|corregir CARPETA_SEPA`

- Las sucursales de una misma cadena publican casi siempre el mismo precio: son 4 listas independientes, no 8.
- Cada cadena pesa igual, porque no hay ventas para ponderar. Son precios de lista, sin promociones.
- Del 16 al 22/12/2026: +0,36% en promedio, cambió el 7,7% de los productos (promedio de las cadenas).
- Qué producto cambia mañana (log-loss, 4 días): nadie 0,059; tasa de la cadena 0,043; además marca movida 0,042.
  La marca casi no suma y con 4 días no se puede concluir.
- El pronóstico "repetir la semana" lleva 6 días de cambios a 7. La semana del 22 al 29/12 incluye Navidad.

## Actividad (indicador UNRC y Municipalidad)

`python scripts/copia_viva_actividad.py varas|predecir`

- `actividad_trimestral.csv`: variación interanual al publicarse por primera vez y según el informe del 2T 2026,
  más el PIB interanual de INDEC (informe del 16/12/2026). Fuentes: informes de la Facultad de Ciencias Económicas
  de la UNRC, del 1T 2024 al 2T 2026, y notas de Puntal y Radio UNRC para el 2T 2025 y el 1T 2026.
  Cotejado contra las tablas de los PDF disponibles (del 4T 2024 al 4T 2025 y 2T 2026); el 2T 2024 y el 1T 2026
  salen de texto o prensa.
- Error medio en 9 trimestres: repetir el último dato 3,13 puntos; decir que no hay cambio 4,01.
- El dato publicado se revisa después 1,46 puntos en promedio, así que el blanco es la primera publicación.

- `actividad_mensual.csv`: 51 meses, abril 2022 a junio 2026 (total, comercio, industria, servicios), sacados de los
  gráficos vectoriales del informe del 2T 2026 con `scripts/extraer_actividad_unrc.py`. Los promedios trimestrales
  coinciden con la Tabla 1 a 0,2 puntos o menos.
- Error medio mensual (12 informes x 3 meses, serie ya revisada): repetir el último mes 7,52%; igual mes del año
  anterior 6,06%; ese mes por el ritmo interanual reciente 5,03%. En servicios gana repetir el último mes (6,91%).

## Sellos

En `sellos/`, un archivo por predicción. No se pisan; la fecha del commit es la prueba.
