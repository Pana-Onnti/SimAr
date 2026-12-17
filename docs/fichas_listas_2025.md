# Fichas de identidad de las listas a diputados, Córdoba 2025

Para las capas `_nombres`, `_fichas` y `_fichas_ctx` de `scripts/correr_claude_rio_cuarto.py`.
**Regla:** solo hechos y discursos públicos **anteriores a la veda del 26/10/2025**. Nada de resultados ni de análisis
posteriores. Cada ficha tiene tres partes: quién la encabeza, cómo se presenta y cómo la ven sus votantes y sus críticos.

**Por qué por segmento y no la imagen promedio.** Las encuestas previas en Córdoba ponían a Provincias Unidas más de 10
puntos arriba de LLA, y LLA ganó por 14. La capa LAPOP con percepciones promedio empujó a los agentes hacia el peronismo.
Por eso la ficha da las dos lecturas, la de sus votantes y la de sus críticos, y el agente decide desde su identidad.

## Fuentes (todas anteriores al 26/10/2025)

- Cierre de listas, 17/08/2025: [La Voz de San Justo](https://www.lavozdesanjusto.com.ar/schiaretti-y-de-la-sota-enfrentados-sorpresa-libertaria-y-radicales-divididos-las-listas-de-candidatos-a-diputados).
  LLA la encabeza Gonzalo Roca, no Bornoroni. El PRO (Agost Carreño) y los radicales (Mestre) compiten por separado.
- Análisis de listas, 18/08/2025: [Hoy Día Córdoba](https://hoydia.com.ar/opinion/schiaretti-la-libertad-avanza-de-la-sota/).
  LLA con lista "pura" y candidatos sin trayectoria; De la Sota votó en contra de las leyes de Milei y sus críticos dicen que divide.
- LLA, 29/08/2025: [Letra P](https://www.letrap.com.ar/politica/cordoba-la-libertad-avanza-largo-la-campana-actos-multiples-la-grieta-como-consigna-y-el-norte-el-27-n5418412).
  "La Libertad Avanza o Argentina retrocede". También [Hoy Día, "Roca es Milei"](https://hoydia.com.ar/politica/cordoba/bajo-la-consigna-roca-es-milei-lla-lanzo-su-campana-en-cordoba/).
- Provincias Unidas, 04/09/2025: [Diario Alfil](https://diarioalfil.com.ar/contenido/16467/schiaretti-presento-provincias-unidas-al-poder-y-dijo-que-no-es-la-avenida-del-m).
  "Oposición no salvaje", equilibrio fiscal sin hachazos, "el kirchnerismo se apaga como una vela".
- Defendamos Córdoba, 05/08/2025: [La Nación](https://www.lanacion.com.ar/politica/natalia-de-la-sota-presento-el-nuevo-frente-defendamos-cordoba-y-se-postulo-a-diputada-nid05082025/).
  Basta al ajuste brutal de Milei, que castiga a la clase media; se diferencia del kirchnerismo.
- Fuerza Patria, 06/10/2025: [Cadena 3](https://www.cadena3.com/noticia/la-argentina-hoy/carro-tenemos-dificultades-en-cordoba-pero-nosotros-podemos-frenar-a-milei_471896).
  "Podemos frenar a Milei"; admite errores y el rechazo antiporteño en Córdoba.
- Críticas a Milei, agosto 2025: [Zuban Córdoba, campo 27-28/08/2025, nacional](https://www.lalicuadoratdf.com.ar/2025/08/zuban-cordoba-el-623-cree-que-milei-es-un-improvisado-un-56-lo-llevaria-a-juicio-politico-y-un-619-lo-responsabiliza-por-el-coimasgate/).
  El 62% lo ve "improvisado"; escándalo de los audios de ANDIS.

## Lo que falta

No encontramos encuestas de asociación libre ("definí a X en una palabra") con porcentajes y corte por votante, previas a
octubre de 2025, para Córdoba. Si aparecen (consultoras locales o academia, p. ej. UNC o UNRC), reemplazan las frases de
"votantes" y "críticos" de cada ficha por las palabras más frecuentes de cada segmento.

El texto exacto de cada ficha está en `FICHAS_2025` dentro del script.
