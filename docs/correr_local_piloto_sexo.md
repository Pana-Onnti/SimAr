# Correr en tu compu el piloto de sexo y edad

La API de Anthropic rechaza las llamadas que salen del entorno en la nube con "Access restricted by network policy".
Tu lista de IPs en la Console está vacía, así que el bloqueo no es tuyo. Desde tu compu tendría que andar.

## 1. Bajar el repo en esta rama

```bash
git clone https://github.com/Pana-Onnti/SimAr.git
cd SimAr
git checkout claude/project-thread-w6ky5c
pip install numpy pandas anthropic
```

## 2. El único archivo que no está en el repo: LAPOP

Los agentes usan un encuestado real de LAPOP 2023, y la licencia prohíbe subir ese archivo a git.

1. Entrá a https://www.vanderbilt.edu/center-for-global-democracy/data/directory/, aceptá los términos de uso
   (solo investigación, no comercial, no redistribuir) y bajá "Argentina 2023" en formato Stata (`.dta`, ~1,2 MB).
2. Guardalo exactamente acá: `data/raw/lapop/ARG_2023_LAPOP_AmericasBarometer_v1.0_w.dta`

Todo lo demás (censo, sexo y edad, DINE, splits, respuestas anteriores) ya está en el repo.

## 3. Correr el piloto

Son 300 agentes de train. Costo estimado US$ 0,89 por la Batch API. `--tope-usd 2` corta antes de mandar nada si la
estimación, con margen, pasa de US$ 2.

Linux / Mac:
```bash
export ANTHROPIC_API_KEY=tu_key
python scripts/correr_claude_rio_cuarto.py --eleccion 2025 --modelo claude-opus-4-6 --ambito cordoba --muestra 150 \
  --por-celda 1 --variantes 1 --batch --capas ancla_rama_swing_valores_opc2_sexo \
  --piloto HNP:100,JxC:100,LLA:50,UxP:50 --comparar ancla_rama_swing_valores_opc2 --tope-usd 2
```

Windows (PowerShell):
```powershell
$env:ANTHROPIC_API_KEY="tu_key"
python scripts/correr_claude_rio_cuarto.py --eleccion 2025 --modelo claude-opus-4-6 --ambito cordoba --muestra 150 --por-celda 1 --variantes 1 --batch --capas ancla_rama_swing_valores_opc2_sexo --piloto HNP:100,JxC:100,LLA:50,UxP:50 --comparar ancla_rama_swing_valores_opc2 --tope-usd 2
```

Tarda entre 2 y 15 minutos, porque espera el lote. Si se corta, volvé a correr el mismo comando: retoma el lote guardado
y no paga dos veces.

## 4. Qué devuelve

Tres tablas: cómo votan en 2025 los agentes **con** sexo y edad, según su voto 2023; los **mismos** agentes sin sexo ni
edad; y la versión nueva separada por sexo. Las respuestas quedan en
`data/cordoba/respuestas_claude_2025_claude-opus-4-6_ancla_rama_swing_valores_opc2_sexo_m150.jsonl`.
Pegame las tablas en el chat, o hacé commit y push de ese archivo y lo analizo desde acá.
