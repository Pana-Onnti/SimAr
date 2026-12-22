# Pilotos pagos

Para lanzar uno, se escribe su nombre en `pilotos/pedido.txt` y se pushea a una rama `claude/**` de este repo. El
workflow `.github/workflows/pilotos.yml` lo corre en GitHub Actions con el secreto `ANTHROPIC_API_KEY`. Cada piloto
tiene tope de US$2, y antes de cada uno se le avisa a Onnti cuánto cuesta.

| Nombre | Qué corre | Costo estimado |
|---|---|---|
| `sexo-edad` | 300 agentes de train de Córdoba m150 con sexo y edad concreta del Censo 2022, comparados con los mismos sin esos datos | US$0,90 |
| `esfuerzo-alto` | Los mismos agentes que `valores_opc2` (200 de train), con `effort: high` en vez de `low`. Primero 20 para medir cuánto piensa; después el resto, achicado si no entra en el tope | hasta US$2 |
| `emociones` | Los mismos 200 agentes con esfuerzo bajo, pero en vez de "pensá si algo te haría cambiar" dicen qué sienten por cada opción (esperanza, bronca, miedo, rechazo, de 0 a 3) y votan sin justificar. Mismo criterio que `esfuerzo-alto` | ~US$1, hasta US$2 |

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
