# Pilotos pagos

Para lanzar uno, se escribe su nombre en `pilotos/pedido.txt` y se pushea a una rama `claude/**` de este repo. El
workflow `.github/workflows/pilotos.yml` lo corre en GitHub Actions con el secreto `ANTHROPIC_API_KEY`. Cada piloto
tiene tope de US$2, y antes de cada uno se le avisa a Onnti cuánto cuesta.

| Nombre | Qué corre | Costo estimado |
|---|---|---|
| `sexo-edad` | 300 agentes de train de Córdoba m150 con sexo y edad concreta del Censo 2022, comparados con los mismos sin esos datos | US$0,90 |

Para sumar un piloto: agregar el nombre al `case` de los dos pasos del workflow y una fila acá.
