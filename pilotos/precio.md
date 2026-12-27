# Piloto `precio`: cuánto pagaría una pyme

45 negocios de Río Cuarto (40 empresas del padrón CEP XXI 2022, 4 por rubro, y 5 contratistas o cuentapropistas), con dueños
copiados de patrones y cuentapropistas de la EPH. La oferta es genérica. 315 consultas de precio y 18 de examen, Opus 4.6,
~US$1,60 y tope de US$2 (`scripts/piloto_precio.py`).

Se lanza escribiendo `precio` en `pilotos/pedido.txt` y pusheando a una rama `claude/**`.

## Criterio, fijado el 27/12/2026 antes de correr

1. **Examen con dato real:** uso de IA en 6 ramas industriales (nadIA, 402 pymes, noviembre y diciembre de 2025). Pasa si el
   error medio es menor que 7,5 pp, lo que erra repetir el promedio en todas. Son pocas ramas y muestras chicas: pasar habilita a
   seguir probando, no valida los precios.
2. **Coherencia:** a US$ 3.000 por mes firman 2 de cada 100 o menos; la firma no sube con el precio en al menos el 90% de los
   negocios; sacar la puesta en marcha sube la firma.

Si falla el 1 o el 2, el resultado de precios no se usa. Si pasan los dos, se usa solo para ordenar rubros y precios a
probar con clientes reales. El nivel ("firman X de cada 100") no se usa en ningún caso sin compararlo con respuestas reales.

## Límites

- El padrón es de 2022 y solo incluye empresas con empleados registrados.
- Ningún dato público dice qué empresa usa sistema de gestión: se reparte mitad y mitad y se informa por separado.
- Los rubros pesan igual en el promedio, no según cuántas empresas hay de cada uno.
- Tamaño y rubro son de la empresa; el dueño es de otra fuente y se cruza solo por rama.

## Resultado (27/12/2026, 333 respuestas, US$ 1,26): NO PASA

- **Examen:** 9,2 pp de error contra 7,5 de repetir el promedio. Falla.
- **Coherencia:** a US$ 3.000 por mes firman 1,4 de cada 100 (pasa); sacar la puesta en marcha suma 0,8 [0,4; 1,1] (pasa); la
  firma nunca sube con el precio en el 82% de los negocios, y se pedía 90% (falla).
- Con 8 veces más abono (de US$ 50 a 400) la firma baja apenas de 4,4 a 3,0 de cada 100. Casi todas las respuestas caen entre 1 y 5.
  La consigna avisa que la mayoría de las ofertas no termina en contrato, así que ese nivel también puede venir de la consigna.

Según el criterio fijado antes, los precios y el orden de rubros no se usan. Las razones en contra quedan como hipótesis para
conversar con clientes reales, no como datos.

Defecto encontrado después: el dueño copiado de la EPH puede tener menos de 20 años (pasó en al menos un negocio).
