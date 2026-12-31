# Plan de banca: qué se probó y qué esperar

Medición del 22 de diciembre de 2026. Se repite con `python -m src.value_backtest`.

> **Corrección del 29 de diciembre de 2026.** En 107 de 6.399 partidos, casi todos de enero a agosto, OddsPapi traía en
> Rushbet o BWIN las cuotas de otro partido (Real Madrid–Levante a 2.25). Se detectan porque cubrir todos los lados entre
> las dos casas daría más de 5% de ganancia segura, y ya no entran en la medición. Las cifras de abajo son las originales;
> con más partidos y sin esos, la ventaja es **+2,1% ±0,1** al cierre en 2.790 apuestas (+2,2% en enero–agosto y +2,0% en
> septiembre–diciembre) y el resultado real, +5,8% ±2,1.

## Resumen

- **Ninguna forma de repartir la banca gana con apuestas que pagan de menos.** Con los tips del modelo (−5,1% por
  selección contra el cierre) se simularon 396 combinaciones de banca, monto, cuota y apuestas por día: ninguna terminó
  en ganancia en el caso típico.
- **Sí hay ventaja al apostar solo donde Rushbet o BWIN pagan más que el precio justo de Pinnacle:** +2,7% ±0,2 por
  selección en 1.729 apuestas de 2026.
- **El resultado real va en línea, pero todavía no lo demuestra por sí solo:** +2,5% ±2,5 en 1.455 apuestas.
- **La ganancia realista es modesta:** cerca de +14% al año, con 70% de probabilidad de cerrar en ganancia.

## Cómo se midió

1. **Datos.** Historial de cuotas de Pinnacle, Rushbet y BWIN de 3.369 partidos de 2026: 9 ligas de la app y 16 poco
   comunes (OddsPapi, `data/external/oddspapi/prepartido_*.jsonl.xz`).
2. **Precio justo.** Las cuotas de Pinnacle sin su margen. En 2.448 partidos con marcador, la probabilidad de cierre se
   apartó menos de 1 punto de lo que ocurrió en los seis mercados de goles y resultado, y cerca de 1 punto en córners y
   tarjetas.
3. **Apuesta simulada.** Una por partido. Se detecta 12, 6, 3 o 1,5 horas antes y se hace media hora después, solo si la
   ventaja sigue siendo de al menos 1%.
4. **Dos medidas.** El valor contra el cierre de Pinnacle (poco ruido) y el resultado real (mucho ruido).

La regla para aceptar el plan se escribió antes de ver la muestra grande: valor medio positivo por más de 1,65 errores y
positivo en las dos mitades de fechas. Se cumplió.

## Resultados

| Grupo | Apuestas | Valor al cierre | Resultado real |
|---|---|---|---|
| Todas | 1.729 | +2,7% ±0,2 | +2,5% ±2,5 |
| Enero–agosto | 950 | +2,9% ±0,2 | −0,2% ±3,7 |
| Septiembre–diciembre | 779 | +2,3% ±0,2 | +5,6% ±3,2 |
| Rushbet | 936 | +1,9% ±0,2 | +1,7% ±3,2 |
| BWIN | 793 | +3,6% ±0,2 | +3,4% ±3,7 |

| Mercado | Apuestas | Valor al cierre | Resultado real |
|---|---|---|---|
| Tarjetas | 592 | +2,4% ±0,3 | +8,3% ±3,5 |
| Resultado | 372 | +1,9% ±0,4 | +7,1% ±6,1 |
| Córners | 322 | +1,9% ±0,3 | −7,9% ±7,1 |
| Goles | 203 | +3,5% ±0,4 | −7,7% ±7,5 |
| Hándicap asiático | 102 | +3,8% ±0,8 | −9,4% ±8,5 |
| Ambos anotan | 59 | +4,5% ±1,0 | +1,8% ±12,5 |
| Empate no válido | 48 | +4,2% ±1,6 | −3,8% ±10,7 |
| Doble oportunidad | 31 | +8,9% ±1,1 | +23,7% ±13,8 |

**Prueba de que ganarle al cierre es ganar dinero.** Entre todas las opciones que pagaron de 5% a 25% más que el cierre,
el resultado real fue +10,1% ±3,9 en BWIN y +10,7% ±3,9 en Rushbet. Se esperaba +9,7% y +9,4%.

**Ligas poco comunes.** En la primera medición rindieron igual que las conocidas (+1,7% ±0,7 contra +1,4% ±0,4), con
solo 35 partidos por liga. No hay motivo para preferirlas; servirían para tener más oportunidades.

## Escenarios de monto (un año)

180 días de apuesta en el año. "Se queda sin banca" es terminar con menos del 10%.

| Monto por apuesta (dobles, una por día) | Con los tips del modelo | Solo con ventaja (+1,8%) |
|---|---|---|
| 30% de la banca inicial, fijo | 96% se queda sin banca | 81% se queda sin banca |
| 10% fijo | 83% se queda sin banca | 51% se queda sin banca |
| 5% fijo | 58% se queda sin banca | 23% se queda sin banca |
| 1% de la banca actual | típico −17% | típico +5%, 0% se queda sin banca |

El monto decide si la ventaja alcanza a verse. Aun con ventaja, apostar 10% o más de la banca termina mal la mayoría de las veces.

## El plan

- **Ventaja mínima 1%** por selección, cuota de cada una entre 1,20 y 4,00, una por partido.
- **Monto:** medio Kelly sobre el 60% de la ventaja vista, máximo 2% de la banca por apuesta y 5% por día.
- **Hasta 3 apuestas por día.** Las selecciones de cuota baja se juntan en dobles de cuota total 1,9 a 4,0.
- **Cuota mínima** en cada selección. Si la casa ya paga menos, no se apuesta.
- **Parar si la banca cae a la mitad.** En la simulación solo 1 de cada 100 años cae más de 44%.

Repitiendo el plan de la app día por día sobre septiembre–diciembre (una revisión diaria, córners y tarjetas solo en
Rushbet): 115 apuestas, apuesta en 56% de los días, cuota típica 2,37 y acierto esperado 46%.

| Si la ventaja real es… | Mes en ganancia | Año en ganancia | Año típico | 1 de cada 10 peor | 1 de cada 10 mejor |
|---|---|---|---|---|---|
| la medida | 55% | 70% | +14% | −17% | +57% |
| la mitad | 52% | 59% | +6% | −23% | +47% |
| cero | 49% | 48% | −1% | −28% | +37% |

La peor racha típica del año es de 9 apuestas falladas seguidas y una caída de 20%. Las 17 variantes probadas (monto,
umbral, hora, sencillas o dobles, apuestas por día) también salieron positivas, entre +10% y +26%.

## Límites

- **Esos 115 boletos reales, con las cuotas y los resultados de esos meses, dieron −3,8% ±11,4** en los 103 que se pueden
  liquidar. Es una muestra muy corta: el año completo, 257 boletos, dio +0,5% ±7,5.
- **Tarjetas y córners se agregaron después de ver los datos.** Cumplen la misma regla, pero su resultado hacia adelante
  puede ser menor. Sin ellos el año típico baja a cerca de +7%.
- **La ventaja cambia con el tiempo.** En enero–marzo BWIN pagó de más mucho más seguido que desde septiembre. Por eso la
  expectativa usa solo septiembre–diciembre.
- **Copas nacionales y Liga BetPlay** están en la app, pero no en esta medición.
- **Las casas pueden limitar** a quien gana de forma constante.
- **La roja cuenta 2 en el total de tarjetas** (ver la sección del 30 de diciembre). Las tablas de este documento anteriores a esa
  fecha la contaron como 1: el resultado real de tarjetas sale algo inflado. El valor al cierre no cambia.

La captura diaria guarda el plan con una banca de referencia. Cuando tenga 100 apuestas, Reportes → Valor de los tips dirá
si la ventaja se mantiene fuera de esta muestra.

## Con dobles o solo sencillas (29-dic-2026)

La opción "Sencillas con cuota menor de 2" no junta selecciones y deja fuera las cuotas de 2 o más. Las dos formas,
repetidas día por día como trabaja la app (una revisión 3 horas antes, partidos de 2026):

| Forma | Boletos | Cuota típica | Ganados | Perdidos | Valor al cierre | Resultado real |
|---|---|---|---|---|---|---|
| Con dobles | 425 | 2,23 | 167 | 173 | +4,7% ±0,4 | +1,0% ±6,1 |
| Sencillas con cuota menor de 2 | 421 | 1,60 | 227 | 112 | +3,3% ±0,3 | +3,0% ±3,9 |

Ganados y perdidos solo cuentan los boletos que se pudieron liquidar. Un año simulado (180 días, con septiembre–diciembre):

| Forma | Ganados / perdidos | Año típico | Año en ganancia | 1 de cada 10 peor | Peor racha |
|---|---|---|---|---|---|
| Con dobles | 159 / 173 | +13% | 71% | −15% | 8 fallos |
| Sencillas con cuota menor de 2 | 244 / 128 | +13% | 73% | −14% | 5 fallos |

Si la ventaja real fuera la mitad, las dos dan cerca de +5%; si fuera cero, −2%. **Las sencillas no ganan más: aciertan más
seguido y con rachas malas más cortas.** Las dos se guardan cada día y se comparan en Tips y en Reportes.

> **Actualización del 30 de diciembre de 2026.** Las dos tablas de arriba no incluyen tarjetas ni córners de BWIN, que la app
> no consultaba. Con ellos (sección siguiente): dobles 174/200, año típico +26%; sencillas 256/138, +23%.

**Combinaciones a ciegas.** Se buscaron 1.588 combinaciones de una a tres apuestas (resultado, goles, ambos marcan, marcador
exacto) en enero–agosto y se confirmaron en septiembre–diciembre: 30 ganaban en la primera parte y ninguna en la segunda.

## Cómo cuentan las casas las tarjetas (30-dic-2026)

Amarilla 1, roja directa 2, amarilla y roja 3, doble amarilla y expulsión 3; máximo 3 por jugador. No cuentan las tarjetas al banco, al
técnico ni después del final. Confirmado en el reglamento de Rushbet; BetPlay liquidó así un cupón (Aston Villa–Liverpool, 4 amarillas y
1 roja: más de 5.5). De BWIN y Pinnacle solo se vieron copias antiguas de sus reglas, con el mismo conteo.

La app sumaba la roja como 1. Ahora todo usa `config.card_total` (amarillas + 2 × rojas). Las fuentes guardan un expulsado por doble
amarilla como 1 amarilla y 1 roja, así que da 3 sin casos especiales.

- Hay roja en 1 de cada 5 partidos. "Menos de 5.5" se cumple 66% de las veces, no 69% (4.363 partidos).
- **Plan de banca:** no cambia lo que sugiere, porque el precio justo es el de Pinnacle. Repitiendo 676 apuestas de tarjetas de 2026, el
  resultado real baja de +7,7% a +5,8% ±3,5.
- **Modelo propio:** en 1.340 partidos la probabilidad queda más cerca de lo real en 3.5, 4.5 y 5.5, y más lejos en 6.5. El log-loss no
  mejora de forma medible.
- **Más tarjetas:** la recalibración anterior sigue sirviendo con el conteo nuevo (dice 49,7% y acierta 49,8% en 225 casos).

## Por qué las casas no pagaban lo sugerido (30-dic-2026)

El usuario buscó las tres apuestas del día y ninguna casa las pagaba. Había dos errores en la app:

1. **Precio justo vencido.** Sin pulsar el botón, la app comparaba la cuota de ahora con el precio de Pinnacle guardado, que podía
   tener un día o más. Cuotas de 3 horas antes del partido, contra un precio justo de distinta edad:

   | Edad del precio justo | Ventaja que prometía | Valor al cierre | Tenían ventaja de verdad |
   |---|---|---|---|
   | Al momento | +3,4% | +3,0% ±0,1 | 100% |
   | 3 horas | +3,4% | +1,2% ±0,2 | 63% |
   | 9 horas | +3,8% | −1,8% ±0,2 | 31% |
   | 21 horas | +4,5% | −3,6% ±0,2 | 17% |

   Ahora un precio con más de 2 horas no se usa.
2. **BWIN de 365scores no es el BWIN real en tarjetas y córners.** Octubre–diciembre, contra el BWIN de OddsPapi (±1%): coincide en
   resultado 87%, goles 85%, córners 16% y tarjetas 11%. Cuando 365scores mostraba ventaja en tarjetas, BWIN la pagaba en 20% de los
   casos; en córners, en 9%. Ahora BWIN sale de OddsPapi: 3 consultas por cada 5 ligas en vez de 2.

**Cuánto dura una ventaja.** Vista 3 horas antes, la casa sigue pagando el mínimo: a los 30 minutos 91%, a la hora y media 79%, a las
2 horas 73%, a las 2 horas y media 63%.

**Más opciones.** Regla escrita antes de mirar: cuota tomada 30 minutos después, valor al cierre menos 1,65 errores por encima de
cero en enero–agosto y en septiembre–diciembre, con 50 apuestas o más en cada parte.

| Grupo | Enero–agosto | Septiembre–diciembre | ¿Pasa? |
|---|---|---|---|
| Puestos 1 a 3 del día | +4,5% ±0,3 (346) | +4,3% ±0,3 (207) | Sí |
| Puestos 4 a 6 | +2,0% ±0,4 (157) | +2,2% ±0,3 (158) | Sí |
| Puestos 7 a 10 | +2,6% ±0,5 (90) | +1,6% ±0,4 (135) | Sí |
| Segunda opción del mismo partido, en otro mercado | +3,6% ±0,4 (267) | +1,2% ±0,5 (137) | Sí |
| Doble con las mejores del día | +8,3% ±0,7 (210) | +5,9% ±0,4 (230) | Sí |
| Triple | +13,6% ±1,3 (102) | +8,7% ±0,8 (132) | Sí |

De ahí sale la lista "¿Tu casa paga otra cosa?". Los dobles y triples no crean ventaja: suman la de sus selecciones, y si una ya no
paga, se cae toda la combinada. Con las mismas selecciones, la banca crece más y con menos sobresaltos por separado.

**El plan con BWIN real, día por día** (una revisión 3 horas antes, 2026):

| Forma | Boletos | Ganados / perdidos | Valor al cierre | Resultado real |
|---|---|---|---|---|
| Con dobles | 498 | 192 / 206 | +5,2% ±0,3 | +3,7% ±5,7 |
| Sencillas con cuota menor de 2 | 467 | 244 / 137 | +3,9% ±0,2 | +1,7% ±3,9 |

| Año simulado | Ventaja medida | La mitad | Cero |
|---|---|---|---|
| Con dobles | +26% (78% en ganancia) | +9% (63%) | −5% (43%) |
| Sencillas con cuota menor de 2 | +23% (81%) | +8% (64%) | −3% (45%) |

El resultado real sigue sin demostrar la ventaja por sí solo. Los boletos guardados antes del 30 de diciembre con tarjetas o córners de
BWIN usaron cuotas de 365scores: su ganancia puede estar inflada.

## De menor a mayor riesgo (31-dic-2026)

El plan se mostraba según cuánto hace crecer la banca, y la apuesta más probable salía primera solo en la mitad de los días
con sencillas y en 1 de cada 3 con dobles. Quien solo hacía la primera, hacía la que más fallaba. Ahora se eligen las mismas
apuestas, con los mismos montos, y se ordenan por probabilidad. Días de 2026 con dos o más apuestas:

| Si solo se hace la primera | Ganadas / perdidas | Acierto | Valor al cierre | Resultado real |
|---|---|---|---|---|
| Sencillas, orden anterior | 72 / 51 | 59% | +5,7% ±0,4 | −9,8% ±6,9 |
| Sencillas, por probabilidad | 92 / 35 | 72% | +3,6% ±0,4 | +3,6% ±5,7 |
| Dobles, orden anterior | 51 / 72 | 41% | +8,4% ±0,7 | −6,0% ±10,6 |
| Dobles, por probabilidad | 76 / 56 | 58% | +4,2% ±0,5 | +3,1% ±8,0 |

La primera acierta más, pero paga menos; el resultado real no alcanza a mostrar cuál deja más plata. **También se probó elegir
las tres más probables, y no se aplicó:** con sencillas el acierto sube de 63,5% a 65,8%, pero el valor al cierre baja de +3,9% a
+2,8%; con dobles no acierta más.

## BetPlay en lugar de Rushbet (30-dic-2026, medido y sin aplicar)

Datos: `data/external/oddspapi/betplay_muestra.jsonl.xz`, 700 partidos de septiembre–diciembre, uno por línea: `fixtureId`, `liga`,
`kickoff`, `muestra` y `odds` (`mercado:opción` → cuota en cada minuto de `GRID`, de `src/oddspapi_data.py`). Se cruza por `fixtureId`
con `prepartido_*.jsonl.xz`, que trae Pinnacle, Rushbet y BWIN.

Cuota tomada 30 minutos después de una revisión 3 horas antes. Reglas escritas antes de mirar los 400 partidos nuevos:

| Casas (400 partidos nuevos) | Partidos con apuesta | Valor al cierre | Valor sumado | Consultas por 5 ligas |
|---|---|---|---|---|
| Rushbet y BWIN (actual) | 128 | +2,3% ±0,4 | 297 | 3 |
| Las tres | 171 | +1,9% ±0,4 | 325 | 4 |
| BetPlay y BWIN | 168 | +2,0% ±0,4 | 327 | 3 |

- **Agregar BetPlay no pasa:** las apuestas que suma valen +0,5% ±1,0 y cuestan 33% más consultas.
- **Cambiar Rushbet por BetPlay pasa,** pero el valor sumado sube solo 10% (5% con cuota menor de 2): da más opciones, no mucha más
  ganancia.
- BetPlay paga igual que Rushbet en cerca del 72% de las opciones, más en el 23% y menos en el 5%. En quién gana paga más el 73%.

El usuario decidió guardar solo los datos. La app sigue con Rushbet y BWIN.

## Ligas para días con pocos partidos (24-dic-2026)

Si las ligas principales suman menos de 10 partidos, el plan agrega hasta 5 ligas más. Regla escrita antes de medir:
30 apuestas o más, y valor contra el cierre menos su error por encima de cero. Partidos desde septiembre de 2026.

| Liga | Partidos | Apuestas | Valor al cierre |
|---|---|---|---|
| Championship | 150 | 84 | +2,0% ±0,6 |
| Escocia | 92 | 41 | +1,6% ±0,7 |
| Serie B (Italia) | 150 | 65 | +1,5% ±0,6 |
| Turquía | 117 | 43 | +1,3% ±0,7 |
| League One | 150 | 51 | +1,1% ±0,7 |
| Bélgica | 102 | 42 | +1,0% ±0,9 |

Juntas: 326 apuestas, +1,5% ±0,3 al cierre; resultado real +12,5% ±8,9 en 143 (sin córners ni tarjetas), muy ruidoso.
### Segunda tanda (25-dic-2026)

Las 16 ligas poco comunes de la primera medición, ahora con 1.929 partidos de 2026 y la misma regla. Juntas:
675 apuestas, +2,1% ±0,3 al cierre (solo los partidos nuevos: 479, +2,2% ±0,3); resultado real +12,1% ±5,7 en 395.

| Liga | Apuestas | Valor al cierre | ¿Entra? |
|---|---|---|---|
| Finlandia | 30 | +5,8% ±1,2 | Sí |
| Rumania | 53 | +3,9% ±1,2 | Sí |
| Polonia | 37 | +3,6% ±1,0 | Sí |
| Noruega | 42 | +3,0% ±0,6 | Sí |
| Brasil | 88 | +2,9% ±0,5 | Sí |
| Corea del Sur | 39 | +2,5% ±1,2 | Sí |
| Ecuador | 47 | +2,5% ±1,2 | Sí |
| Croacia | 35 | +1,6% ±1,5 | Sí, por poco |
| Suecia | 49 | +1,2% ±0,9 | Sí |
| Bolivia | 19 | +6,8% ±2,0 | No: menos de 30 apuestas |
| Chile | 27 | +2,5% ±1,4 | No: menos de 30 apuestas |
| Irlanda | 45 | +0,6% ±1,1 | No |
| Argentina | 60 | +0,5% ±0,9 | No |
| Perú | 47 | +0,4% ±1,0 | No |
| Uruguay | 36 | -0,6% ±1,0 | No |
| Japón 2 | 21 | -1,4% ±1,7 | No |

Egipto, Emiratos, Marruecos, Tailandia y Copa de Turquía, medidas como grupo aparte (380 partidos, 82 apuestas):
+0,8% ±0,6, no pasa la regla de grupo y no entra ninguna. Egipto sola daba +2,3% ±1,0 con 30 apuestas: se
repitió con más partidos (abajo).

### Egipto y Arabia Saudita (27-dic-2026)

596 partidos de 2026, con la misma regla. A Egipto se le exigió además cumplirla solo con los partidos nuevos, porque los
87 ya vistos fueron el motivo para repetirla.

| Liga | Apuestas | Valor al cierre | ¿Entra? |
|---|---|---|---|
| Arabia Saudita | 160 | +1,5% ±0,6 | Sí |
| Egipto, todos | 134 | +1,1% ±0,8 | |
| Egipto, solo partidos nuevos | 104 | +0,8% ±1,0 | No |

Resultado real: Arabia +12,7% ±7,5; Egipto +2,1% ±9,1. En Arabia la app espera menos: sin córners ni tarjetas de BWIN,
que no consulta, queda en +0,9% ±0,6 (144 apuestas), y solo con Rushbet en +0,4% ±0,7 (128).

**League One sale del plan** (27-dic-2026): medida como trabaja la app queda en +0,4% ±0,7 (45 apuestas) y no cumple la
regla. Finlandia (+6,0% ±1,3, 27 apuestas) y Noruega (+2,2% ±0,6, 29) se mantienen: les falta muestra, no ventaja.
