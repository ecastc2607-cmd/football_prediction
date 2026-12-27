# Entrar y retirarse con ganancia (27-dic-2026)

Idea del usuario: apostar a algo que se da pronto en la mayoría de los partidos y retirarse (cobro
anticipado) por encima de lo apostado.

**Datos:** 721 partidos (15-oct a 26-dic 2026) con cuotas de BWIN en vivo cada ~5 min. Mercados: 1X2, doble
oportunidad, más/menos 2.5 y ambos anotan. Córners y tarjetas quedan fuera: el historial en vivo no guarda
la línea. Las ofertas reales de cobro anticipado no se publican; se estima lo **justo**: apuesta × cuota de
entrada × probabilidad en vivo sin margen. La casa suele pagar eso o menos. (La fórmula "cuota de entrada ÷
cuota actual" infla el valor ~8%, porque la cuota en vivo ya trae margen; aun con ella el resultado es ~0%.)

**Entrar antes del partido, retirarse al llegar a la meta y, si no llega, esperar al final:**

| Meta | Llega al 15' | 30' | 45' | 90' | Gana | Pierde | ROI |
|---|---|---|---|---|---|---|---|
| +3% | 22% | 45% | 56% | 73% | 21% | 92% | -9.1 ±0.8 |
| +5% | 18% | 42% | 53% | 71% | 24% | 91% | -9.3 ±0.8 |
| +10% | 11% | 33% | 46% | 66% | 30% | 86% | -9.5 ±0.9 |
| +20% | 6% | 19% | 34% | 58% | 41% | 79% | -10.0 ±0.9 |

**Meta +5% y salir sí o sí en un minuto límite:** 15' -7.0, 30' -6.8, 45' -6.7, 60' -7.2, 75' -7.2, 90' -7.7,
final -9.3. No hay un minuto que gane; salir al 45' es el menos malo. Entrar en vivo es igual o peor (min. 60 y
esperar al final: -14.1 ±1.6).

**Si al 45' no llegó:** se recupera 67% de lo apostado saliendo ahí; esperar al final deja 61% en promedio
(40% de las veces llega a +5% en el segundo tiempo).

**Búsqueda de reglas:** 4,968 combinaciones de mercado, cuota, entrada, meta y salida. 131 ganaban hasta el
24-nov; solo 9 siguieron ganando después, y las 50 mejores perdieron 6.3% en promedio. Correlación entre
las dos mitades: 0.06 (azar).

# Favorito que va perdiendo

Ver `src/comebacks.py` (alerta de En vivo). Primera vez que un favorito (50%+) va perdiendo: ganó 36% (BWIN
decía 33%), ROI +11% ±21; no perdió 60% (BWIN 60%), ROI -5% ±8 (128 partidos). Volver a medir con ~400.
