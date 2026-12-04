"""
Generador de datos para el proyecto final de IA (Ruta A).

Simula partidas de Conecta 4 entre jugadores semialeatorios y guarda un CSV
con UNA FILA POR TABLERO NO TERMINAL: features del tablero + resultado final.

Uso:
    python generar_partidas_conecta4.py --n 5000 --semilla 42 --salida partidas_conecta4.csv

Convenciones:
    - Tablero de 6 filas x 7 columnas; fila 0 = arriba, fila 5 = abajo.
    - 0 = vacío, 1 = X (mueve primero), 2 = O.
    - resultado (y): +1 gana X, 0 empate, -1 gana O.
    - tablero: 42 caracteres (fila 0 a 5, de izquierda a derecha) solo para dibujar
      los tableros en la autopsia; NO es una variable de entrada del modelo.
"""
import argparse
import csv
import random

FILAS, COLS = 6, 7
X, O = 1, 2


# ---------------------------------------------------------------- Juego ----
def nuevo_tablero():
    return [[0] * COLS for _ in range(FILAS)]


def columnas_legales(t):
    return [c for c in range(COLS) if t[0][c] == 0]


def soltar(t, col, jugador):
    """Deja caer una ficha en la columna; devuelve la fila donde cayó."""
    for f in range(FILAS - 1, -1, -1):
        if t[f][col] == 0:
            t[f][col] = jugador
            return f
    raise ValueError("columna llena")


def quitar(t, fila, col):
    t[fila][col] = 0


def _ventanas():
    """Las 69 ventanas de 4 casillas consecutivas (horizontal, vertical, diagonales)."""
    v = []
    for f in range(FILAS):
        for c in range(COLS):
            for df, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                fin_f, fin_c = f + 3 * df, c + 3 * dc
                if 0 <= fin_f < FILAS and 0 <= fin_c < COLS:
                    v.append([(f + i * df, c + i * dc) for i in range(4)])
    return v


VENTANAS = _ventanas()


def hay_cuatro(t, jugador):
    return any(all(t[f][c] == jugador for f, c in w) for w in VENTANAS)


# ------------------------------------------------------------- Features ----
def features(t):
    """Números calculados SOLO con el tablero actual (sin mirar el futuro)."""
    cuenta = {X: {2: 0, 3: 0}, O: {2: 0, 3: 0}}
    for w in VENTANAS:
        vals = [t[f][c] for f, c in w]
        for j in (X, O):
            otro = O if j == X else X
            if otro in vals:
                continue  # ventana bloqueada por el rival
            n = vals.count(j)
            if n in (2, 3):
                cuenta[j][n] += 1  # el resto de la ventana está vacío

    def fichas(j, cols):
        return sum(t[f][c] == j for f in range(FILAS) for c in cols)

    return {
        "x_lineas3": cuenta[X][3],
        "o_lineas3": cuenta[O][3],
        "x_lineas2": cuenta[X][2],
        "o_lineas2": cuenta[O][2],
        "x_centro": fichas(X, [3]),
        "o_centro": fichas(O, [3]),
        # diferencia X - O por zona (la zona central ya está en x_centro/o_centro)
        "dif_izq": fichas(X, [0, 1, 2]) - fichas(O, [0, 1, 2]),
        "dif_der": fichas(X, [4, 5, 6]) - fichas(O, [4, 5, 6]),
    }


# ------------------------------------------------------------ Jugadores ----
def elegir_columna(t, jugador, rng, epsilon=0.1):
    """Semialeatorio: gana si puede, bloquea si el rival gana, si no azar.
    Con probabilidad epsilon juega totalmente al azar (para variar las partidas)."""
    legales = columnas_legales(t)
    if rng.random() < epsilon:
        return rng.choice(legales)
    rival = O if jugador == X else X
    for objetivo in (jugador, rival):  # primero ganar, luego bloquear
        for c in legales:
            f = soltar(t, c, objetivo)
            gana = hay_cuatro(t, objetivo)
            quitar(t, f, c)
            if gana:
                return c
    return rng.choice(legales)


# ------------------------------------------------------------ Simulación ----
def simular_partida(rng):
    """Devuelve (filas_features, resultado). Solo guarda tableros NO terminales."""
    t = nuevo_tablero()
    jugador = X
    filas = []
    for jugada in range(1, FILAS * COLS + 1):
        col = elegir_columna(t, jugador, rng)
        soltar(t, col, jugador)
        if hay_cuatro(t, jugador):
            return filas, (1 if jugador == X else -1)
        if jugada == FILAS * COLS:
            break
        siguiente = O if jugador == X else X
        fila = {"jugada": jugada, "turno": siguiente,
                "tablero": "".join(str(t[f][c]) for f in range(FILAS) for c in range(COLS))}
        fila.update(features(t))
        filas.append(fila)
        jugador = siguiente
    return filas, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="número de partidas")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--salida", default="partidas_conecta4.csv")
    args = ap.parse_args()

    rng = random.Random(args.semilla)
    cols = ["id_partida", "jugada", "turno", "x_lineas3", "o_lineas3",
            "x_lineas2", "o_lineas2", "x_centro", "o_centro",
            "dif_izq", "dif_der", "resultado", "tablero"]
    total, conteo = 0, {1: 0, 0: 0, -1: 0}
    with open(args.salida, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for pid in range(args.n):
            filas, res = simular_partida(rng)
            conteo[res] += 1
            for fila in filas:
                fila.update({"id_partida": pid, "resultado": res})
                w.writerow(fila)
                total += 1
    print(f"Partidas: {args.n} | filas: {total} | archivo: {args.salida}")
    print(f"Gana X: {conteo[1]} | Empates: {conteo[0]} | Gana O: {conteo[-1]}")


if __name__ == "__main__":
    main()
