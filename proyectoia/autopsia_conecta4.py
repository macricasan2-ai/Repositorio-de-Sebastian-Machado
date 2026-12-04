"""
Etapa 6: autopsia de los errores en el conjunto de PRUEBA.

Lee predicciones_prueba.csv (lo genera pipeline_conecta4.py) y muestra:
    1. MAE por tramo de la partida (¿en qué momento se equivoca más?)
    2. Los 3 peores errores, con el tablero dibujado en la terminal
    3. Una gráfica: predicción promedio por jugada según quién ganó de verdad

Uso:
    python autopsia_conecta4.py
    python autopsia_conecta4.py --emoji      (tableros con círculos de colores)

Requiere: pip install pandas matplotlib   (matplotlib es opcional, solo para la gráfica)
"""
import argparse
import sys

import pandas as pd

TRAMOS = [(1, 10), (11, 20), (21, 30), (31, 41)]


def dibujar(tablero, emoji=False):
    simbolos = {"0": "⚪" if emoji else ".",
                "1": "🔴" if emoji else "X",
                "2": "🟡" if emoji else "O"}
    sep = " " if emoji else "  "
    for f in range(6):
        print("   " + sep.join(simbolos[tablero[f * 7 + c]] for c in range(7)))
    print("   " + sep.join(str(c + 1) for c in range(7)))


def mae_por_tramo(df):
    print("=" * 70)
    print("ERROR POR TRAMO DE LA PARTIDA (MAE en prueba)")
    print("=" * 70)
    tiene_a = "error_abs_A" in df.columns
    print(f"{'jugadas':<10}{'filas':>8}{'MAE (B)':>10}" + (f"{'MAE (A)':>10}" if tiene_a else ""))
    for a, b in TRAMOS + [(1, 41)]:
        parte = df[df["jugada"].between(a, b)]
        if len(parte):
            nombre = "todas" if (a, b) == (1, 41) else f"{a:>3} a {b:<4}"
            linea = f"{nombre:<10}{len(parte):>8}{parte['error_abs'].mean():>10.4f}"
            if tiene_a:
                linea += f"{parte['error_abs_A'].mean():>10.4f}"
            print(linea)
    print("(B = modelo con amenazas jugables; A = modelo original)")


def peores_errores(df, emoji, k=3):
    print("\n" + "=" * 70)
    print(f"LOS {k} PEORES ERRORES (un tablero por partida)")
    print("=" * 70)
    peores = (df.sort_values("error_abs", ascending=False)
                .drop_duplicates("id_partida")
                .head(k))
    for i, (_, r) in enumerate(peores.iterrows(), 1):
        quien = "X" if r["turno"] == 1 else "O"
        real = {1: "gana X", 0: "empate", -1: "gana O"}[int(r["y_real"])]
        print(f"\n#{i} | partida {int(r['id_partida'])} | jugada {int(r['jugada'])} | mueve {quien}")
        print(f"   real: {real} (y = {r['y_real']:+.0f}) | predicho: {r['y_predicho']:+.3f} | error: {r['error_abs']:.3f}")
        dibujar(r["tablero"], emoji)
        print(f"   líneas de 3 -> X: {int(r['x_lineas3'])}  O: {int(r['o_lineas3'])} | "
              f"líneas de 2 -> X: {int(r['x_lineas2'])}  O: {int(r['o_lineas2'])} | "
              f"centro -> X: {int(r['x_centro'])}  O: {int(r['o_centro'])}")
        if "x_l3_jug" in r:
            print(f"   líneas de 3 JUGABLES ahora -> X: {int(r['x_l3_jug'])}  O: {int(r['o_l3_jug'])} | "
                  f"NO jugables -> X: {int(r['x_l3_noj'])}  O: {int(r['o_l3_noj'])}")


def grafica(df):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib no está instalado; se omite la gráfica: pip install matplotlib)")
        return
    plt.figure(figsize=(8, 4.5))
    for valor, etiqueta, color in ((1, "gana X (y = +1)", "tab:red"),
                                   (-1, "gana O (y = -1)", "tab:orange")):
        prom = df[df["y_real"] == valor].groupby("jugada")["y_predicho"].mean()
        plt.plot(prom.index, prom.values, label=etiqueta, color=color)
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Jugada")
    plt.ylabel("Predicción promedio del modelo")
    plt.title("Modelo B: ¿separa las partidas que gana X de las que gana O?")
    plt.legend()
    plt.tight_layout()
    plt.savefig("autopsia_prediccion_por_jugada.png", dpi=150)
    print("\nGráfica guardada: autopsia_prediccion_por_jugada.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="predicciones_prueba.csv")
    ap.add_argument("--emoji", action="store_true", help="dibujar con círculos de colores")
    args = ap.parse_args()

    if args.emoji:
        sys.stdout.reconfigure(encoding="utf-8")

    # dtype=str en "tablero" para no perder los ceros a la izquierda
    df = pd.read_csv(args.csv, dtype={"tablero": str})
    mae_por_tramo(df)
    peores_errores(df, args.emoji)
    grafica(df)


if __name__ == "__main__":
    main()
