"""
Pipeline del proyecto final (Ruta A) sobre el CSV de partidas de Conecta 4.

Etapas que cubre:
    1. Pregunta y auditoría      -> carga y revisión del CSV
    2. Limpieza                  -> reglas de dominio (valores imposibles)
    3. Atípicos                  -> IQR (se marcan, NO se borran)
    4. Partición sin fuga        -> 70/15/15 POR PARTIDA
    5. Referencia vs. modelo     -> baseline (media) vs. regresión lineal
                                    A) features originales
                                    B) + amenazas jugables (feature nuevo)

Uso:
    python pipeline_conecta4.py --csv partidas_conecta4.csv

Requiere: pip install pandas numpy
"""
import argparse

import numpy as np
import pandas as pd

# Modelo A: features originales
FEATURES_A = ["jugada", "turno_O", "x_lineas3", "o_lineas3", "x_lineas2",
              "o_lineas2", "x_centro", "o_centro", "dif_izq", "dif_der"]
# Modelo B: separa las líneas de 3 en JUGABLES ahora (el hueco se puede llenar ya) y
# NO jugables (el hueco tiene una casilla vacía debajo), y agrega la interacción con el
# turno: una amenaza jugable solo gana si le toca mover a ese jugador.
NUEVOS = ["x_l3_jug", "o_l3_jug", "x_l3_noj", "o_l3_noj",
          "x_l3_jug_mueve_x", "o_l3_jug_mueve_o"]
FEATURES_B = ["jugada", "turno_O", "x_lineas2", "o_lineas2", "x_centro",
              "o_centro", "dif_izq", "dif_der"] + NUEVOS
SEMILLA = 42


def titulo(texto):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


def tiene_ficha_flotando(tablero):
    """True si hay una ficha con una casilla vacía justo debajo (imposible por gravedad)."""
    return any(tablero[f * 7 + c] != "0" and tablero[(f + 1) * 7 + c] == "0"
               for c in range(7) for f in range(5))


def _ventanas():
    """Las 69 ventanas de 4 casillas consecutivas (igual que en el generador)."""
    v = []
    for f in range(6):
        for c in range(7):
            for df, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= f + 3 * df < 6 and 0 <= c + 3 * dc < 7:
                    v.append([(f + i * df, c + i * dc) for i in range(4)])
    return v


VENTANAS = _ventanas()


def amenazas_jugables(tablero):
    """Cuenta líneas de 3 (con un hueco) separando si el hueco se puede jugar YA.
    Un hueco es jugable si está en la fila de abajo o tiene una ficha justo debajo."""
    res = {"x_l3_jug": 0, "o_l3_jug": 0, "x_l3_noj": 0, "o_l3_noj": 0}
    for w in VENTANAS:
        vals = [tablero[f * 7 + c] for f, c in w]
        for jugador, pref in (("1", "x"), ("2", "o")):
            otro = "2" if jugador == "1" else "1"
            if otro in vals or vals.count(jugador) != 3:
                continue
            f, c = w[vals.index("0")]
            jugable = f == 5 or tablero[(f + 1) * 7 + c] != "0"
            res[f"{pref}_l3_{'jug' if jugable else 'noj'}"] += 1
    return res


def agregar_amenazas(df):
    nuevos = pd.DataFrame(list(df["tablero"].map(amenazas_jugables)), index=df.index)
    df = df.join(nuevos)
    df["x_l3_jug_mueve_x"] = df["x_l3_jug"] * (df["turno"] == 1)
    df["o_l3_jug_mueve_o"] = df["o_l3_jug"] * (df["turno"] == 2)
    return df


def mae(y, yhat):
    """MAE = (1/n) * sum(|y - yhat|)"""
    return float(np.mean(np.abs(y - yhat)))


# ------------------------------------------------ Etapa 1: auditoría -------
def etapa1_auditoria(df):
    titulo("ETAPA 1: AUDITORÍA DEL CSV CRUDO")
    print(f"Filas: {len(df)} | Columnas: {df.shape[1]} | Partidas: {df['id_partida'].nunique()}")
    print("\nTipos de dato:")
    print(df.dtypes.to_string())
    print("\nValores faltantes por columna:")
    print(df.isna().sum().to_string())
    print(f"\nFilas duplicadas: {df.duplicated().sum()}")
    print("\nRangos (min / máx):")
    print(df.agg(["min", "max"]).T.to_string())
    print("\nBalance de la variable objetivo por FILA (resultado):")
    print(df["resultado"].value_counts().sort_index().to_string())
    por_partida = df.groupby("id_partida")["resultado"].first()
    print("\nBalance por PARTIDA (+1 gana X, 0 empate, -1 gana O):")
    print(por_partida.value_counts().sort_index().to_string())


# ------------------------------------------------ Etapa 2: limpieza --------
def etapa2_limpieza(df):
    titulo("ETAPA 2: LIMPIEZA (REGLAS DE DOMINIO)")
    # Cada regla marca como True las filas IMPOSIBLES
    reglas = {
        "jugada fuera de 1..41": ~df["jugada"].between(1, 41),
        "turno distinto de 1 o 2": ~df["turno"].isin([1, 2]),
        "resultado distinto de -1, 0, 1": ~df["resultado"].isin([-1, 0, 1]),
        "conteos de líneas negativos": (df[["x_lineas3", "o_lineas3", "x_lineas2", "o_lineas2"]] < 0).any(axis=1),
        "más de 6 fichas en la columna central": (df["x_centro"] + df["o_centro"]) > 6,
        # X mueve primero: tras la jugada k hay ceil(k/2) fichas de X y floor(k/2) de O,
        # así que (fichas X - fichas O) = k % 2. Equivale a "diferencia de fichas <= 1".
        "diferencia de fichas X-O incorrecta": (df["dif_izq"] + df["dif_der"] + df["x_centro"] - df["o_centro"]) != (df["jugada"] % 2),
        # Si acaba de jugar X (jugada impar), el turno siguiente debe ser O (2), y viceversa
        "turno inconsistente con la jugada": df["turno"] != (1 + df["jugada"] % 2),
    }
    # Reglas que usan el tablero completo (texto de 42 caracteres)
    if "tablero" in df.columns:
        reglas["tablero que no mide 42 casillas"] = df["tablero"].str.len() != 42
        reglas["fichas en tablero distintas de la jugada"] = df["tablero"].map(lambda s: 42 - s.count("0")) != df["jugada"]
        reglas["ficha flotando"] = df["tablero"].map(tiene_ficha_flotando)
    imposibles = pd.Series(False, index=df.index)
    for nombre, mascara in reglas.items():
        print(f"{nombre:<45} {int(mascara.sum()):>8} filas")
        imposibles |= mascara
    print(f"\nTotal de filas imposibles descartadas: {int(imposibles.sum())}")
    limpio = df[~imposibles].copy()
    limpio["turno_O"] = (limpio["turno"] == 2).astype(int)
    print(f"Filas que quedan: {len(limpio)}")
    return limpio


# ------------------------------------------------ Etapa 3: atípicos --------
def etapa3_atipicos(df):
    titulo("ETAPA 3: ATÍPICOS CON IQR (SE MARCAN, NO SE BORRAN)")
    print(f"{'feature':<12}{'Q1':>7}{'Q3':>7}{'límite inf':>12}{'límite sup':>12}{'marcadas':>10}{'%':>7}")
    for col in ["x_lineas3", "o_lineas3", "x_lineas2", "o_lineas2",
                "x_centro", "o_centro", "dif_izq", "dif_der"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        print(f"{col:<12}{q1:>7.1f}{q3:>7.1f}{lo:>12.1f}{hi:>12.1f}{n:>10}{100 * n / len(df):>6.1f}%")
    print("\nSon valores extremos pero POSIBLES (p. ej. muchas líneas de 3 en partidas")
    print("avanzadas): hay que investigarlos, no borrarlos a ciegas.")


# ------------------------------------------------ Etapa 4: partición -------
def etapa4_particion(df):
    titulo("ETAPA 4: PARTICIÓN SIN FUGA (POR PARTIDA, 70/15/15)")
    rng = np.random.default_rng(SEMILLA)
    ids = rng.permutation(df["id_partida"].unique())
    n = len(ids)
    ids_train = set(ids[: int(0.70 * n)])
    ids_val = set(ids[int(0.70 * n): int(0.85 * n)])
    train = df[df["id_partida"].isin(ids_train)]
    val = df[df["id_partida"].isin(ids_val)]
    test = df[~df["id_partida"].isin(ids_train | ids_val)]
    for nombre, parte in (("entrenamiento", train), ("validación", val), ("prueba", test)):
        print(f"{nombre:<14} {parte['id_partida'].nunique():>6} partidas | {len(parte):>7} filas")
    # Verificación: ninguna partida aparece en dos conjuntos
    assert not (set(train["id_partida"]) & set(val["id_partida"]))
    assert not (set(train["id_partida"]) & set(test["id_partida"]))
    assert not (set(val["id_partida"]) & set(test["id_partida"]))
    print("Verificación: ninguna partida aparece en dos conjuntos. OK")
    return train, val, test


# ------------------------------------------------ Etapa 5: baseline/modelo -
def ajustar_lineal(X, y):
    """Mínimos cuadrados con intercepto: w = argmin ||Xw - y||^2."""
    A = np.column_stack([X, np.ones(len(X))])
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w


def predecir_lineal(w, X):
    return np.column_stack([X, np.ones(len(X))]) @ w


def evaluar(feats, train, val, test):
    y_tr = train["resultado"].to_numpy(float)
    w = ajustar_lineal(train[feats].to_numpy(float), y_tr)
    return w, predecir_lineal(w, val[feats].to_numpy(float)), predecir_lineal(w, test[feats].to_numpy(float))


def acierto_signo(y, yhat):
    mask = y != 0  # se ignoran los empates
    return 100 * float(np.mean(np.sign(yhat[mask]) == y[mask]))


def etapa5_modelo(train, val, test):
    titulo("ETAPA 5: BASELINE VS. REGRESIÓN LINEAL (A vs. B)")
    y_tr, y_va, y_te = (d["resultado"].to_numpy(float) for d in (train, val, test))

    media = y_tr.mean()
    base_va, base_te = np.full_like(y_va, media), np.full_like(y_te, media)
    print(f"Baseline = media de entrenamiento = {media:.4f}")

    w_a, a_va, a_te = evaluar(FEATURES_A, train, val, test)
    w_b, b_va, b_te = evaluar(FEATURES_B, train, val, test)

    print(f"\n{'Modelo':<36}{'MAE val':>9}{'MAE prueba':>12}{'Acierto signo':>15}")
    filas = [("Baseline (media)", base_va, base_te),
             ("A) Lineal, features originales", a_va, a_te),
             ("B) Lineal, + amenazas jugables", b_va, b_te)]
    for nombre, p_va, p_te in filas:
        print(f"{nombre:<36}{mae(y_va, p_va):>9.4f}{mae(y_te, p_te):>12.4f}{acierto_signo(y_te, p_te):>14.1f}%")

    mb, ma, mbase = mae(y_te, b_te), mae(y_te, a_te), mae(y_te, base_te)
    print(f"\nReducción del MAE en prueba frente al baseline:  A) {100 * (mbase - ma) / mbase:.1f}%   B) {100 * (mbase - mb) / mbase:.1f}%")
    print(f"Mejora de B sobre A (MAE en prueba): {100 * (ma - mb) / ma:.1f}%")

    print("\nPesos del modelo B:")
    for nombre, peso in zip(FEATURES_B + ["b (intercepto)"], w_b):
        print(f"  {nombre:<18} {peso:>9.4f}")

    # Guardar predicciones (modelo B) para la autopsia de la Etapa 6
    cols = ["id_partida", "jugada", "turno", "tablero"] + FEATURES_A[2:] + NUEVOS
    sal = test[cols].copy()
    sal["y_real"] = y_te
    sal["y_predicho"] = b_te
    sal["y_predicho_A"] = a_te
    sal["error_abs"] = np.abs(y_te - b_te)
    sal["error_abs_A"] = np.abs(y_te - a_te)
    sal.to_csv("predicciones_prueba.csv", index=False)
    print("\nGuardado: predicciones_prueba.csv (modelo B, para la autopsia de la Etapa 6)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="partidas_conecta4.csv")
    args = ap.parse_args()

    # dtype=str en "tablero" para no perder los ceros a la izquierda
    df = pd.read_csv(args.csv, dtype={"tablero": str})
    etapa1_auditoria(df)
    limpio = etapa2_limpieza(df)
    limpio = agregar_amenazas(limpio)
    etapa3_atipicos(limpio)
    train, val, test = etapa4_particion(limpio)
    etapa5_modelo(train, val, test)


if __name__ == "__main__":
    main()
