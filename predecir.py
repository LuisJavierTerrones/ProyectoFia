"""
Prototipo: clasifica el cultivar de un vino a partir de 13 mediciones químicas.
Flujo: ENTRADA (valores) -> VALIDACIÓN de rangos -> MODELO -> SALIDA (clase + confianza).

Requiere haber ejecutado antes:  python main.py   (genera modelo.joblib)

Uso:
  python predecir.py --demo                      # demostración con casos de ejemplo
  python predecir.py --valores 13.2 2.77 2.51 18.5 96 1.04 2.57 0.5 1.55 6.9 0.98 2.1 650
  python predecir.py --csv muestras.csv          # CSV con las 13 columnas
  python predecir.py                             # modo interactivo
Orden de variables: ver datos/diccionario_datos.csv
"""
import argparse
import sys

import joblib
import pandas as pd

UMBRAL_CONFIANZA = 0.70   # por debajo se sugiere revisión humana
MARGEN_RECHAZO = 0.10     # fuera de [min,max] +/- 10% del rango -> se rechaza

try:
    M = joblib.load("modelo.joblib")
except FileNotFoundError:
    sys.exit("No se encontró modelo.joblib. Ejecuta primero: python main.py")

VARS, MODELO = M["variables"], M["modelo"]
CLASES = [str(c) for c in M["clases"]]


def validar(valores):
    """Devuelve (errores, advertencias) para una lista de 13 valores."""
    errores, avisos = [], []
    if len(valores) != len(VARS):
        return [f"Se esperaban {len(VARS)} valores y se recibieron {len(valores)}."], []
    for v, x in zip(VARS, valores):
        lo, hi = M["min"][v], M["max"][v]
        margen = (hi - lo) * MARGEN_RECHAZO
        if x < lo - margen or x > hi + margen:
            errores.append(f"{v}={x} fuera de rango plausible [{lo:.2f}, {hi:.2f}]")
        elif x < lo or x > hi:
            avisos.append(f"{v}={x} fuera del rango de entrenamiento [{lo:.2f}, {hi:.2f}]")
    return errores, avisos


def predecir(valores, etiqueta="Muestra"):
    print(f"\n--- {etiqueta} ---")
    errores, avisos = validar(valores)
    if errores:
        print("ENTRADA RECHAZADA (no se predice):")
        for e in errores:
            print("  -", e)
        return None
    fila = pd.DataFrame([valores], columns=VARS)
    proba = MODELO.predict_proba(fila)[0]
    k = int(proba.argmax())
    print(f"Predicción: {CLASES[k]}  (confianza {proba[k]:.1%})")
    print("Probabilidades:", {c: round(float(p), 3) for c, p in zip(CLASES, proba)})
    for a in avisos:
        print("ADVERTENCIA:", a)
    if proba[k] < UMBRAL_CONFIANZA:
        print(f"ATENCIÓN: confianza < {UMBRAL_CONFIANZA:.0%}. Se recomienda revisión del laboratorio.")
    return CLASES[k], float(proba[k])


def demo():
    datos = pd.read_csv("datos/vino_uci.csv")
    X = datos[VARS]
    for c in (0, 1, 2):
        predecir(X[datos.target == c].iloc[0].tolist(), f"Caso típico (real: class_{c})")
    limite = ((X[datos.target == 0].mean() + X[datos.target == 1].mean()) / 2).tolist()
    predecir(limite, "Caso límite (entre class_0 y class_1)")
    predecir((X.mean() * 3).tolist(), "Caso fuera de rango (x3 la media)")


def interactivo():
    print("Ingresa los valores de la muestra:")
    vals = []
    for v in VARS:
        while True:
            try:
                vals.append(float(input(f"  {v} [{M['min'][v]:.2f} - {M['max'][v]:.2f}]: ")))
                break
            except ValueError:
                print("  Valor no numérico, intenta de nuevo.")
    predecir(vals, "Muestra ingresada")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clasificador de cultivar de vino")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--valores", nargs="+", type=float)
    ap.add_argument("--csv")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.valores:
        predecir(a.valores)
    elif a.csv:
        df = pd.read_csv(a.csv)
        faltan = [v for v in VARS if v not in df.columns]
        if faltan:
            sys.exit(f"Al CSV le faltan columnas: {faltan}")
        for i, fila in df[VARS].iterrows():
            predecir(fila.tolist(), f"Fila {i + 1}")
    else:
        interactivo()
