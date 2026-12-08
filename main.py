"""
Proyecto final - Fundamentos de IA
Autenticación de cultivar de vino (3 clases) a partir de análisis químico.
Datos reales: UCI Wine (Forina et al.), incluidos en scikit-learn. Sin datos personales.

Uso:  python main.py
Salidas en ./resultados/: metricas.json, matriz_confusion.png, casos_prueba.csv
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUT = "resultados"
os.makedirs(OUT, exist_ok=True)

# 1) Datos -------------------------------------------------------------
data = load_wine(as_frame=True)
X, y = data.data, data.target
names = list(data.target_names)
print(f"Muestras: {X.shape[0]} | Variables: {X.shape[1]} | Clases: {names}")
print("Valores nulos:", int(X.isna().sum().sum()))

# 2) Partición: 70% entrenamiento (con CV para ajustar) / 30% prueba final
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)

# 3) Modelos -----------------------------------------------------------
baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)

logreg = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, random_state=SEED))
logreg.fit(X_tr, y_tr)

grid = GridSearchCV(
    RandomForestClassifier(random_state=SEED),
    {"n_estimators": [100, 300], "max_depth": [None, 4, 8],
     "min_samples_leaf": [1, 2]},
    cv=5, scoring="f1_macro")
grid.fit(X_tr, y_tr)  # el ajuste usa SOLO entrenamiento
rf = grid.best_estimator_
print("Mejores hiperparámetros RF:", grid.best_params_)

# 4) Evaluación en datos no vistos --------------------------------------
resultados = {}
for nombre, m in [("Linea_base (clase mayoritaria)", baseline),
                  ("Regresion logistica", logreg),
                  ("Random Forest", rf)]:
    p = m.predict(X_te)
    resultados[nombre] = {
        "accuracy": round(accuracy_score(y_te, p), 4),
        "f1_macro": round(f1_score(y_te, p, average="macro"), 4)}
    print(f"{nombre:32s} acc={resultados[nombre]['accuracy']:.3f} "
          f"F1={resultados[nombre]['f1_macro']:.3f}")

pred = rf.predict(X_te)
print("\n", classification_report(y_te, pred, target_names=names))
ConfusionMatrixDisplay.from_predictions(
    y_te, pred, display_labels=names, cmap="Blues")
plt.title("Random Forest - conjunto de prueba (n=%d)" % len(y_te))
plt.tight_layout()
plt.savefig(f"{OUT}/matriz_confusion.png", dpi=150)

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(
    ascending=False)
print("Top 5 variables:\n", imp.head(5).round(3))

# 5) Casos de prueba (2 representativos + 1 límite + 1 fuera de rango) ----
casos = {
    "Caso 1 - muestra tipica clase_0": X_te[y_te == 0].iloc[0],
    "Caso 2 - muestra tipica clase_2": X_te[y_te == 2].iloc[0],
}
# Caso límite: punto medio entre las medias de clase_0 y clase_1
casos["Caso 3 - limite (medio entre clase_0 y clase_1)"] = (
    X[y == 0].mean() + X[y == 1].mean()) / 2
# Caso fuera de rango: valores extremos (x3 de la media global)
casos["Caso 4 - fuera de rango (x3 media)"] = X.mean() * 3

filas = []
for nombre, fila in casos.items():
    proba = rf.predict_proba(fila.to_frame().T)[0]
    filas.append({"caso": nombre, "prediccion": names[int(np.argmax(proba))],
                  "confianza": round(float(proba.max()), 3),
                  **{f"p_{n}": round(float(p), 3)
                     for n, p in zip(names, proba)}})
df = pd.DataFrame(filas)
df.to_csv(f"{OUT}/casos_prueba.csv", index=False)
print("\n", df.to_string(index=False))

with open(f"{OUT}/metricas.json", "w", encoding="utf-8") as f:
    json.dump({"semilla": SEED, "n_train": len(y_tr), "n_test": len(y_te),
               "mejores_params_rf": grid.best_params_,
               "cv_f1_macro_train": round(grid.best_score_, 4),
               "resultados_test": resultados}, f, indent=2, ensure_ascii=False)

# 6) Guardar modelo y rangos de entrenamiento para el prototipo (predecir.py)
import joblib
joblib.dump({"modelo": rf, "variables": list(X.columns), "clases": names,
             "min": X_tr.min().to_dict(), "max": X_tr.max().to_dict(),
             "semilla": SEED}, "modelo.joblib")
print("\nModelo guardado en modelo.joblib")
