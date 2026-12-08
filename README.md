# Autenticación de cultivar de vino con aprendizaje supervisado

Proyecto final de **Fundamentos de Inteligencia Artificial**.
Autor: Luis Javier Terrones Muñoz (proyecto individual).

## 1. Problema y objetivo

- **Contexto:** en la industria vinícola, verificar de qué cultivar de uva proviene un vino es parte del control de calidad y de la autenticidad del producto.
- **Usuario beneficiario:** personal de laboratorio o control de calidad de una bodega.
- **Entrada:** 13 mediciones del análisis químico de una muestra de vino.
- **Salida:** clase del cultivar (`class_0`, `class_1` o `class_2`) con la probabilidad asociada.
- **Objetivo medible:** superar una línea base de clase mayoritaria y alcanzar un F1 macro >= 0.90 en datos de prueba no usados durante el ajuste.

## 2. Datos

| Aspecto | Detalle |
|---|---|
| Fuente | UCI Machine Learning Repository, *Wine* (Aeberhard y Forina; Institute of Pharmaceutical and Food Analysis and Technologies, Génova, Italia) |
| Acceso | Copia incluida en scikit-learn (`sklearn.datasets.load_wine`); también en `datos/vino_uci.csv` |
| Tamaño | 178 muestras, 13 variables predictoras, 1 variable objetivo |
| Clases | class_0 = 59, class_1 = 71, class_2 = 48 |
| Calidad | Sin valores nulos; todas las variables son numéricas |
| Información sensible | Ninguna. No hay datos personales |
| Licencia | CC BY 4.0 (indicada por UCI). Cita: Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J. Evidencia en `datos/LICENCIA_Y_FUENTE.md` |
| Datos sintéticos | No se usan. Los datos son reales |

El diccionario de datos está en `datos/diccionario_datos.csv`.

## 3. Método

1. **Partición:** 70% entrenamiento (124) y 30% prueba (54), estratificada, semilla 42.
2. **Línea base:** `DummyClassifier` (clase mayoritaria).
3. **Modelo de comparación:** regresión logística con estandarización.
4. **Modelo principal:** Random Forest, ajustado con `GridSearchCV` (5 pliegues, F1 macro) usando **solo** el conjunto de entrenamiento.
5. **Evaluación:** accuracy, F1 macro, reporte por clase y matriz de confusión sobre el conjunto de prueba, que no se usó para ajustar nada.
6. **Casos de prueba:** dos casos típicos, un caso límite (punto medio entre `class_0` y `class_1`) y un caso fuera de rango (3 veces la media global).

## 4. Estructura del repositorio

```
proyecto_fia/
├── main.py                  # Entrenamiento, evaluación y casos de prueba (genera modelo.joblib)
├── predecir.py              # Prototipo: entrada -> validación -> predicción -> salida
├── .gitignore
├── requirements.txt         # Dependencias
├── README.md
├── datos/
│   ├── vino_uci.csv         # Copia del dataset
│   ├── diccionario_datos.csv
│   └── LICENCIA_Y_FUENTE.md
└── resultados/              # Se genera al ejecutar main.py
    ├── metricas.json
    ├── matriz_confusion.png
    └── casos_prueba.csv
```

## 5. Cómo ejecutarlo

Requiere Python 3.9 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

El script imprime las métricas en consola, guarda la evidencia en `resultados/` y genera `modelo.joblib`. Con la semilla fija (42) los resultados son reproducibles.

### Prototipo (flujo completo)

```bash
python predecir.py --demo        # casos de ejemplo (típicos, límite y fuera de rango)
python predecir.py --valores 13.2 2.77 2.51 18.5 96 1.04 2.57 0.5 1.55 6.9 0.98 2.1 650
python predecir.py --csv muestras.csv
python predecir.py               # modo interactivo
```

Flujo: **entrada** de 13 mediciones -> **validación** de rangos (rechaza valores imposibles) -> **modelo** Random Forest -> **salida** con clase, probabilidades y aviso de revisión si la confianza es menor a 70%. El orden de las variables está en `datos/diccionario_datos.csv`.

## 6. Resultados (conjunto de prueba, n = 54)

| Modelo | Accuracy | F1 macro |
|---|---|---|
| Línea base (clase mayoritaria) | 0.389 | 0.187 |
| Regresión logística | 0.982 | 0.983 |
| Random Forest | 1.000 | 1.000 |

F1 macro promedio en validación cruzada (solo entrenamiento) del mejor Random Forest: 0.976.

## 7. Limitaciones y riesgos

- El conjunto de prueba es pequeño (54 muestras), así que un 100% **no** garantiza buen desempeño en producción.
- El dataset es pequeño, de una sola región y de un solo periodo; podría no generalizar a otros viñedos o cosechas.
- El modelo no detecta entradas anómalas: el caso fuera de rango se clasificó con confianza alta (0.78).
  *Mitigación implementada en `predecir.py`:* se validan los rangos antes de predecir (la entrada fuera de rango se rechaza) y se avisa cuando la confianza es menor a 70%. El modelo en sí sigue sin detectar anomalías sutiles dentro del rango.
- No se evaluó con vinos de otros orígenes ni con equipos de medición distintos.

## 8. Uso de herramientas generativas

Se usó un asistente de IA generativa (Claude, de Anthropic) como apoyo para estructurar el proyecto y redactar el código base y la documentación. El autor revisó el código, ejecutó el prototipo y verificó los resultados reportados.
