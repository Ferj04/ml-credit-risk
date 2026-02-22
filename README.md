# 🏦 ML Credit Risk — Detección de Default Crediticio

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![Status](https://img.shields.io/badge/Status-En%20Desarrollo-yellow)

## 📌 Objetivo de Negocio

Predecir si un cliente bancario va a **incumplir su crédito (default)** antes de que se le otorgue el préstamo.

**¿Por qué importa?**
Un banco que presta dinero a clientes de alto riesgo pierde capital directamente. Detectar correctamente los defaults potenciales permite rechazar o ajustar las condiciones del crédito antes de que ocurra la pérdida.

**Decisión de negocio que habilita este modelo:**
> *"¿Le otorgamos el crédito a este cliente, y en qué condiciones?"*

---

## 📊 Dataset

| Atributo | Detalle |
|---|---|
| Fuente | German Credit Data — UCI Machine Learning Repository |
| Registros | 1,000 clientes |
| Variables | 24 features + 1 target |
| Target | `1` = Default (incumplimiento) / `0` = No Default |
| Desbalance | 70% No Default / 30% Default |

**Variables más importantes:**
- `duration` — Duración del crédito en meses
- `credit_amount` — Monto del crédito solicitado
- `age` — Edad del cliente
- `checking_status` — Estado de la cuenta corriente
- `credit_history` — Historial crediticio previo

---

## 🎯 Métrica Principal: RECALL

En detección de default, los errores **no tienen el mismo costo**:

| Error | Qué pasa | Costo |
|---|---|---|
| Falso Positivo | Rechazamos a un buen cliente | Perdemos un cliente |
| **Falso Negativo** | **Aprobamos a un mal cliente** | **Perdemos el dinero prestado** ❌ |

→ El Falso Negativo es mucho más costoso.
→ **Maximizamos Recall** (detectar la mayor cantidad posible de defaults reales).

---

## 📈 Resultados por Modelo

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Baseline — Logistic Regression** | 0.77 | 0.69 | 0.55 | 0.61 | 0.80 |
| Random Forest *(Semana 2)* | — | — | — | — | — |
| XGBoost *(Semana 2)* | — | — | — | — | — |

> **Conclusión Semana 1:** El baseline establece un ROC-AUC de 0.80.
> El Recall de 0.55 es el principal problema — el modelo no detecta el 45% de los defaults reales.
> Semana 2 apunta a Recall > 0.70 con XGBoost + ajuste de threshold.

---

## 🗂️ Estructura del Proyecto

```
ml-credit-risk/
├── data/
│   └── german_credit.csv          # Dataset (no subir a Git)
├── notebooks/
│   └── 01_baseline_logreg.ipynb   # EDA + Baseline Logistic Regression
├── src/
│   ├── features.py                # Feature engineering (Semana 5)
│   └── train.py                   # Script de entrenamiento (Semana 4)
├── models/
│   ├── baseline_logreg.joblib     # Modelo baseline guardado
│   ├── class_distribution.png     # Gráfico desbalance de clases
│   ├── numeric_distributions.png  # Distribuciones de variables
│   ├── correlation_matrix.png     # Matriz de correlación
│   └── evaluation_plots.png       # Confusion matrix + probabilidades
├── .gitignore
└── README.md
```

---

## 🚀 Cómo Ejecutar

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/ml-credit-risk.git
cd ml-credit-risk
```

### 2. Crear entorno virtual e instalar dependencias
```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 3. Descargar el dataset
Descargar desde [UCI ML Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
y colocarlo en `data/german_credit.csv`

### 4. Ejecutar el notebook
```bash
jupyter notebook notebooks/01_baseline_logreg.ipynb
```

---

## 📦 Dependencias

```
pandas==2.1.0
numpy==1.25.0
scikit-learn==1.3.0
matplotlib==3.7.0
seaborn==0.12.0
joblib==1.3.0
jupyter==1.0.0
```

---

## 🗺️ Roadmap del Proyecto

- [x] **Semana 1** — EDA + Baseline Logistic Regression
- [ ] **Semana 2** — Random Forest + XGBoost + Manejo de desbalance
- [ ] **Semana 3** — Cross-validation + SHAP + Detección de data leakage
- [ ] **Semana 4** — sklearn Pipeline completo + train.py reproducible
- [ ] **Semana 5** — Feature Engineering (Python + SQL + Spark)
- [ ] **Semana 6** — Pipeline ETL → ML automatizado
- [ ] **Semana 7-8** — MLflow tracking y Model Registry
- [ ] **Semana 9-10** — FastAPI + Docker
- [ ] **Semana 11** — Deploy en AWS/GCP
- [ ] **Semana 12** — Monitoreo + Portfolio final

---

## 👤 Autor

**Fernando** — Data Engineer en transición a ML Engineer
- Stack actual: SQL avanzado · Python · Cloud AWS · Spark/Databricks
- Meta: ML Engineer Jr con enfoque en producción y MLOps

---

*Proyecto desarrollado como parte del roadmap DE → ML Engineer · 2026*
