import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import pickle

# ── Dataset ──────────────────────────────────────────────────────────────────
# Dataset de diabetes (Pima Indians) - 768 pacientes
df = pd.read_csv("diabetes.csv")

print(f"Dataset cargado: {df.shape[0]} pacientes, {df.shape[1]} columnas")
print(df.head())

# Columnas: Pregnancies, Glucose, BloodPressure, SkinThickness,
#           Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome

# ── Preprocesamiento ──────────────────────────────────────────────────────────
# Algunos valores 0 son en realidad datos faltantes (glucosa, presión, etc.)
cols_con_ceros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_con_ceros] = df[cols_con_ceros].replace(0, np.nan)
df[cols_con_ceros] = df[cols_con_ceros].fillna(df[cols_con_ceros].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ── Train / Test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Escalado ──────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Modelo ────────────────────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    random_state=42
)
model.fit(X_train_sc, y_train)

# ── Evaluación ────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {acc:.2%}")
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["Sin diabetes", "Con diabetes"]))

# ── Guardar modelo y scaler ───────────────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Guardar nombres de columnas para la app
feature_names = list(X.columns)
with open("features.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print("\nModelo guardado: model.pkl")
print("Scaler guardado: scaler.pkl")
