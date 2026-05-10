# Predictor de Riesgo de Diabetes 🩺

App de Machine Learning que predice el riesgo de diabetes a partir de datos clínicos de un paciente.

## Modelo

- **Algoritmo:** Random Forest Classifier
- **Dataset:** 768 pacientes (Pima Indians Diabetes)
- **Accuracy:** ~78%
- **Variables:** glucosa, BMI, edad, presión arterial, insulina, embarazos, grosor de piel, pedigrí familiar

## Funcionalidades

- Formulario interactivo con sliders para ingresar datos del paciente
- Predicción con probabilidad estimada y gauge visual
- Comparativa del paciente vs promedios del dataset
- Importancia de variables del modelo
- Explorador del dataset con scatter plot interactivo

## Ejecutar localmente

```bash
pip install -r requirements.txt
python train_model.py   # entrena y guarda el modelo
streamlit run app.py
```

## Estructura

```
diabetes_predictor/
├── app.py             # App Streamlit
├── train_model.py     # Entrenamiento del modelo
├── diabetes.csv       # Dataset
├── model.pkl          # Modelo entrenado (generado)
├── scaler.pkl         # Scaler (generado)
├── requirements.txt
└── README.md
```

> Con fines demostrativos. No reemplaza diagnóstico médico profesional.
