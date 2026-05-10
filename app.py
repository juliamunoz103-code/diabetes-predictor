import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# ── Configuración ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictor de Diabetes",
    page_icon="🩺",
    layout="wide"
)

# ── Cargar modelo ─────────────────────────────────────────────────────────────
@st.cache_resource
def cargar_modelo():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = cargar_modelo()

# ── Dataset para gráficas ─────────────────────────────────────────────────────
@st.cache_data
def cargar_datos():
    return pd.read_csv("diabetes.csv")

df = cargar_datos()

# ── Encabezado ────────────────────────────────────────────────────────────────
st.title("🩺 Predictor de Riesgo de Diabetes")
st.caption("Modelo de Machine Learning entrenado con 768 pacientes · Random Forest · 78% accuracy")
st.divider()

# ── Layout: formulario izquierda, resultado derecha ───────────────────────────
col_form, col_result = st.columns([1, 1], gap="large")

with col_form:
    st.subheader("Datos del paciente")

    pregnancies = st.slider("Número de embarazos", 0, 17, 2)
    glucose     = st.slider("Glucosa en sangre (mg/dL)", 50, 200, 110,
                            help="Concentración de glucosa en plasma a las 2 horas")
    bp          = st.slider("Presión arterial diastólica (mmHg)", 24, 122, 70)
    skin        = st.slider("Grosor del pliegue cutáneo (mm)", 0, 99, 20)
    insulin     = st.slider("Insulina sérica (mu U/ml)", 0, 846, 79)
    bmi         = st.slider("Índice de masa corporal (BMI)", 18.0, 67.0, 31.0, step=0.1)
    dpf         = st.slider("Función de pedigrí de diabetes", 0.08, 2.42, 0.47, step=0.01,
                            help="Historial familiar de diabetes")
    age         = st.slider("Edad (años)", 21, 81, 33)

    predecir = st.button("🔍 Predecir riesgo", use_container_width=True, type="primary")

with col_result:
    st.subheader("Resultado")

    if predecir:
        entrada = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        entrada_sc = scaler.transform(entrada)

        prediccion = model.predict(entrada_sc)[0]
        probabilidad = model.predict_proba(entrada_sc)[0]
        prob_diabetes = probabilidad[1] * 100
        prob_sano     = probabilidad[0] * 100

        # Resultado principal
        if prediccion == 1:
            st.error(f"### ⚠️ Alto riesgo de diabetes")
            st.markdown(f"**Probabilidad estimada: {prob_diabetes:.1f}%**")
        else:
            st.success(f"### ✅ Bajo riesgo de diabetes")
            st.markdown(f"**Probabilidad estimada de diabetes: {prob_diabetes:.1f}%**")

        # Gauge de probabilidad
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_diabetes,
            number={"suffix": "%", "font": {"size": 36}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#E24B4A" if prediccion == 1 else "#1D9E75"},
                "steps": [
                    {"range": [0,  40], "color": "#E1F5EE"},
                    {"range": [40, 65], "color": "#FAEEDA"},
                    {"range": [65,100], "color": "#FCEBEB"},
                ],
                "threshold": {
                    "line": {"color": "#888", "width": 2},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ))
        fig_gauge.update_layout(
            height=250,
            margin=dict(t=20, b=10, l=30, r=30),
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Comparativa con el dataset
        st.markdown("**Comparativa con el dataset de entrenamiento:**")
        promedios = df.groupby("Outcome")[["Glucose","BMI","Age"]].mean().round(1)
        comp = pd.DataFrame({
            "Variable": ["Glucosa", "BMI", "Edad"],
            "Este paciente": [glucose, bmi, age],
            "Promedio sin diabetes": [promedios.loc[0,"Glucose"], promedios.loc[0,"BMI"], promedios.loc[0,"Age"]],
            "Promedio con diabetes": [promedios.loc[1,"Glucose"], promedios.loc[1,"BMI"], promedios.loc[1,"Age"]],
        })
        st.dataframe(comp, hide_index=True, use_container_width=True)

    else:
        st.info("Ajusta los valores del paciente y haz clic en **Predecir riesgo**.")

        # Mostrar importancia de variables mientras espera
        st.markdown("**Variables más importantes para el modelo:**")
        feature_names = ["Embarazos","Glucosa","Presión","Piel","Insulina","BMI","Pedigrí","Edad"]
        importancias  = model.feature_importances_
        fig_imp = px.bar(
            x=importancias,
            y=feature_names,
            orientation="h",
            color=importancias,
            color_continuous_scale="Teal",
            labels={"x": "Importancia", "y": ""}
        )
        fig_imp.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# ── Explorador del dataset ────────────────────────────────────────────────────
st.subheader("Explorador del dataset de entrenamiento")
col1, col2 = st.columns(2)

with col1:
    var_x = st.selectbox("Eje X", ["Glucose","BMI","Age","BloodPressure","Insulin"], index=0)
with col2:
    var_y = st.selectbox("Eje Y", ["BMI","Glucose","Age","BloodPressure","Insulin"], index=0)

df_plot = df.copy()
df_plot["Diagnóstico"] = df_plot["Outcome"].map({0: "Sin diabetes", 1: "Con diabetes"})

fig_scatter = px.scatter(
    df_plot, x=var_x, y=var_y,
    color="Diagnóstico",
    color_discrete_map={"Sin diabetes": "#1D9E75", "Con diabetes": "#E24B4A"},
    opacity=0.6,
    labels={var_x: var_x, var_y: var_y}
)
fig_scatter.update_layout(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=10, b=10)
)
st.plotly_chart(fig_scatter, use_container_width=True)

st.caption("Modelo con fines demostrativos. No reemplaza diagnóstico médico profesional.")
