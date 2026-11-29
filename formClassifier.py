import streamlit as st
from joblib import load
import pandas as pd

# Cargar los modelos

modelos = {
    "Logistic Regression": load("Decision Tree Classifier.joblib"),
    "Decision Tree Classifier": load("Logistic Regression.joblib"),
    "SVC": load("SVC.joblib") 
}

st.title("Prediccion de transtorno del sueño")

# Formulario
nombre_u = st.text_input("Nombre","",key="nombre")
genero = st.selectbox("Genero", ["Masculino", "Femenino"], key="genero")
edad = st.number_input("Edad",min_value=1, max_value=110, value=18, key="edad")

ocupacion = st.selectbox("Ocupación", ["Ingeniero de software", "Doctor", "Asesor de ventas", "Maestro", "Enfermera", "Ingeniero(a)", "Contador(a)", "Científico", "Abogado", "Vendedora", "Gerente"], key="ocupacion")

dur_suenio = st.number_input("Duración del sueño (0 - 10 Hrs)", min_value=0.0, max_value=10.0, value=8.0, key="du_suenio")
cal_suenio = st.number_input("Calidad del sueño (0 - 10)", min_value=0, max_value=10, value=5, key="ca_suenio")

actividad = st.number_input("Tiempo de actividad física diaria (0 - 90 min)", min_value=0, max_value=90, value=30, key="actividad")
estres = st.number_input("Nivel de estrés (0 - 8)", min_value=0, max_value=8, value=3, key="estres") 
imc = st.selectbox("Categoría de IMC", ["Normal", "Sobrepeso", "Obesidad", "Peso Normal"], key="imc")
presion = st.text_input("Presión arterial (100-160 / 60-100)", "140/90", key="presion")
fc = st.number_input("Frecuencia cardíaca (60 - 100)", min_value=60, max_value=100, value=75, key="fc")
pasos = st.number_input("Pasos diarios (3K - 10K)", min_value=3000, max_value=10000, value=3000, key="pasos")

resultados = []

if st.button("Predecir con los modelos"):
    input_data = pd.DataFrame({
        "Género": [genero],
        "Edad": [edad],
        "Ocupación": [ocupacion],

        "Duración del sueño": [dur_suenio],
        "Calidad del sueño": [cal_suenio],

        "Nivel de actividad física": [actividad],
        "Nivel de estrés": [estres],
        "Categoría de IMC": [imc],
        "Presión arterial": [presion],
        "Frecuencia cardíaca": [fc],
        "Pasos diarios": [pasos]
    })

    st.subheader("Resultados de la prediccion")
    st.write(f"Estimado {nombre_u}, estos son tus resultados para cada modelo de ML:")

    for nombreModelo, modelo in modelos.items():
        pred = modelo.predict(input_data)
        resultados.append({
            "Modelo": nombreModelo,
            "Transtorno del sueño": f"{pred[0]}"
        })

df_resultado = pd.DataFrame(resultados)

tabla_html = df_resultado.to_html(index=False, classes="styled_table")

css = """
<style>
    .styled_table{
        border-collapse: collapse;
        font-family: sans-serif;
        font-size: 16px
    }

</style>
"""

st.markdown(css+tabla_html, unsafe_allow_html=True)
