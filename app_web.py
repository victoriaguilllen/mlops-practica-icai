import os
import json
import requests
import streamlit as st

# La URL de la API viene de una variable de entorno (si no existe, usa la de por defecto)
API_URL = os.environ.get("API_URL", "http://localhost:5001/predict")

st.title("API de Predicción del Modelo Iris")
st.write("Mueve los deslizadores y pulsa el botón para predecir la especie.")

sepal_length = st.slider("Longitud del sépalo (cm)", 0.0, 10.0, 5.0)
sepal_width  = st.slider("Ancho del sépalo (cm)",    0.0, 10.0, 3.0)
petal_length = st.slider("Longitud del pétalo (cm)", 0.0, 10.0, 4.0)
petal_width  = st.slider("Ancho del pétalo (cm)",    0.0, 10.0, 1.0)

if st.button("Obtener Predicción"):
    payload = {"features": [sepal_length, sepal_width, petal_length, petal_width]}
    try:
        r = requests.post(API_URL, data=json.dumps(payload),
                          headers={"Content-Type": "application/json"})
        if r.status_code == 200:
            especies = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
            st.success(f"La predicción es: **{especies.get(r.json()['prediction'], 'Desconocida')}**")
        else:
            st.error(f"Error {r.status_code}: {r.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"No se pudo conectar con la API en {API_URL}: {e}")
