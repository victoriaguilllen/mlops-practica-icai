import joblib
import numpy as np
from flask import Flask, request, jsonify, Response
from prometheus_client import Counter, generate_latest, CONTENT_TYPE_LATEST

# 1. Cargar el modelo UNA vez, al arrancar
try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    print("Error: 'model.pkl' no encontrado. Ejecuta antes el entrenamiento.")
    model = None

# 2. Crear la aplicación web
app = Flask(__name__)

# 3. Métrica: contador de predicciones por especie
PREDICTION_COUNTER = Counter(
    "iris_prediction_count",
    "Número de predicciones por especie",
    ["species"],
)
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

# 4. Ruta /predict: solo acepta POST
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Modelo no cargado"}), 500
    try:
        data = request.get_json(force=True)
        features = np.array(data["features"]).reshape(1, -1)
        prediction = int(model.predict(features)[0])
        PREDICTION_COUNTER.labels(species=SPECIES[prediction]).inc()
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# 5. Ruta /metrics: Prometheus viene aquí a leer los contadores
@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

# 6. Arrancar el servidor
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
