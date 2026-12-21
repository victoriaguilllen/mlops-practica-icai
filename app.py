import joblib
import numpy as np
from flask import Flask, request, jsonify

# 1. Cargar el modelo UNA vez, al arrancar
try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    print("Error: 'model.pkl' no encontrado. Ejecuta antes el entrenamiento.")
    model = None

# 2. Crear la aplicación web
app = Flask(__name__)

# 3. Ruta /predict: solo acepta POST
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Modelo no cargado"}), 500
    try:
        data = request.get_json(force=True)                      # lee el JSON recibido
        features = np.array(data["features"]).reshape(1, -1)     # [5.1,3.5,1.4,0.2] -> matriz 1x4
        prediction = model.predict(features)                     # 0, 1 o 2
        return jsonify({"prediction": int(prediction[0])})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# 4. Arrancar el servidor
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
