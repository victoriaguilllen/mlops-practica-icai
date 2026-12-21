import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

N_ESTIMATORS = 100

# (2) Servidor MLflow desde variable de entorno
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI"))
mlflow.set_experiment("repaso-examen")

# (1) Datos desde el CSV versionado con DVC
iris = pd.read_csv("data/iris_dataset.csv")
X = iris.drop("target", axis=1)   # las 4 medidas
y = iris["target"]                # la especie (0, 1, 2)

with mlflow.start_run():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_param("n_estimators", N_ESTIMATORS)
    mlflow.log_metric("accuracy", accuracy)
    joblib.dump(model, "model.pkl")
    mlflow.sklearn.log_model(
        model,
        name="random-forest-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )
    print(f"Modelo entrenado y precisión: {accuracy:.4f}")

    # (3) Matriz de confusión → imagen → artefacto en MLflow
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Matriz de Confusión")
    plt.xlabel("Predicciones")
    plt.ylabel("Valores Reales")
    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    print("Matriz de confusión guardada y registrada")