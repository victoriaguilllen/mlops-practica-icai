import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import mlflow
import mlflow.sklearn

N_ESTIMATORS = 100

iris = datasets.load_iris()
X, y = iris.data, iris.target

mlflow.set_experiment("repaso-examen")

with mlflow.start_run():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(model, "model.pkl")
    mlflow.log_param("n_estimators", N_ESTIMATORS)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(
        model,
        name="random-forest-model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )
    

    print(f"Modelo entrenado y precisión: {accuracy:.4f}")