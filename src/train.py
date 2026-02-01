import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

X = pd.read_csv(BASE_DIR / "data/processed/X.csv")
y = pd.read_csv(BASE_DIR / "data/processed/y.csv").values.ravel()

models = {
    "linear": SVC(kernel="linear", probability=True),
    "poly":   SVC(kernel="poly", probability=True),
    "rbf":    SVC(kernel="rbf", probability=True)
}

for name, model in models.items():
    model.fit(X, y)
    joblib.dump(model, BASE_DIR / f"models/svm_{name}.pkl")

print("Models trained and saved")
