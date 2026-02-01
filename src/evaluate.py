import pandas as pd
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent

# Load processed data
X = pd.read_csv(BASE_DIR / "data/processed/X.csv")
y = pd.read_csv(BASE_DIR / "data/processed/y.csv")

# Load models
models = {
    "Linear": joblib.load(BASE_DIR / "models/svm_linear.pkl"),
    "Polynomial": joblib.load(BASE_DIR / "models/svm_poly.pkl"),
    "RBF": joblib.load(BASE_DIR / "models/svm_rbf.pkl"),
}

for name, model in models.items():
    preds = model.predict(X)
    print(f"\n====== {name} Kernel ======")
    print(classification_report(y, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y, preds))
