import joblib
import numpy as np

svm_linear = joblib.load("models/svm_linear.pkl")
svm_poly   = joblib.load("models/svm_poly.pkl")
svm_rbf    = joblib.load("models/svm_rbf.pkl")
scaler     = joblib.load("models/scaler.pkl")

def get_model(kernel):
    if kernel == "Linear":
        return svm_linear
    elif kernel == "Polynomial":
        return svm_poly
    else:
        return svm_rbf

def predict(features, kernel):
    model = get_model(kernel)
    X = np.array([features])
    X = scaler.transform(X)
    return model.predict(X)[0], model.decision_function(X)[0]
