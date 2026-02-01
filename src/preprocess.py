import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_csv(BASE_DIR / "data/raw/loan_train.csv")
test  = pd.read_csv(BASE_DIR / "data/raw/loan_test.csv")

df = pd.concat([train, test], ignore_index=True)

# Drop useless ID column
df = df.drop("Loan_ID", axis=1)

# Drop missing values
df = df.dropna()

# Encode target
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

# Encode categorical features
cat_cols = ["Gender","Married","Dependents","Education","Self_Employed","Property_Area"]

le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Split X and y
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(scaler, BASE_DIR / "models/scaler.pkl")

# Save processed data
pd.DataFrame(X_scaled, columns=X.columns).to_csv(BASE_DIR / "data/processed/X.csv", index=False)
y.to_csv(BASE_DIR / "data/processed/y.csv", index=False)

print("Preprocessing complete. Features:", list(X.columns))
