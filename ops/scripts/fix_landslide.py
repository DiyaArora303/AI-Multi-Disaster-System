# save as fix_landslide.py and run: python fix_landslide.py
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
data_path  = os.path.join(ROOT, "data_pipeline", "processed", "landslides.csv")
model_path = os.path.join(ROOT, "backend", "models", "landslide", "landslide_model.pkl")
enc_path   = os.path.join(ROOT, "backend", "models", "landslide", "landslide_encoder.pkl")

df = pd.read_csv(data_path)
target_col   = "landslide_size"
feature_cols = ["latitude", "longitude"]
df = df[df[target_col] != "unknown"].dropna(subset=feature_cols + [target_col])
print(f"Clean rows: {len(df)}")

le = LabelEncoder()
df["label"] = le.fit_transform(df[target_col].astype(str))

X = df[feature_cols].values
y = df["label"].values
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                      random_state=42, eval_metric="mlogloss")
model.fit(X_train, y_train)

y_pred_test  = model.predict(X_test)
y_pred_train = model.predict(X_train)

f1_test  = f1_score(y_test,  y_pred_test,  average="macro", zero_division=0)
f1_train = f1_score(y_train, y_pred_train, average="macro", zero_division=0)
acc_test  = accuracy_score(y_test,  y_pred_test)
acc_train = accuracy_score(y_train, y_pred_train)

print(f"Train Macro F1 : {f1_train:.4f}  |  Train Acc: {acc_train*100:.1f}%")
print(f"Test  Macro F1 : {f1_test:.4f}  |  Test  Acc: {acc_test*100:.1f}%")

with open(model_path, "wb") as f: pickle.dump(model, f)
with open(enc_path,   "wb") as f: pickle.dump(le, f)
print("DONE — landslide model saved.")