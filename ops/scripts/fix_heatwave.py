# save as fix_heatwave.py and run: python fix_heatwave.py
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

df = pd.read_csv("data_pipeline/processed/heatwave_processed.csv")
df = df.dropna()
df['tmax_lag1']     = df['tmax'].shift(1)
df['tmax_lag2']     = df['tmax'].shift(2)
df['tmax_lag3']     = df['tmax'].shift(3)
df['anomaly_lag1']  = df['anomaly'].shift(1)
df = df.dropna()

feature_cols = ['anomaly', 'tmax_lag1', 'tmax_lag2', 'tmax_lag3', 'anomaly_lag1']
target_col   = 'tmax'

X = df[feature_cols].values
y = df[target_col].values
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = Ridge(alpha=1.0)
model.fit(X_train_s, y_train)

y_pred_train = model.predict(X_train_s)
y_pred_test  = model.predict(X_test_s)

rmse_train = float(np.sqrt(np.mean((y_train - y_pred_train)**2)))
rmse_test  = float(np.sqrt(np.mean((y_test  - y_pred_test)**2)))
mae_test   = float(np.mean(np.abs(y_test - y_pred_test)))
r2_test    = float(r2_score(y_test, y_pred_test))

print(f"Train RMSE : {rmse_train:.4f}°C")
print(f"Test  RMSE : {rmse_test:.4f}°C")
print(f"Test  MAE  : {mae_test:.4f}°C")
print(f"Test  R²   : {r2_test:.4f}")

rolling_mean = pd.Series(y_test).rolling(7, min_periods=1).mean().values
hw_actual    = (y_test      > rolling_mean + 5).astype(int)
hw_predicted = (y_pred_test > rolling_mean + 5).astype(int)
acc = float(np.mean(hw_actual == hw_predicted))
print(f"Heatwave Detection Accuracy: {acc*100:.1f}%")

os.makedirs("backend/models/heatwave", exist_ok=True)
with open("backend/models/heatwave/heatwave_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("backend/models/heatwave/heatwave_scaler.pkl", "wb") as f:
    pickle.dump({'scaler': scaler, 'feature_cols': feature_cols}, f)
print("DONE — heatwave model saved.")