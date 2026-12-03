import pandas as pd
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
import pickle

ROOT = os.path.dirname(os.path.abspath(__file__))

data_path  = os.path.join(ROOT, "data_pipeline", "processed", "cyclones.csv")
model_path = os.path.join(ROOT, "backend", "models", "cyclone", "cyclone_model.keras")
scaler_path = os.path.join(ROOT, "backend", "models", "cyclone", "cyclone_scaler.pkl")

df = pd.read_csv(data_path)
print(f"Shape   : {df.shape}")
print(f"Columns : {list(df.columns)}")

# Find columns
lat_col  = [c for c in df.columns if 'lat'  in c.lower()][0]
lon_col  = [c for c in df.columns if 'lon'  in c.lower()][0]
name_col = [c for c in df.columns if 'name' in c.lower()]
name_col = name_col[0] if name_col else None

print(f"Lat: {lat_col} | Lon: {lon_col} | Name: {name_col}")

df = df[[name_col, lat_col, lon_col]].dropna() if name_col else df[[lat_col, lon_col]].dropna()
df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
df = df.dropna()

SEQ_LEN = 5

# Build sequences per storm track (keeps geography meaningful)
X_all, y_all = [], []

if name_col:
    for name, group in df.groupby(name_col):
        coords = group[[lat_col, lon_col]].values.astype(float)
        if len(coords) < SEQ_LEN + 1:
            continue
        for i in range(SEQ_LEN, len(coords)):
            X_all.append(coords[i-SEQ_LEN:i])
            y_all.append(coords[i])
else:
    coords = df[[lat_col, lon_col]].values.astype(float)
    for i in range(SEQ_LEN, len(coords)):
        X_all.append(coords[i-SEQ_LEN:i])
        y_all.append(coords[i])

X_all = np.array(X_all)
y_all = np.array(y_all)
print(f"Sequences : {len(X_all)}")

# Shuffle before split so sequences from all storms mix
idx = np.random.RandomState(42).permutation(len(X_all))
X_all = X_all[idx]
y_all = y_all[idx]

split   = int(len(X_all) * 0.8)
X_train, X_test = X_all[:split], X_all[split:]
y_train, y_test = y_all[:split], y_all[split:]

# Scale
scaler = MinMaxScaler()
X_train_flat = X_train.reshape(-1, 2)
scaler.fit(X_train_flat)

X_train_norm = scaler.transform(X_train.reshape(-1, 2)).reshape(X_train.shape)
X_test_norm  = scaler.transform(X_test.reshape(-1,  2)).reshape(X_test.shape)
y_train_norm = scaler.transform(y_train)
y_test_norm  = scaler.transform(y_test)

# Model
model = Sequential([
    Input(shape=(SEQ_LEN, 2)),
    LSTM(128, return_sequences=True),
    LSTM(64),
    Dense(32, activation='relu'),
    Dense(2)
])
model.compile(optimizer='adam', loss='mse')
model.summary()

es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(
    X_train_norm, y_train_norm,
    validation_split=0.1,
    epochs=30,
    batch_size=64,
    callbacks=[es],
    verbose=1
)

# Evaluate
y_pred_norm = model.predict(X_test_norm, verbose=0)
y_pred = scaler.inverse_transform(y_pred_norm)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

errors = haversine_km(y_test[:,0], y_test[:,1], y_pred[:,0], y_pred[:,1])
mae_km  = float(np.mean(errors))
rmse_km = float(np.sqrt(np.mean(errors**2)))

print(f"\nTest MAE  : {mae_km:.2f} km")
print(f"Test RMSE : {rmse_km:.2f} km")

# Save
model.save(model_path)
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"Cyclone model saved to : {model_path}")
print(f"Scaler saved to        : {scaler_path}")