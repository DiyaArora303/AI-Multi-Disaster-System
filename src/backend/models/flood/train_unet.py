import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import pickle

processed_file = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\data_pipeline\processed\cyclones.csv"
model_path  = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\cyclone\cyclone_model.h5"
scaler_path = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\cyclone\cyclone_scaler.pkl"
os.makedirs(os.path.dirname(model_path), exist_ok=True)

df = pd.read_csv(processed_file, low_memory=False)
print("Columns:", list(df.columns))

# Find lat/lon columns
lat_col = [c for c in df.columns if 'lat' in c.lower()][0]
lon_col = [c for c in df.columns if 'lon' in c.lower()][0]
print(f"Using: {lat_col}, {lon_col}")

df[lat_col] = pd.to_numeric(df[lat_col], errors='coerce')
df[lon_col] = pd.to_numeric(df[lon_col], errors='coerce')
df = df[[lat_col, lon_col]].dropna()
print(f"Clean rows: {len(df)}")

coords = df.values.astype(np.float32)

# Normalize
scaler = MinMaxScaler()
coords_scaled = scaler.fit_transform(coords)

# Create sequences
SEQ_LEN = 3
X_seq, y_seq = [], []
for i in range(SEQ_LEN, len(coords_scaled)):
    X_seq.append(coords_scaled[i-SEQ_LEN:i])
    y_seq.append(coords_scaled[i])

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)

split = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# Build model — no time_major, works with all TF versions
model = Sequential([
    LSTM(64, activation='tanh', input_shape=(SEQ_LEN, 2), return_sequences=False),
    Dense(32, activation='relu'),
    Dense(2)
])
model.compile(optimizer='adam', loss='mse')
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# Evaluate
y_pred_scaled = model.predict(X_test, verbose=0)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_true = scaler.inverse_transform(y_test)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

errors = haversine_km(y_true[:,0], y_true[:,1], y_pred[:,0], y_pred[:,1])
mae_km = float(np.mean(errors))

print(f"\n✅ Cyclone Model Results:")
print(f"   Test MAE : {mae_km:.2f} km")
print(f"   (Paper claims MAE=12.4 km)")

model.save(model_path)
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n✅ Saved model  : {model_path}")
print(f"✅ Saved scaler : {scaler_path}")
```

**Run it:**
```
python backend/models/cyclone/train_cyclone.py