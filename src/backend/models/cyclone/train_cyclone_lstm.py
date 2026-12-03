import pandas as pd
import numpy as np
import pickle
import os
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score

processed_file = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\data_pipeline\processed\landslides.csv"
model_path  = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\landslide\landslide_model.pkl"
encoder_path = r"C:\Users\Lenovo\Desktop\Work\Coding\AI-Multi-Disaster-System\backend\models\landslide\landslide_encoder.pkl"
os.makedirs(os.path.dirname(model_path), exist_ok=True)

df = pd.read_csv(processed_file)
print("Columns:", list(df.columns))
print("Shape:", df.shape)

# Drop rows where landslide_size is unknown or missing
df = df[df['landslide_size'].notna()]
df = df[df['landslide_size'] != 'unknown']
df = df[df['landslide_size'] != 'nan']

X = df[['latitude', 'longitude']].fillna(0).values

# Encode target labels
le = LabelEncoder()
y = le.fit_transform(df['landslide_size'].astype(str))

print(f"Classes: {list(le.classes_)}")
print(f"Clean rows: {len(X)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = XGBClassifier(
    n_estimators=100,
    random_state=42,
    eval_metric='mlogloss',
    use_label_encoder=False
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
f1  = f1_score(y_test, y_pred, average='macro', zero_division=0)
acc = accuracy_score(y_test, y_pred)

print(f"\n✅ Landslide Model Results:")
print(f"   Test Macro F1 : {f1:.4f}")
print(f"   Test Accuracy : {acc*100:.1f}%")
print(f"   (Paper claims F1=0.89)")

# Save both model and encoder with pickle
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
with open(encoder_path, 'wb') as f:
    pickle.dump(le, f)

print(f"\n✅ Saved model   : {model_path}")
print(f"✅ Saved encoder : {encoder_path}")
```

**Run it:**
```
python backend/models/landslide/train_landslide.py