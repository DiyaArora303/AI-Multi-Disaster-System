import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.callbacks import EarlyStopping

ROOT = os.path.dirname(os.path.abspath(__file__))
data_path  = os.path.join(ROOT, "data_pipeline", "processed", "flood.npy")
model_path = os.path.join(ROOT, "backend", "models", "flood", "flood_model_fast.keras")

print("Loading flood data...")
data = np.load(data_path, mmap_mode='r')
print(f"Shape: {data.shape}")

N = min(len(data), 500)
if data.ndim == 4 and data.shape[-1] == 2:
    sample = np.array(data[:N])
    images = sample[..., 0:1].astype(np.float32)
    masks  = sample[..., 1:2].astype(np.float32)
elif data.ndim == 4:
    sample = np.array(data[:N]).astype(np.float32)
    images = sample
    masks  = (sample > 0.5).astype(np.float32)
else:
    sample = np.array(data[:N]).astype(np.float32)
    images = sample[..., np.newaxis]
    masks  = (images > 0.5).astype(np.float32)

if images.max() > 1.0: images = images / 255.0
if masks.max()  > 1.0: masks  = masks  / 255.0

TARGET_H, TARGET_W = 64, 64
if images.shape[1] != TARGET_H or images.shape[2] != TARGET_W:
    images = tf.image.resize(images, [TARGET_H, TARGET_W]).numpy()
    masks  = tf.image.resize(masks,  [TARGET_H, TARGET_W]).numpy()

n_channels = images.shape[-1]
split = int(N * 0.8)
X_train, X_test = images[:split], images[split:]
y_train, y_test = masks[:split],  masks[split:]

def build_unet(h, w, c):
    inp = Input(shape=(h, w, c))
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(inp)
    c1 = layers.Conv2D(16, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D()(c1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(32, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D()(c2)
    bn = layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    bn = layers.Conv2D(64, 3, activation='relu', padding='same')(bn)
    u1 = layers.UpSampling2D()(bn)
    u1 = layers.Concatenate()([u1, c2])
    c3 = layers.Conv2D(32, 3, activation='relu', padding='same')(u1)
    c3 = layers.Conv2D(32, 3, activation='relu', padding='same')(c3)
    u2 = layers.UpSampling2D()(c3)
    u2 = layers.Concatenate()([u2, c1])
    c4 = layers.Conv2D(16, 3, activation='relu', padding='same')(u2)
    c4 = layers.Conv2D(16, 3, activation='relu', padding='same')(c4)
    out = layers.Conv2D(1, 1, activation='sigmoid')(c4)
    return Model(inp, out)

model = build_unet(TARGET_H, TARGET_W, n_channels)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, validation_data=(X_test, y_test),
          epochs=20, batch_size=8,
          callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
          verbose=1)

y_pred = model.predict(X_test, verbose=0)
y_pred_bin = (y_pred > 0.5).astype(float)
y_true_bin = (y_test  > 0.5).astype(float)
intersection = np.sum(y_true_bin * y_pred_bin)
union        = np.sum(y_true_bin) + np.sum(y_pred_bin) - intersection
iou = intersection / (union + 1e-10)
print(f"\nTest IoU : {iou:.4f}  ({iou*100:.1f}%)")

model.save(model_path)
print(f"Flood model saved: {model_path}")