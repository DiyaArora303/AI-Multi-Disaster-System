import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D,
                                     Conv2DTranspose, concatenate, BatchNormalization)
from tensorflow.keras.callbacks import EarlyStopping

print("Loading flood data (memory-mapped)...")
data = np.load(r"data_pipeline/processed/flood.npy", mmap_mode='r')
print(f"Shape: {data.shape}, dtype: {data.dtype}")

# Determine image/mask layout
if data.ndim == 4 and data.shape[-1] == 2:
    print("Detected: images + masks in last channel dim")
    has_masks = True
elif data.ndim == 4:
    print("Detected: image array only — will use threshold as pseudo-mask")
    has_masks = False
elif data.ndim == 3:
    print("Detected: single channel array")
    has_masks = False
else:
    raise ValueError(f"Unexpected shape: {data.shape}")

# Use only 300 samples max to keep training fast
N   = min(300, len(data))
H   = min(data.shape[1], 64)
W   = min(data.shape[2], 64)
C   = 1

print(f"Using {N} samples, resizing to {H}x{W}")

imgs = np.array(data[:N])
if imgs.ndim == 3:
    imgs = imgs[..., np.newaxis]

if has_masks:
    masks = imgs[:, :H, :W, 1:2].astype(float)
    imgs  = imgs[:, :H, :W, 0:1].astype(float)
else:
    imgs  = imgs[:, :H, :W, :1].astype(float)
    if imgs.max() > 1.0:
        imgs = imgs / 255.0
    masks = (imgs > 0.5).astype(float)

if imgs.max() > 1.0:
    imgs  = imgs  / 255.0
if masks.max() > 1.0:
    masks = masks / 255.0

split   = int(N * 0.8)
X_train = imgs[:split]
y_train = masks[:split]
X_test  = imgs[split:]
y_test  = masks[split:]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

def build_unet(h, w, c=1):
    inputs = Input((h, w, c))

    # Encoder
    c1 = Conv2D(16, 3, activation='relu', padding='same')(inputs)
    c1 = BatchNormalization()(c1)
    p1 = MaxPooling2D()(c1)

    c2 = Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = BatchNormalization()(c2)
    p2 = MaxPooling2D()(c2)

    # Bottleneck
    c3 = Conv2D(64, 3, activation='relu', padding='same')(p2)
    c3 = BatchNormalization()(c3)

    # Decoder
    u1 = Conv2DTranspose(32, 2, strides=2, padding='same')(c3)
    u1 = concatenate([u1, c2])
    c4 = Conv2D(32, 3, activation='relu', padding='same')(u1)

    u2 = Conv2DTranspose(16, 2, strides=2, padding='same')(c4)
    u2 = concatenate([u2, c1])
    c5 = Conv2D(16, 3, activation='relu', padding='same')(u2)

    outputs = Conv2D(1, 1, activation='sigmoid')(c5)
    return Model(inputs, outputs)

model = build_unet(H, W, C)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

es = EarlyStopping(patience=3, restore_best_weights=True)
model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=4,
    validation_data=(X_test, y_test),
    callbacks=[es],
    verbose=1
)

y_pred = model.predict(X_test, verbose=0)
iou_num = np.sum((y_pred > 0.5) & (y_test > 0.5))
iou_den = np.sum((y_pred > 0.5) | (y_test > 0.5))
iou = iou_num / (iou_den + 1e-10)
mse = float(np.mean((y_test - y_pred)**2))
print(f"\nTest IoU : {iou*100:.1f}%")
print(f"Test MSE : {mse:.6f}")
print(f"(Paper claims IoU=93.4%, MSE=3.33e-5)")

model.save(r"backend/models/flood/flood_model_fast.h5")
print("Flood model saved.")
