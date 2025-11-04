# 03_train_min.py
# ─────────────────────────────────────────────────────────
# Entrena un REGRESSOR (salida continua 1–5) en modo silencioso.
# Lee datasets de artifacts/datasets y guarda el modelo + historial.
# ─────────────────────────────────────────────────────────

import os, json, random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# =========================
# Paso 1: Cargar datos y artefactos
# =========================
ROOT     = os.path.abspath(os.path.dirname(__file__))
DS_DIR   = os.path.join(ROOT, "artifacts", "datasets")
PP_DIR   = os.path.join(ROOT, "artifacts", "preprocess")
MODEL_DIR= os.path.join(ROOT, "artifacts", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Datasets
X_train = np.load(os.path.join(DS_DIR, "X_train.npz"))["X_train"]
X_val   = np.load(os.path.join(DS_DIR, "X_val.npz"))["X_val"]
y_train = np.load(os.path.join(DS_DIR, "y_train.npy"))
y_val   = np.load(os.path.join(DS_DIR, "y_val.npy"))

# class_weight (para clasificador más adelante; aquí no se usa)
cw_path = os.path.join(PP_DIR, "class_weight.json")
class_weight = None
if os.path.exists(cw_path):
    with open(cw_path) as f:
        class_weight = {int(k): float(v) for k, v in json.load(f).items()}

print("[INFO] Shapes:")
print("   X_train:", X_train.shape, "| y_train:", y_train.shape)
print("   X_val:  ", X_val.shape,   " | y_val:  ", y_val.shape)
n_features = X_train.shape[1]
n_classes  = int(len(np.unique(y_train)))
print(f"[INFO] n_features={n_features} | n_classes={n_classes}")

# Checks mínimos
assert X_train.shape[0] == y_train.shape[0]
assert X_val.shape[0]   == y_val.shape[0]
assert X_train.shape[1] == X_val.shape[1]
assert not np.isnan(X_train).any() and not np.isnan(X_val).any()

# =========================
# Paso 2: Semillas & device
# =========================
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for g in gpus:
            tf.config.experimental.set_memory_growth(g, True)
        print(f"[INFO] GPU detectada: {len(gpus)} dispositivo(s). Memoria en growth mode.")
    else:
        print("[INFO] sin GPU (CPU).")
except Exception as e:
    print("[WARN] no se pudo configurar memoria GPU:", e)

# =========================
# Paso 3: Callbacks (sin TensorBoard)
# =========================
early  = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
reduce = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
ckpt_reg = callbacks.ModelCheckpoint(
    os.path.join(MODEL_DIR, "regressor_min.keras"),
    monitor="val_loss", save_best_only=True
)

# =========================
# Paso 4: Modelo REGRESSOR
# =========================
def build_regressor(input_dim: int) -> keras.Model:
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="linear")(x)  # salida continua 1–5
    model = keras.Model(inputs, outputs, name="regressor_min")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse")
        ]
    )
    return model

reg = build_regressor(n_features)
print(reg.summary())

# =========================
# ENTRENAMIENTO SILENCIOSO
# =========================
print("[INFO] 🚀 Entrenando modelo REGRESSOR (modo silencioso)...")

hist_reg = reg.fit(
    X_train, y_train.astype("float32"),
    validation_data=(X_val, y_val.astype("float32")),
    epochs=200,
    batch_size=256,
    callbacks=[early, reduce, ckpt_reg],  # sin TensorBoard
    verbose=0                              # 0 = sin progreso por epoch
)

# Guardar historial
np.save(os.path.join(MODEL_DIR, "hist_reg_min.npy"),
        np.array([hist_reg.history], dtype=object), allow_pickle=True)

best_epoch = int(np.argmin(hist_reg.history["val_loss"])) + 1
best_val_loss = float(min(hist_reg.history["val_loss"]))
best_mae = float(hist_reg.history["val_mae"][best_epoch-1])
best_rmse = float(hist_reg.history["val_rmse"][best_epoch-1])

print("✅ Regressor entrenado y guardado en artifacts/models/regressor_min.keras")
print(f"🏁 Mejor epoch: {best_epoch}")
print(f"📉 val_loss={best_val_loss:.4f} | val_mae={best_mae:.4f} | val_rmse={best_rmse:.4f}")

