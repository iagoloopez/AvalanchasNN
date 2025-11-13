import os, json, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, callbacks, optimizers, models
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             mean_absolute_error, mean_squared_error,
                             confusion_matrix)
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# =========================
# Paths and artifacts
# =========================
DATA_DIR    = "artifacts/datasets"
PP_DIR      = "artifacts/preprocess"
MODELS_DIR  = "artifacts/models"
REPORTS_DIR = "artifacts/reports"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# =========================
# Data loading
# =========================
X_train = np.load(os.path.join(DATA_DIR, "X_train.npz"))["X_train"].astype("float32")
X_val   = np.load(os.path.join(DATA_DIR, "X_val.npz"))["X_val"].astype("float32")
X_test  = np.load(os.path.join(DATA_DIR, "X_test.npz"))["X_test"].astype("float32")
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy")).astype("int32")
y_val   = np.load(os.path.join(DATA_DIR, "y_val.npy")).astype("int32")
y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy")).astype("int32")

# We convert 1–5 -> 0–4 (sparse)
y_train_c = (y_train - 1).astype("int32")
y_val_c   = (y_val   - 1).astype("int32")
y_test_c  = (y_test  - 1).astype("int32")

# =========================
# Equivalent normalization
# =========================
normalizer = layers.Normalization()
normalizer.adapt(X_train)

# =========================
# Class weights
# =========================
with open(os.path.join(PP_DIR, "class_weight.json")) as f:
    cw_1_5 = json.load(f)
# Reindex to 0..4
class_weight = {int(k)-1: float(v) for k, v in cw_1_5.items()}
print("[INFO] class_weight:", class_weight)

# =========================
# Callbacks for training
# =========================
MAX_EPOCHS  = 120
PATIENCE_ES = 20
BATCH_SIZE  = 64
LR_BASE     = 1e-3

early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=PATIENCE_ES,
    restore_best_weights=True
)
reduce_lr  = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=6,
    min_lr=1e-5,
    verbose=0
)

# =========================
# Multilayer Perceptron builder
# =========================
def build_mlp(input_dim, widths, lr=LR_BASE):
    model = tf.keras.Sequential([layers.Input(shape=(input_dim,)), normalizer])
    for w in widths:
        model.add(layers.Dense(w, activation="relu"))
    model.add(layers.Dense(5, activation="softmax"))  # labels 1..5
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# =========================
# Architectures
# =========================
ARCHS = {
    "linear_softmax": dict(widths=[],              lr=LR_BASE),
    "mlp_1hidden_64": dict(widths=[64],            lr=LR_BASE),
    "mlp_small1":     dict(widths=[64, 32],        lr=LR_BASE),
    "mlp_small2":     dict(widths=[32, 64],        lr=LR_BASE),
    "mlp_medium":     dict(widths=[128, 64, 32],   lr=8e-4),
    "mlp_deep":       dict(widths=[256,128,64,32], lr=8e-4),
}

# =========================
# Metrics & confusion matrix
# =========================
CLASSES_1_5 = np.array([1, 2, 3, 4, 5])

def evaluate_probs(p, y_true_0_4, save_prefix=None):
    # For operating the network, both the targets and the outputs are in the 0–4 range;
    # for evaluation we convert them here to 1–5.
    y_true_1_5 = y_true_0_4 + 1
    pred_0_4 = np.argmax(p, axis=1)
    pred_1_5 = pred_0_4 + 1

    acc = accuracy_score(y_true_1_5, pred_1_5)
    _, _, f1, _ = precision_recall_fscore_support(
        y_true_1_5, pred_1_5, labels=CLASSES_1_5, zero_division=0
    )
    macro_f1 = f1.mean()

    expected = np.sum(p * np.arange(1, 6), axis=1)
    mae = mean_absolute_error(y_true_1_5, expected)
    rmse = mean_squared_error(y_true_1_5, expected) ** 0.5

    # Normalized confusion matrix
    if save_prefix is not None:
        cm = confusion_matrix(y_true_1_5, pred_1_5, labels=CLASSES_1_5)
        cm = cm.astype("float")
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1),
                            out=np.zeros_like(cm),
                            where=row_sums != 0)

        fig = plt.figure(figsize=(6, 5))
        plt.imshow(cm_norm, interpolation="nearest")
        plt.title("Normalized Confusion Matrix (per true class)")
        plt.colorbar()
        tick_marks = np.arange(len(CLASSES_1_5))
        plt.xticks(tick_marks, CLASSES_1_5)
        plt.yticks(tick_marks, CLASSES_1_5)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                plt.text(j, i, f"{cm_norm[i, j]:.2f}",
                         ha="center", va="center")
        plt.tight_layout()
        png_path = f"{save_prefix}_cm_norm.png"
        fig.savefig(png_path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    #   accuracy   -> percentage of exact hits (prediction == true value)
    #   macro_f1   -> mean F1-score across all classes (balances precision and recall)
    #   mae_ord    -> mean absolute error between true value and expected value of the prediction
    #                 (useful when treating the problem as ordinal: how much the model overshoots or undershoots)
    #   rmse_ord   -> root mean squared error between true value and expected value
    #                 (penalizes large errors more strongly)
    #   f1_c1..f1_c5 -> individual F1-score for each class (1, 2, 3, 4, 5)
    return dict(
        accuracy=acc, macro_f1=macro_f1,
        mae_ord=mae, rmse_ord=rmse,
        f1_c1=f1[0], f1_c2=f1[1], f1_c3=f1[2], f1_c4=f1[3], f1_c5=f1[4]
    )


# =========================
# Training and evaluation
# =========================
all_results = []

for name, cfg in ARCHS.items():
    print(f"\n===== Training Architecture: {name} =====")

    model = build_mlp(
        input_dim=X_train.shape[1],
        widths=cfg["widths"],
        lr=cfg.get("lr", LR_BASE)
    )

    ckpt_path = os.path.join(MODELS_DIR, f"{name}_best.keras")
    checkpoint = callbacks.ModelCheckpoint(
        ckpt_path, save_best_only=True, monitor="val_loss", verbose=0
    )

    history = model.fit(
        X_train, y_train_c,
        validation_data=(X_val, y_val_c),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weight,
        verbose=0,
        shuffle=True
    )

    best = models.load_model(ckpt_path)
    p_test = best.predict(X_test, verbose=0)

    prefix = os.path.join(REPORTS_DIR, name)
    metrics = evaluate_probs(p_test, y_test_c, save_prefix=prefix)

    metrics.update(dict(
        arch=name,
        epochs_run=len(history.history["loss"]),
        best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
        ckpt=ckpt_path
    ))
    all_results.append(metrics)

# =========================
# Final table and saving
# =========================
df_res = pd.DataFrame(all_results).sort_values(["macro_f1","accuracy"], ascending=False)
cols_show = ["arch","accuracy","macro_f1","mae_ord","rmse_ord",
             "f1_c1","f1_c2","f1_c3","f1_c4","f1_c5",
             "epochs_run","best_epoch","ckpt"]
print("\n=== ARCHITECTURE COMPARISON (sorted by macro_f1, then accuracy) ===")
print(df_res[cols_show].to_string(index=False))

csv_out = os.path.join(REPORTS_DIR, "classification_comparison.csv")
df_res.to_csv(csv_out, index=False)
print(f"\n[OK] Results saved to: {csv_out}")
print(f"[OK] Normalized confusion matrices saved in: {REPORTS_DIR}/<arch>_cm_norm.png")
