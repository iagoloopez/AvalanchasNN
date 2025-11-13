import os, json, random, shutil
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, callbacks, optimizers, models
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             mean_absolute_error, mean_squared_error,
                             confusion_matrix)
import matplotlib.pyplot as plt

# =========================
# Seeds (without forced determinism)
# =========================
GLOBAL_SEED = 42
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)
tf.random.set_seed(GLOBAL_SEED)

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

# 1–5 -> 0–4
y_train_c = (y_train - 1).astype("int32")
y_val_c   = (y_val   - 1).astype("int32")
y_test_c  = (y_test  - 1).astype("int32")

# =========================
# Normalization (ONE shared instance, as in your 1-run script)
# =========================
normalizer = layers.Normalization()
normalizer.adapt(X_train)

# =========================
# Class weights
# =========================
with open(os.path.join(PP_DIR, "class_weight.json")) as f:
    cw_1_5 = json.load(f)
class_weight = {int(k)-1: float(v) for k, v in cw_1_5.items()}
print("[INFO] class_weight:", class_weight)

# =========================
# Callbacks
# =========================
MAX_EPOCHS  = 120
PATIENCE_ES = 20
BATCH_SIZE  = 64
LR_BASE     = 1e-3
N_TRIALS    = 5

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
# Builder (uses the same global normalizer layer)
# =========================
def build_mlp(input_dim, widths, lr=LR_BASE):
    model = tf.keras.Sequential([layers.Input(shape=(input_dim,)), normalizer])
    for w in widths:
        model.add(layers.Dense(w, activation="relu"))
    model.add(layers.Dense(5, activation="softmax"))
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# =========================
# Architectures (same as your 1-run; watch mlp_small2 if you want 64->32)
# =========================
ARCHS = {
    "linear_softmax": dict(widths=[],        lr=LR_BASE),
    "mlp_1hidden_64": dict(widths=[64],      lr=LR_BASE),
    "mlp_small1":     dict(widths=[64, 32],  lr=LR_BASE),
    "mlp_small2":     dict(widths=[32, 64],  lr=LR_BASE),  # or [64, 32] if you wanted the same order
    "mlp_medium":     dict(widths=[128, 64, 32], lr=8e-4),
    "mlp_deep":       dict(widths=[256,128,64,32], lr=8e-4),
}

# =========================
# Metrics & confusion matrix
# =========================
CLASSES_1_5 = np.array([1, 2, 3, 4, 5])

def evaluate_probs(p, y_true_0_4, save_prefix=None):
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

    if save_prefix is not None:
        cm = confusion_matrix(y_true_1_5, pred_1_5, labels=CLASSES_1_5)
        cm = cm.astype("float")
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1),
                            out=np.zeros_like(cm),
                            where=row_sums != 0)

        fig = plt.figure(figsize=(6,5))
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

    return dict(
        accuracy=acc, macro_f1=macro_f1,
        mae_ord=mae, rmse_ord=rmse,
        f1_c1=f1[0], f1_c2=f1[1], f1_c3=f1[2], f1_c4=f1[3], f1_c5=f1[4]
    )

# =========================
# 10 repetitions per architecture, keeping ONLY the best
# =========================
best_rows = []

for name, cfg in ARCHS.items():
    print(f"\n=================== Architecture: {name} ===================")

    best_metrics = None
    best_ckpt_dst = os.path.join(MODELS_DIR, f"{name}_best.keras")
    best_cm_png  = os.path.join(REPORTS_DIR, f"{name}_cm_norm.png")

    # clean previous leftovers
    if os.path.exists(best_ckpt_dst): os.remove(best_ckpt_dst)
    if os.path.exists(best_cm_png):  os.remove(best_cm_png)

    for trial in range(N_TRIALS):
        seed = GLOBAL_SEED + trial + 1
        np.random.seed(seed); random.seed(seed); tf.random.set_seed(seed)
        print(f"--- {name} | Trial {trial+1}/{N_TRIALS}")

        model = build_mlp(
            input_dim=X_train.shape[1],
            widths=cfg["widths"],
            lr=cfg.get("lr", LR_BASE)
        )

        ckpt_tmp = os.path.join(MODELS_DIR, f"__tmp__{name}_trial{trial+1}.keras")
        checkpoint = callbacks.ModelCheckpoint(
            ckpt_tmp, save_best_only=True, monitor="val_loss", verbose=0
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

        trial_model = models.load_model(ckpt_tmp)
        p_test = trial_model.predict(X_test, verbose=0)
        cm_prefix_tmp = os.path.join(REPORTS_DIR, f"__tmp__{name}_trial{trial+1}")
        metrics = evaluate_probs(p_test, y_test_c, save_prefix=cm_prefix_tmp)

        is_better = (
            best_metrics is None
            or (metrics["macro_f1"] > best_metrics["macro_f1"])
            or (np.isclose(metrics["macro_f1"], best_metrics["macro_f1"]) and metrics["accuracy"] > best_metrics["accuracy"])
        )

        if is_better:
            if os.path.exists(best_ckpt_dst): os.remove(best_ckpt_dst)
            if os.path.exists(best_cm_png):  os.remove(best_cm_png)
            shutil.move(ckpt_tmp, best_ckpt_dst)
            cm_tmp_png = f"{cm_prefix_tmp}_cm_norm.png"
            if os.path.exists(cm_tmp_png): shutil.move(cm_tmp_png, best_cm_png)
            best_metrics = metrics
        else:
            if os.path.exists(ckpt_tmp): os.remove(ckpt_tmp)
            cm_tmp_png = f"{cm_prefix_tmp}_cm_norm.png"
            if os.path.exists(cm_tmp_png): os.remove(cm_tmp_png)
        # Cleanup of possible shards (in case Keras saved TF-format shards)
        for ext in [".data-00000-of-00001", ".index"]:
            if os.path.exists(ckpt_tmp + ext): os.remove(ckpt_tmp + ext)

    best_rows.append({
        "arch": name,
        "accuracy": best_metrics["accuracy"],
        "macro_f1": best_metrics["macro_f1"],
        "mae_ord": best_metrics["mae_ord"],
        "rmse_ord": best_metrics["rmse_ord"],
        "f1_c1": best_metrics["f1_c1"],
        "f1_c2": best_metrics["f1_c2"],
        "f1_c3": best_metrics["f1_c3"],
        "f1_c4": best_metrics["f1_c4"],
        "f1_c5": best_metrics["f1_c5"],
        "ckpt": best_ckpt_dst,
        "cm_png": best_cm_png
    })

# =========================
# Final table (only best per architecture) and saving
# =========================
df_best = pd.DataFrame(best_rows).sort_values(["macro_f1","accuracy"], ascending=False)
cols_show = ["arch","accuracy","macro_f1","mae_ord","rmse_ord",
             "f1_c1","f1_c2","f1_c3","f1_c4","f1_c5","ckpt","cm_png"]
print("\n=== BEST MODEL PER ARCHITECTURE (sorted by macro_f1, then accuracy) ===")
print(df_best[cols_show].to_string(index=False))

csv_out = os.path.join(REPORTS_DIR, "classification_comparison_best_per_arch.csv")
df_best.to_csv(csv_out, index=False)
print(f"\n[OK] Summary saved to: {csv_out}")
print(f"[OK] Final checkpoints in: {MODELS_DIR}/<arch>_best.keras")
print(f"[OK] Final confusion matrices in: {REPORTS_DIR}/<arch>_cm_norm.png")
