# 02_preprocess.py (with flag USE_SCALER_EXTERN)
# ─────────────────────────────────────────────────────────
# PREPROCESSING + REPORT
# - Split (stratified by default, temporal optional)
# - Imputation (median) ALWAYS
# - Optional EXTERNAL scaling (StandardScaler) controlled by USE_SCALER_EXTERN
# - Consistent one-hot of station_code
# - Saving datasets and artifacts consistent with the chosen option
# ─────────────────────────────────────────────────────────

import os, json, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# =============== Config =================
DATA_FINAL_PATH = "data/data_final.csv"
OUT_DS_DIR = "artifacts/datasets"
OUT_PP_DIR = "artifacts/preprocess"
os.makedirs(OUT_DS_DIR, exist_ok=True)
os.makedirs(OUT_PP_DIR, exist_ok=True)

USE_TEMPORAL_SPLIT = False     # 🗓️ True = temporal split; False = stratified
USE_SCALER_EXTERN  = False     # 🔁 True = external scaling with StandardScaler | False = no scaling (use Normalization in Keras)
RANDOM_STATE = 42

TARGET   = "dangerLevel"
CAT_COL  = "station_code"
DATE_COL = "datum"

SHOW_PLOTS = True

print(f"[INFO] 📥 Loading final dataset: {DATA_FINAL_PATH}")
df = pd.read_csv(DATA_FINAL_PATH)
print(f"[OK] ✅ DataFrame loaded: {df.shape}")

assert TARGET in df.columns, "❌ Target column is missing"
assert DATE_COL in df.columns, "❌ 'datum' is missing (required for temporal split)"
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

# ====== Base X / y (remove target and date) ======
X_all = df.drop(columns=[TARGET, DATE_COL])
y_all = df[TARGET].astype(int).values

#-------------------------------------------------------------------------------------------

# ====== Split ======
if USE_TEMPORAL_SPLIT:
    print("[INFO] 🗓️ Using TEMPORAL split (70/15/15).")
    df_sorted = df.sort_values(DATE_COL).reset_index(drop=True)
    X_all = df_sorted.drop(columns=[TARGET, DATE_COL])
    y_all = df_sorted[TARGET].astype(int).values
    n = len(df_sorted); i_train_end = int(0.70*n); i_val_end = int(0.85*n)
    X_train_raw, y_train = X_all.iloc[:i_train_end], y_all[:i_train_end]
    X_val_raw,   y_val   = X_all.iloc[i_train_end:i_val_end], y_all[i_train_end:i_val_end]
    X_test_raw,  y_test  = X_all.iloc[i_val_end:], y_all[i_val_end:]
else:
    print("[INFO] 🧪 Using STRATIFIED split (70/15/15).")
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_all, y_all, test_size=0.30, random_state=RANDOM_STATE, stratify=y_all, shuffle=True
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp, shuffle=True
    )

print(f"[OK] 🔧 Split (raw) → Train:{X_train_raw.shape}  Val:{X_val_raw.shape}  Test:{X_test_raw.shape}")

#-------------------------------------------------------------------------------------------

# ====== Numerical and categorical columns ======
categorical_cols = [CAT_COL] if CAT_COL in X_train_raw.columns else []
numeric_cols = [c for c in X_train_raw.columns if c not in categorical_cols]
print(f"[INFO] 🔢 Numerical: {len(numeric_cols)} | 🔤 Categorical: {categorical_cols or '—'}")

# ====== Imputation (ALWAYS) ======
imputer = SimpleImputer(strategy="median")

X_train_num_imp = imputer.fit_transform(X_train_raw[numeric_cols])
X_val_num_imp   = imputer.transform(X_val_raw[numeric_cols])
X_test_num_imp  = imputer.transform(X_test_raw[numeric_cols])

#-------------------------------------------------------------------------------------------

# ====== External scaling (OPTIONAL) ====== We could do the scaling inside Keras with layers.Normalization()
if USE_SCALER_EXTERN:
    print("[INFO] ⚖️ Applying external StandardScaler (fit on TRAIN, transform on VAL/TEST).")
    scaler = StandardScaler()
    X_train_num_proc = scaler.fit_transform(X_train_num_imp)
    X_val_num_proc   = scaler.transform(X_val_num_imp)
    X_test_num_proc  = scaler.transform(X_test_num_imp)
else:
    print("[INFO] 🚫 No external scaling (use layers.Normalization() in Keras).")
    X_train_num_proc = X_train_num_imp
    X_val_num_proc   = X_val_num_imp
    X_test_num_proc  = X_test_num_imp
    scaler = None  # for conditional saving

# ====== Consistent one-hot (station_code) ======
def ohe_station(df_part, categories):
    if not categories:
        return pd.DataFrame(index=df_part.index)
    s = df_part[CAT_COL].astype("category")
    s = s.cat.set_categories(categories)
    return pd.get_dummies(s, prefix=CAT_COL, drop_first=False)

if categorical_cols:
    station_categories = sorted(X_train_raw[CAT_COL].astype(str).unique())
    X_train_cat = ohe_station(X_train_raw, station_categories)
    X_val_cat   = ohe_station(X_val_raw,   station_categories)
    X_test_cat  = ohe_station(X_test_raw,  station_categories)
else:
    station_categories = []
    X_train_cat = pd.DataFrame(index=X_train_raw.index)
    X_val_cat   = pd.DataFrame(index=X_val_raw.index)
    X_test_cat  = pd.DataFrame(index=X_test_raw.index)

# -------------------------------------------------------------------------------------------

# ====== Final assembly ======
X_train = np.hstack([X_train_num_proc, X_train_cat.values])
X_val   = np.hstack([X_val_num_proc,   X_val_cat.values])
X_test  = np.hstack([X_test_num_proc,  X_test_cat.values])

columns_order = numeric_cols + list(X_train_cat.columns)
n_num = len(numeric_cols)

print(f"[OK] 📦 Preprocessing → Train:{X_train.shape} | Val:{X_val.shape} | Test:{X_test.shape}")

# ====== Checks ======
assert not np.isnan(X_train).any() and not np.isnan(X_val).any() and not np.isnan(X_test).any(), "❌ There are NaNs in the final matrices"
assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], "❌ Different number of columns between splits"
print("[OK] ✅ No NaNs and same dimensionality in the three splits.")


#-------------------------------------------------------------------------------------------

# ====== Save datasets ======
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_train.npz"), X_train=X_train)
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_val.npz"),   X_val=X_val)
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_test.npz"),  X_test=X_test)
np.save(os.path.join(OUT_DS_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUT_DS_DIR, "y_val.npy"),   y_val)
np.save(os.path.join(OUT_DS_DIR, "y_test.npy"),  y_test)
print("[OK] 💾 Datasets saved in artifacts/datasets")

# ====== Save artifacts ======
joblib.dump(imputer, os.path.join(OUT_PP_DIR, "imputer.pkl"))
with open(os.path.join(OUT_PP_DIR, "columns.json"), "w") as f:
    json.dump(columns_order, f, indent=2)
with open(os.path.join(OUT_PP_DIR, "station_categories.json"), "w") as f:
    json.dump(station_categories, f, indent=2)

# Save scaler only if it was used
if USE_SCALER_EXTERN:
    joblib.dump(scaler,  os.path.join(OUT_PP_DIR, "scaler.pkl"))
    print("[OK] 💾 Saved scaler.pkl (external scaling enabled).")
else:
    # Save a config so the training script knows it must use Normalization
    with open(os.path.join(OUT_PP_DIR, "preprocess_config.json"), "w") as f:
        json.dump({"use_scaler_extern": False}, f, indent=2)
    print("[OK] 📝 Saved preprocess_config.json (use Normalization in Keras).")

# class_weight and distribution (useful for CLASSIFICATION)
class_values = np.unique(y_train)
class_w = compute_class_weight(class_weight='balanced', classes=class_values, y=y_train)
class_weight_dict = {int(c): float(w) for c, w in zip(class_values, class_w)}
with open(os.path.join(OUT_PP_DIR, "class_weight.json"), "w") as f:
    json.dump(class_weight_dict, f, indent=2)
print(f"[OK] 🧮 class_weight: {class_weight_dict}")

#-------------------------------------------------------------------------------------------

# ====== REPORT ======
print("\n" + "="*70)
print("📋 PREPROCESSING REPORT")
print("="*70)

if USE_SCALER_EXTERN and n_num > 0:
    tr_means = X_train[:, :n_num].mean(axis=0)
    tr_stds  = X_train[:, :n_num].std(axis=0)
    print(f"[INFO] ⚖️ Numerical (TRAIN, SCALED): mean~0, std~1")
    print("      → mean (first 5):", np.round(tr_means[:5], 4))
    print("      → std  (first 5):", np.round(tr_stds[:5], 4))
else:
    print("[INFO] ⚖️ Numerical features NOT externally scaled (Normalization layer will be needed in Keras).")

def class_df(y):
    k, c = np.unique(y, return_counts=True)
    pct = (c / c.sum() * 100).round(2)
    return pd.DataFrame({"count": c, "percent": pct}, index=k)

dist_train = class_df(y_train); dist_val = class_df(y_val); dist_test = class_df(y_test)
print("\n[INFO] 🧮 Distribution per split:")
print("Train:\n", dist_train)
print("Val:\n",   dist_val)
print("Test:\n",  dist_test)

# OHE sanity
ohe_cols_idx = [i for i, c in enumerate(columns_order) if str(c).startswith(f"{CAT_COL}_")]
if ohe_cols_idx:
    uniq_vals = np.unique(X_train[:, ohe_cols_idx])
    print(f"\n[INFO] 🧩 OHE (train) unique values: {uniq_vals[:5]} (should be 0/1)")
else:
    print("\n[INFO] ℹ️ No OHE columns (no station_code).")

if SHOW_PLOTS:
    labels = sorted(set(np.unique(y_train)) | set(np.unique(y_val)) | set(np.unique(y_test)))
    train_pct = [(y_train == k).mean()*100 for k in labels]
    val_pct   = [(y_val   == k).mean()*100 for k in labels]
    test_pct  = [(y_test  == k).mean()*100 for k in labels]
    x = np.arange(len(labels)); w = 0.25

    plt.figure()
    plt.bar(x - w, train_pct, width=w, label="Train")
    plt.bar(x,     val_pct,   width=w, label="Val")
    plt.bar(x + w, test_pct,  width=w, label="Test")
    plt.xticks(x, labels); plt.ylabel("% samples")
    plt.title("Class distribution by split")
    plt.legend(); plt.tight_layout(); plt.show()

    if n_num > 0:
        plt.figure()
        plt.hist(X_train[:, 0], bins=40)
        title = "Hist TRAIN (scaled)" if USE_SCALER_EXTERN else "Hist TRAIN (unscaled)"
        plt.title(f"{title}: {numeric_cols[0]}")
        plt.xlabel("value"); plt.ylabel("frequency")
        plt.tight_layout(); plt.show()

print("\n✅ Preprocessing report COMPLETED.")
