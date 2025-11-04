# 02_preprocess.py
# ─────────────────────────────────────────────────────────
# PREPROCESADO + REPORT (checks, tablas y gráficas)
# - Split (estratificado por defecto, temporal opcional)
# - Imputación (mediana) + Escalado (solo TRAIN)
# - One-hot consistente de station_code
# - Guardado de datasets y artefactos
# - Report final: sanity checks + tablas + gráficos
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

USE_TEMPORAL_SPLIT = False  # 🗓️ True = split temporal; False = estratificado
RANDOM_STATE = 42
TARGET = "dangerLevel"
CAT_COL = "station_code"
DATE_COL = "datum"

SHOW_PLOTS = True  # 👀 Pon a False si no quieres ver gráficas en ejecución

print(f"[INFO] 📥 Cargando dataset final: {DATA_FINAL_PATH}")
df = pd.read_csv(DATA_FINAL_PATH)
print(f"[OK] ✅ DataFrame cargado: {df.shape}")

assert TARGET in df.columns, "❌ No está la columna target"
assert DATE_COL in df.columns, "❌ Falta 'datum' (necesario para split temporal)"
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

# ====== Separar X/y base (quitamos target y fecha cruda) ======
X_all = df.drop(columns=[TARGET, DATE_COL])
y_all = df[TARGET].astype(int).values

# ====== Split ======
if USE_TEMPORAL_SPLIT:
    print("[INFO] 🗓️ Usando split TEMPORAL (70/15/15).")
    df_sorted = df.sort_values(DATE_COL).reset_index(drop=True)
    X_all = df_sorted.drop(columns=[TARGET, DATE_COL])
    y_all = df_sorted[TARGET].astype(int).values
    n = len(df_sorted); i_train_end = int(0.70*n); i_val_end = int(0.85*n)
    X_train_raw, y_train = X_all.iloc[:i_train_end], y_all[:i_train_end]
    X_val_raw,   y_val   = X_all.iloc[i_train_end:i_val_end], y_all[i_train_end:i_val_end]
    X_test_raw,  y_test  = X_all.iloc[i_val_end:], y_all[i_val_end:]
else:
    print("[INFO] 🧪 Usando split ESTRATIFICADO (70/15/15).")
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_all, y_all, test_size=0.30, random_state=RANDOM_STATE, stratify=y_all, shuffle=True
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp, shuffle=True
    )

print(f"[OK] 🔧 Split (raw) → Train:{X_train_raw.shape}  Val:{X_val_raw.shape}  Test:{X_test_raw.shape}")

# ====== Columnas numéricas y categóricas ======
categorical_cols = [CAT_COL] if CAT_COL in X_train_raw.columns else []
numeric_cols = [c for c in X_train_raw.columns if c not in categorical_cols]
print(f"[INFO] 🔢 Numéricas: {len(numeric_cols)} | 🔤 Categóricas: {categorical_cols or '—'}")

# ====== Imputación + Escalado (solo numéricas y SOLO con train) ======
imputer = SimpleImputer(strategy="median")
scaler  = StandardScaler()

X_train_num_imp = imputer.fit_transform(X_train_raw[numeric_cols])
X_val_num_imp   = imputer.transform(X_val_raw[numeric_cols])
X_test_num_imp  = imputer.transform(X_test_raw[numeric_cols])

X_train_num_scaled = scaler.fit_transform(X_train_num_imp)
X_val_num_scaled   = scaler.transform(X_val_num_imp)
X_test_num_scaled  = scaler.transform(X_test_num_imp)

# ====== One-hot consistente de station_code ======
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

# ====== Ensamblar matrices finales (orden fijo) ======
X_train = np.hstack([X_train_num_scaled, X_train_cat.values])
X_val   = np.hstack([X_val_num_scaled,   X_val_cat.values])
X_test  = np.hstack([X_test_num_scaled,  X_test_cat.values])

columns_order = numeric_cols + list(X_train_cat.columns)
n_num = len(numeric_cols)

print(f"[OK] 📦 Preprocesado → Train:{X_train.shape} | Val:{X_val.shape} | Test:{X_test.shape}")

# ====== Checks rápidos ======
assert not np.isnan(X_train).any() and not np.isnan(X_val).any() and not np.isnan(X_test).any(), "❌ Hay NaN"
assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], "❌ Nº de columnas distinto entre splits"
print("[OK] ✅ Sin NaN y misma dimensionalidad en los tres splits.")

# ====== Guardado datasets ======
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_train.npz"), X_train=X_train)
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_val.npz"),   X_val=X_val)
np.savez_compressed(os.path.join(OUT_DS_DIR, "X_test.npz"),  X_test=X_test)
np.save(os.path.join(OUT_DS_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUT_DS_DIR, "y_val.npy"),   y_val)
np.save(os.path.join(OUT_DS_DIR, "y_test.npy"),  y_test)
print("[OK] 💾 Datasets guardados en artifacts/datasets")

# ====== Guardado artefactos ======
joblib.dump(imputer, os.path.join(OUT_PP_DIR, "imputer.pkl"))
joblib.dump(scaler,  os.path.join(OUT_PP_DIR, "scaler.pkl"))
with open(os.path.join(OUT_PP_DIR, "columns.json"), "w") as f:
    json.dump(columns_order, f, indent=2)
with open(os.path.join(OUT_PP_DIR, "station_categories.json"), "w") as f:
    json.dump(station_categories, f, indent=2)

# class_weight y distribución
class_values = np.unique(y_train)
class_w = compute_class_weight(class_weight='balanced', classes=class_values, y=y_train)
class_weight_dict = {int(c): float(w) for c, w in zip(class_values, class_w)}
with open(os.path.join(OUT_PP_DIR, "class_weight.json"), "w") as f:
    json.dump(class_weight_dict, f, indent=2)

def class_df(y):
    k, c = np.unique(y, return_counts=True)
    pct = (c / c.sum() * 100).round(2)
    return pd.DataFrame({"count": c, "percent": pct}, index=k)

dist_train = class_df(y_train); dist_val = class_df(y_val); dist_test = class_df(y_test)
dist_dict = {
    "train": dist_train["count"].astype(int).to_dict(),
    "val":   dist_val["count"].astype(int).to_dict(),
    "test":  dist_test["count"].astype(int).to_dict(),
}
with open(os.path.join(OUT_PP_DIR, "class_distribution.json"), "w") as f:
    json.dump(dist_dict, f, indent=2)

print(f"[OK] 🧮 class_weight: {class_weight_dict}")
print(f"[OK] 📊 dist clases (counts): {dist_dict}")

# ─────────────────────────────────────────────────────────
# REPORT: Checks + Tablas + Gráficas
# ─────────────────────────────────────────────────────────
print("\n" + "="*70)
print("📋 REPORT DEL PREPROCESADO (checks, tablas y gráficas)")
print("="*70)

# 1) Media y std de numéricas en TRAIN (deberían ~0 y ~1)
tr_means = X_train[:, :n_num].mean(axis=0)
tr_stds  = X_train[:, :n_num].std(axis=0)
print(f"[INFO] ⚖️ Numéricas en TRAIN: {n_num}")
print("      → mean (5 primeras):", np.round(tr_means[:5], 4))
print("      → std  (5 primeras):", np.round(tr_stds[:5], 4))

# 2) Tabla de distribución de clases por split
print("\n[INFO] 🧮 Distribución por split (count/percent):")
print("Train:\n", dist_train)
print("Val:\n",   dist_val)
print("Test:\n",  dist_test)

# 3) Valores únicos en OHE (train)
ohe_cols_idx = [i for i, c in enumerate(columns_order) if str(c).startswith(f"{CAT_COL}_")]
if ohe_cols_idx:
    uniq_vals = np.unique(X_train[:, ohe_cols_idx])
    print(f"\n[INFO] 🧩 Valores únicos en OHE (train): {uniq_vals[:5]} (deberían ser 0/1)")
else:
    print("\n[INFO] ℹ️ No hay columnas OHE (sin station_code).")

# 4) Gráficas (si SHOW_PLOTS=True)
if SHOW_PLOTS:
    # 4a) Barras: % por clase y por split
    labels = sorted(set(np.unique(y_train)) | set(np.unique(y_val)) | set(np.unique(y_test)))
    train_pct = [(y_train == k).mean()*100 for k in labels]
    val_pct   = [(y_val   == k).mean()*100 for k in labels]
    test_pct  = [(y_test  == k).mean()*100 for k in labels]
    x = np.arange(len(labels)); w = 0.25

    plt.figure()
    plt.bar(x - w, train_pct, width=w, label="Train")
    plt.bar(x,     val_pct,   width=w, label="Val")
    plt.bar(x + w, test_pct,  width=w, label="Test")
    plt.xticks(x, labels)
    plt.ylabel("% muestras")
    plt.title("Distribución de clases por split")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 4b) Histograma de la 1ª numérica como ejemplo
    if n_num > 0:
        plt.figure()
        plt.hist(X_train[:, 0], bins=40)
        plt.title(f"Histograma TRAIN: {numeric_cols[0]}")
        plt.xlabel("valor (escalado)")
        plt.ylabel("frecuencia")
        plt.tight_layout()
        plt.show()

print("\n✅ Report del preprocesado FINALIZADO.")
