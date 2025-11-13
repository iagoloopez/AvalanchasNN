# 01_load_data.py
# ─────────────────────────────────────────────────────────
# Goal: DATA LOADING (simple, clear, robust)
# - Edit ONLY the FILE_PATH variable to point to your CSV
# - Read the dataset
# - Convert 'datum' to datetime (if it exists)
# - Show essential info to verify that everything is OK
# ─────────────────────────────────────────────────────────

import os
import sys
import pandas as pd
import numpy as np

# === 1) FILE PATH (edit here) ===========================
# Examples:
FILE_PATH = "data/data_rf2_tidy.csv"

# === 2) SAFE CSV LOADING ================================
if not os.path.exists(FILE_PATH):
    print(f"[ERROR] File not found: {FILE_PATH}")
    sys.exit(1)

print(f"[INFO] Reading CSV from: {FILE_PATH}")
df = pd.read_csv(FILE_PATH)
print("[OK] CSV loaded")

# === 3) DATE PARSING (if 'datum' exists) ================
if "datum" in df.columns:
    df["datum"] = pd.to_datetime(df["datum"], errors="coerce")
    print(f"[OK] 'datum' converted to datetime. Range: {df['datum'].min()} → {df['datum'].max()}")
else:
    print("[WARN] Column 'datum' not found (it will be added later if applicable).")

# === 4) BASIC CHECKS ====================================
print(f"[INFO] Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("[INFO] Data types (top 10 columns as sample):")
print(df.dtypes.head(10))

# Nulls (quick view)
print("[INFO] Top 10 columns with the most null values:")
print(df.isna().sum().sort_values(ascending=False).head(10))

# Quick look at columns and first rows
print("[INFO] First columns:")
print(df.columns.tolist()[:15])
print("[INFO] First 5 rows:")
print(df.head())

# === 5) (Optional) SAVE A VERSION WITH PARSED DATES =====
OUT_PATH = "data/data_rf2_tidy_datetime.csv"
df.to_csv(OUT_PATH, index=False)
print(f"[OK] Copy saved to: {OUT_PATH}")


# ─────────────────────────────────────────────────────────
# 6) BASIC EDA (distributions and key checks) 🔎📊
# ─────────────────────────────────────────────────────────

TARGET = "dangerLevel"

# 6.1) Check that the target exists ✅
if TARGET not in df.columns:
    print(f"[ERROR] ❌ Target column '{TARGET}' does not exist in the dataset.")
    sys.exit(1)
else:
    print(f"[OK] ✅ Target '{TARGET}' found. Type: {df[TARGET].dtype}")

# 6.2) Target distribution (count and percentage) 🧮📈
counts = df[TARGET].value_counts().sort_index()
props  = (df[TARGET].value_counts(normalize=True).sort_index() * 100).round(2)

print("\n[INFO] 📊 'dangerLevel' distribution (count and %):")
dist_df = pd.DataFrame({"count": counts, "percent_%": props})
print(dist_df)

# 6.3) Time range and records per year/month 🗓️⏱️
if "datum" in df.columns:
    # Ensure datetime type in case you come from another script
    df["datum"] = pd.to_datetime(df["datum"], errors="coerce")

    print(f"\n[INFO] 🗓️ Confirmed time range: {df['datum'].min()} → {df['datum'].max()}")

    df["year"]  = df["datum"].dt.year
    df["month"] = df["datum"].dt.month

    by_year = df.groupby("year").size().rename("n").reset_index()
    print("\n[INFO] 📅 Records per YEAR (first rows):")
    print(by_year.head(10))

    by_year_month = (
        df.groupby(["year", "month"])
          .size()
          .rename("n")
          .reset_index()
          .sort_values(["year", "month"])
    )
    print("\n[INFO] 📅 Records per YEAR-MONTH (first 12 rows):")
    print(by_year_month.head(12))
else:
    print("\n[WARN] ⚠️ 'datum' is not available; temporal EDA cannot be performed.")

# 6.4) Stations and sectors (overview) 🏔️📍
if "station_code" in df.columns:
    n_stations = df["station_code"].nunique()
    top_station = df["station_code"].value_counts().head(5)
    print(f"\n[INFO] 🏷️ Number of unique stations: {n_stations}")
    print("[INFO] 🏆 Top-5 stations by number of records:")
    print(top_station)
else:
    print("\n[WARN] ⚠️ 'station_code' is not in the dataset.")

if "sector_id" in df.columns:
    n_sectors = df["sector_id"].nunique()
    print(f"[INFO] 🧭 Number of unique sectors: {n_sectors}")
else:
    print("[WARN] ⚠️ 'sector_id' is not in the dataset.")

# 6.5) Main meteorological variables: nulls and ranges 🌡️❄️💨
meteo_cols = [
    "TA", "TSS_meas", "RH", "VW", "DW",
    "ISWR", "ILWR", "HN24", "HN72_24", "SWE",
    "HS_meas", "wind_trans24"
]
present_meteo = [c for c in meteo_cols if c in df.columns]

if present_meteo:
    print("\n[INFO] 🌦️ Nulls per meteo variable (top):")
    print(df[present_meteo].isna().sum().sort_values(ascending=False))

    # Simple statistics for ranges / odd values
    print("\n[INFO] 📐 Basic statistics of meteo variables (describe):")
    print(df[present_meteo].describe().T[["mean","std","min","25%","50%","75%","max"]].round(3).head(12))
else:
    print("\n[WARN] ⚠️ None of the expected meteo columns were found (check column names).")

# 6.6) Final note and next steps 🧭✅
print("\n[OK] ✅ Basic EDA completed.")
print("[➡️] Recommended next step: Feature Engineering (month_sin/cos) and column selection for the model.")
print("[➡️] Also: decide split type (temporal vs stratified) before moving to imputation/scaling.")


# ─────────────────────────────────────────────────────────
# 7) FEATURE ENGINEERING + COLUMN SELECTION 🧠⚙️
# ─────────────────────────────────────────────────────────

print("\n" + "="*70)
print("🧩 FEATURE ENGINEERING AND VARIABLE SELECTION")
print("="*70)

# 7.1) Create cyclical temporal variables (month_sin / month_cos) 🗓️🔄
if "datum" in df.columns:
    df["month"] = df["datum"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    print("[OK] ✅ Temporal variables 'month_sin' and 'month_cos' created successfully.")
else:
    print("[WARN] ⚠️ Could not create month_sin/cos because 'datum' does not exist.")

# 7.2) Define final columns of the dataset (based on what your teammate used + review) 🎯📋
columnas_finales = [
    "datum", "station_code", "elevation_station",
    "TA", "TSS_meas", "RH", "VW", "DW",
    "ISWR", "ILWR", "HN24", "HN72_24", "SWE",
    "HS_meas", "wind_trans24",
    "month_sin", "month_cos"
]

target = "dangerLevel"

# 7.3) Check if all of them exist in the DataFrame 🧐
faltantes = [c for c in columnas_finales if c not in df.columns]
if faltantes:
    print(f"[WARN] ⚠️ The following columns are NOT present in the DataFrame: {faltantes}")
else:
    print("[OK] ✅ All final columns are present in the DataFrame.")

# 7.4) Create final dataset with only the selected columns 🧱
data_final = df[columnas_finales + [target]].copy()
print(f"[INFO] 📦 Reduced dataset created with {len(columnas_finales)} columns + target.")

# 7.5) Missing values diagnostics in the final columns 🕳️
print("\n[INFO] 🔍 Nulls per column in the final dataset:")
nulos_final = data_final.isna().sum().sort_values(ascending=False)
print(nulos_final[nulos_final > 0])  # show only those with nulls

if nulos_final.sum() == 0:
    print("[OK] ✅ There are no null values in the selected columns.")
else:
    print(f"[INFO] ℹ️ Total null values found: {nulos_final.sum()}")

# 7.6) Preview of the final dataset 👀
print("\n[INFO] 🧾 First rows of the final dataset:")
print(data_final.head())

# 7.7) Recommended next step 🧭
print("\n[➡️] Next step: Preprocessing (impute nulls, encode station_code, scale numeric features, split into train/val/test)")
print("="*70)

# 7.8) Save final dataset for subsequent stages 💾✅
OUT_FINAL_PATH = "data/data_final.csv"
data_final.to_csv(OUT_FINAL_PATH, index=False)
print(f"[OK] 💾 Final dataset saved to: {OUT_FINAL_PATH}")


"""CLASS IMBALANCE IS HANDLED IN THE MODELING STEP, NOT HERE."""
