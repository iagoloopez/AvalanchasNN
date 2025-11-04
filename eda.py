# 01_load_data.py
# ─────────────────────────────────────────────────────────
# Objetivo: CARGA DE DATOS (simple, clara, robusta)
# - Edita SOLO la variable FILE_PATH para apuntar a tu CSV
# - Lee el dataset
# - Convierte 'datum' a datetime (si existe)
# - Muestra info esencial para verificar que todo está OK
# ─────────────────────────────────────────────────────────

import os
import sys
import pandas as pd
import numpy as np

# === 1) RUTA DEL ARCHIVO (edita aquí) ===================
# Ejemplos:
FILE_PATH = "data/data_rf2_tidy.csv"

# === 2) CARGA SEGURA DEL CSV ============================
if not os.path.exists(FILE_PATH):
    print(f"[ERROR] No se encuentra el archivo: {FILE_PATH}")
    sys.exit(1)

print(f"[INFO] Leyendo CSV desde: {FILE_PATH}")
df = pd.read_csv(FILE_PATH)
print("[OK] CSV cargado")

# === 3) PARSEO DE FECHAS (si existe 'datum') ============
if "datum" in df.columns:
    df["datum"] = pd.to_datetime(df["datum"], errors="coerce")
    print(f"[OK] 'datum' convertido a datetime. Rango: {df['datum'].min()} → {df['datum'].max()}")
else:
    print("[WARN] Columna 'datum' no encontrada (se añadirá más adelante si aplica).")

# === 4) CHEQUEOS BÁSICOS ================================
print(f"[INFO] Forma del dataset: {df.shape[0]} filas × {df.shape[1]} columnas")
print("[INFO] Tipos de datos (top 10 columnas como muestra):")
print(df.dtypes.head(10))

# Nulos (vista rápida)
print("[INFO] Top-10 columnas con más nulos:")
print(df.isna().sum().sort_values(ascending=False).head(10))

# Vistazo a columnas y primeras filas
print("[INFO] Primeras columnas:")
print(df.columns.tolist()[:15])
print("[INFO] Primeras 5 filas:")
print(df.head())

# === 5) (Opcional) GUARDAR UNA VERSIÓN LIMPIA DE FECHA ===
OUT_PATH = "data/data_rf2_tidy_datetime.csv"
df.to_csv(OUT_PATH, index=False)
print(f"[OK] Copia guardada en: {OUT_PATH}")


# ─────────────────────────────────────────────────────────
# 6) EDA BÁSICO (distribuciones y chequeos clave) 🔎📊
# ─────────────────────────────────────────────────────────

TARGET = "dangerLevel"

# 6.1) Verificar que el target existe ✅
if TARGET not in df.columns:
    print(f"[ERROR] ❌ La columna target '{TARGET}' no existe en el dataset.")
    sys.exit(1)
else:
    print(f"[OK] ✅ Target '{TARGET}' encontrado. Tipo: {df[TARGET].dtype}")

# 6.2) Distribución del target (conteo y porcentaje) 🧮📈
counts = df[TARGET].value_counts().sort_index()
props  = (df[TARGET].value_counts(normalize=True).sort_index() * 100).round(2)

print("\n[INFO] 📊 Distribución de 'dangerLevel' (conteo y %):")
dist_df = pd.DataFrame({"count": counts, "percent_%": props})
print(dist_df)

# 6.3) Rango temporal y registros por año/mes 🗓️⏱️
if "datum" in df.columns:
    # Aseguramos tipo datetime por si vienes de otro script
    df["datum"] = pd.to_datetime(df["datum"], errors="coerce")

    print(f"\n[INFO] 🗓️ Rango temporal confirmado: {df['datum'].min()} → {df['datum'].max()}")

    df["year"]  = df["datum"].dt.year
    df["month"] = df["datum"].dt.month

    by_year = df.groupby("year").size().rename("n").reset_index()
    print("\n[INFO] 📅 Registros por AÑO (primeras filas):")
    print(by_year.head(10))

    by_year_month = (
        df.groupby(["year", "month"])
          .size()
          .rename("n")
          .reset_index()
          .sort_values(["year", "month"])
    )
    print("\n[INFO] 📅 Registros por AÑO-MES (primeras 12 filas):")
    print(by_year_month.head(12))
else:
    print("\n[WARN] ⚠️ 'datum' no está disponible; no se puede hacer EDA temporal.")

# 6.4) Estaciones y sectores (panorama) 🏔️📍
if "station_code" in df.columns:
    n_stations = df["station_code"].nunique()
    top_station = df["station_code"].value_counts().head(5)
    print(f"\n[INFO] 🏷️ Nº de estaciones únicas: {n_stations}")
    print("[INFO] 🏆 Top-5 estaciones por nº de registros:")
    print(top_station)
else:
    print("\n[WARN] ⚠️ 'station_code' no está en el dataset.")

if "sector_id" in df.columns:
    n_sectors = df["sector_id"].nunique()
    print(f"[INFO] 🧭 Nº de sectores únicos: {n_sectors}")
else:
    print("[WARN] ⚠️ 'sector_id' no está en el dataset.")

# 6.5) Variables meteorológicas principales: nulos y rangos 🌡️❄️💨
meteo_cols = [
    "TA", "TSS_meas", "RH", "VW", "DW",
    "ISWR", "ILWR", "HN24", "HN72_24", "SWE",
    "HS_meas", "wind_trans24"
]
present_meteo = [c for c in meteo_cols if c in df.columns]

if present_meteo:
    print("\n[INFO] 🌦️ Nulos por variable meteo (top):")
    print(df[present_meteo].isna().sum().sort_values(ascending=False))

    # Estadísticos simples para rango/valores raros
    print("\n[INFO] 📐 Estadísticos básicos de meteo (describe):")
    print(df[present_meteo].describe().T[["mean","std","min","25%","50%","75%","max"]].round(3).head(12))
else:
    print("\n[WARN] ⚠️ No se encontraron las columnas meteo esperadas (revisa nombres).")

# 6.6) Nota final y siguientes pasos 🧭✅
print("\n[OK] ✅ EDA básico completado.")
print("[➡️] Siguiente paso recomendado: Feature Engineering (month_sin/cos) y selección de columnas para el modelo.")
print("[➡️] También: decidir tipo de split (temporal vs estratificado) antes de pasar a imputación/escalado.")


# ─────────────────────────────────────────────────────────
# 7) FEATURE ENGINEERING + SELECCIÓN DE COLUMNAS 🧠⚙️
# ─────────────────────────────────────────────────────────

print("\n" + "="*70)
print("🧩 FEATURE ENGINEERING Y SELECCIÓN DE VARIABLES")
print("="*70)

# 7.1) Crear variables temporales cíclicas (month_sin / month_cos) 🗓️🔄
if "datum" in df.columns:
    df["month"] = df["datum"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    print("[OK] ✅ Variables temporales 'month_sin' y 'month_cos' creadas correctamente.")
else:
    print("[WARN] ⚠️ No se pudo crear month_sin/cos porque 'datum' no existe.")

# 7.2) Definir columnas finales del dataset (basadas en las que usó tu compi + revisión) 🎯📋
columnas_finales = [
    "datum", "station_code", "elevation_station",
    "TA", "TSS_meas", "RH", "VW", "DW",
    "ISWR", "ILWR", "HN24", "HN72_24", "SWE",
    "HS_meas", "wind_trans24",
    "month_sin", "month_cos"
]

target = "dangerLevel"

# 7.3) Comprobar si todas existen en el DataFrame 🧐
faltantes = [c for c in columnas_finales if c not in df.columns]
if faltantes:
    print(f"[WARN] ⚠️ Las siguientes columnas NO están en el DataFrame: {faltantes}")
else:
    print("[OK] ✅ Todas las columnas finales están presentes en el DataFrame.")

# 7.4) Crear dataset final solo con las columnas seleccionadas 🧱
data_final = df[columnas_finales + [target]].copy()
print(f"[INFO] 📦 Dataset reducido creado con {len(columnas_finales)} columnas + target.")

# 7.5) Diagnóstico de valores nulos en las columnas finales 🕳️
print("\n[INFO] 🔍 Nulos por columna en dataset final:")
nulos_final = data_final.isna().sum().sort_values(ascending=False)
print(nulos_final[nulos_final > 0])  # solo muestra las que tienen nulos

if nulos_final.sum() == 0:
    print("[OK] ✅ No hay valores nulos en las columnas seleccionadas.")
else:
    print(f"[INFO] ℹ️ Total de valores nulos encontrados: {nulos_final.sum()}")

# 7.6) Vista previa del dataset final 👀
print("\n[INFO] 🧾 Primeras filas del dataset final:")
print(data_final.head())

# 7.7) Siguiente paso recomendado 🧭
print("\n[➡️] Próximo paso: Preprocesado (imputar nulos, codificar station_code, escalar numéricas, dividir en train/val/test)")
print("="*70)

# 7.8) Guardar dataset final para siguientes etapas 💾✅
OUT_FINAL_PATH = "data/data_final.csv"
data_final.to_csv(OUT_FINAL_PATH, index=False)
print(f"[OK] 💾 Dataset final guardado en: {OUT_FINAL_PATH}")


"""EL DESBALANCEO DE CLASES SE TRATA EN EL PASO DE MODELADO, NO AQUÍ."""
