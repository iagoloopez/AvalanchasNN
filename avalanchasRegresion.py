import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers


#PARTE COMUN
data = pd.read_csv("data/data_rf2_tidy.csv")

data["datum"] = pd.to_datetime(data["datum"], errors="coerce")

data["month"] = data["datum"].dt.month
data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)#hago esto para que exista un comportamiento ciclico y en los meses de invierno los valores de month_sin y month_cos sean mas cercanos los dos a 1
data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

data = data.drop(columns=["month"])

columnasFinales = [ "datum",
    "station_code", "elevation_station",
    "TA", "TSS_meas", "RH", "VW", "DW",
    "ISWR", "ILWR", "HN24", "HN72_24", "SWE",
    "HS_meas", "wind_trans24",
    "month_sin", "month_cos"
]

target = "dangerLevel"

data_final = data[columnasFinales].copy()
data_final[target] = data[target].values  # target al final

# Variables
y = data_final['dangerLevel']
X_raw = data_final.drop(columns=['dangerLevel', 'datum'])

# variables categoricas q cambian
X = pd.get_dummies(X_raw, drop_first=False)

# 70% train / 15% val / 15% test
RANDOM_STATE = 42
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, shuffle=True)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, shuffle=True)


#RED NEURONAL CON REGRESION

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='linear')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='mse',
    metrics=['mse']
)

early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=25,
    restore_best_weights=True
)


history = model.fit(
    X_train, y_train.values,
    validation_data=(X_val, y_val.values),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=0
)

test_loss, test_mse = model.evaluate(X_test, y_test.values, verbose=0)

print("Number of Epochs:", len(history.history['loss']))
print('MSE in Test:', test_mse)

import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('TRAIN HISTORy')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.plot(history.history['val_mse'], label='Validación')
plt.title('MSE DURING THE TRAINING')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.legend()
plt.grid(True)
plt.show()
