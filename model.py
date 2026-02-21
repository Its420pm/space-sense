import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

MODEL_PATH = "my_model"  # папка для сохр модели

# ЗАГРУЗКА ДАННЫХ

print("Загружаю telemetry.csv ...")
data = pd.read_csv("telemetry.csv")
features = ["temperature", "voltage", "current", "signal"]
X = data[features].values
y = np.zeros(len(X))  # фиктивные цели

# НОРМАЛИЗАЦИЯ

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ЗАГРУЗКА ИЛИ СОЗДАНИЕ МОДЕЛИ

if os.path.exists(MODEL_PATH):
    print("Загружаю сохранённую модель...")
    model = load_model(MODEL_PATH)
else:
    print("Создаю новую модель...")
    model = Sequential([
        Input(shape=(4,)),
        Dense(8, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")

# ОБУЧЕНИЕ / ДОУЧИВАНИЕ

print("\nНачинаю обучение/дообучение модели...\n")
history = model.fit(
    X_scaled,
    y,
    epochs=10,
    batch_size=8,
    verbose=1
)

# СОХРАНЕНИЕ МОДЕЛИ

MODEL_PATH = "my_model.keras"  

model.save(MODEL_PATH)  
print(f"\nМодель сохранена в {MODEL_PATH}")

# ПРОВЕРКА НА НОРМАЛЬНЫХ ДАННЫХ

normal_sample = X_scaled[:10]
predictions = model.predict(normal_sample, verbose=0)

print("\nПроверка на нормальных данных:")
for i, pred in enumerate(predictions):
    print(f"Точка {i}: предсказание = {pred[0]:.4f}")

# ПРОВЕРКА НА АНОМАЛИИ

anomaly = np.array([[100, 0.5, 5.0, 200]])
anomaly_scaled = scaler.transform(anomaly)
anomaly_pred = model.predict(anomaly_scaled, verbose=0)

print("\nПроверка на аномалии:")
print(f"Аномалия → предсказание модели: {anomaly_pred[0][0]:.4f}")

# ГРАФИК 

all_predictions = np.concatenate([predictions.flatten(), anomaly_pred.flatten()])
x = np.arange(len(all_predictions))

plt.figure(figsize=(8, 4))
plt.plot(x[:10], predictions, label="Норма", marker="o")
plt.scatter(x[10], anomaly_pred[0], color='red', label="Аномалия", s=100)
plt.legend()
plt.title("Реакция ИИ на норму и аномалию")
plt.xlabel("Точка данных")
plt.ylabel("Выход модели")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nОбучение и проверка завершены успешно.")
print("При следующем запуске модель будет загружена и продолжит обучение на новых данных.")
