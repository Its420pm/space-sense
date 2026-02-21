import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import os

# Загружаем данные

st.title("Space-Sense: проверка телеметрии")

DATA_PATH = "telemetry.csv"
MODEL_PATH = "my_model.keras"

if not os.path.exists(DATA_PATH):
    st.error("Файл telemetry.csv не найден. Сначала запустите generate_data.py")
    st.stop()

data = pd.read_csv(DATA_PATH)

# Запуск анализа

if st.button("Запустить анализ"):
    
    st.write("🔍 Нормализуем данные и загружаем модель...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)
    
    # Загружаем модель
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        st.write("✅ Модель загружена")
    else:
        st.error("Модель не найдена. Сначала запустите model.py")
        st.stop()
    
    # Получаем предсказания tf
    
    predictions = model.predict(X_scaled, verbose=0)
    
    # Определяем аномалии
    
    threshold = 2.0  # если разница больше 2 то это аномалия
    anomalies = []
    for i, (real, pred) in enumerate(zip(X_scaled[:,0], predictions)):
        if abs(real - pred[0]) > threshold:
            anomalies.append(i)
    
    # Вывод графика
    
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(data.index, X_scaled[:,0], label="Сырая телеметрия", color='blue', alpha=0.6)
    if anomalies:
        ax.scatter(anomalies, X_scaled[anomalies,0], color='red', label="Аномалия", s=50)
    ax.set_xlabel("Точка")
    ax.set_ylabel("Нормализованное значение")
    ax.legend()
    st.pyplot(fig)
    
    # Текстовый вывод

    if anomalies:
        st.warning(f"⚠️ Обнаружено {len(anomalies)} аномалий! Точки: {anomalies}")
    else:
        st.success("✅ Система в норме")
