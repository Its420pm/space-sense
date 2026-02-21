import numpy as np
import pandas as pd


# 1. Настройки

n_points = 300


# 2. Генерация нормальных данных

np.random.seed(42)
temperature = np.random.normal(30, 2, n_points)  # 30 ± 2
voltage = np.random.normal(3.5, 0.1, n_points)   # 3.5 ± 0.1
current = np.random.normal(1.0, 0.2, n_points)   # 1 ± 0.2
signal = np.random.normal(85, 5, n_points)       # 85 ± 5


# 3. Добавляем аномалии

# Резкий рост температуры

temperature[100:105] += np.random.normal(15, 2, 5)

# Падение напряжения

voltage[200:205] -= np.random.normal(0.8, 0.1, 5)

# Шум в сигнале
signal[250:260] += np.random.normal(20, 5, 10)


# 4. Сохраняем в CSV

df = pd.DataFrame({
    "temperature": temperature,
    "voltage": voltage,
    "current": current,
    "signal": signal
})

df.to_csv("telemetry.csv", index=False)
print("Данные сгенерированы и сохранены в telemetry.csv")
