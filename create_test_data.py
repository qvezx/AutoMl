import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

print("Создание тестовых данных...")

# Создаем тестовые данные для классификации
X, y = make_classification(
    n_samples=100,           # 100 строк
    n_features=4,           # 4 фичи (колонки)
    n_redundant=0,          # нет избыточных фич
    random_state=42,        # для воспроизводимости
    n_clusters_per_class=1
)

# Создаем DataFrame
df = pd.DataFrame(X, columns=['feature1', 'feature2', 'feature3', 'feature4'])
df['target'] = y

# Сохраняем в CSV
df.to_csv('test_data.csv', index=False)

print("Файл 'test_data.csv' успешно создан!")
print(f"Размер данных: {df.shape}")
print(f"Колонки: {list(df.columns)}")
print("\nПервые 5 строк:")
print(df.head())