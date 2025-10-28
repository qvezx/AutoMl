import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import random

# Устанавливаем seed для воспроизводимости
np.random.seed(42)
random.seed(42)

# Количество студентов
n_students = 1500

print("Создание большого набора данных о студентах...")

# Генерируем разнообразные данные
data = {
    'student_id': range(1, n_students + 1),
    'hours_studied': np.random.normal(8, 3, n_students).clip(1, 20),  # Нормальное распределение
    'attendance': np.random.beta(2, 1, n_students).clip(0.3, 1.0),    # Бета распределение (скошено к 1)
    'previous_score': np.random.normal(70, 15, n_students).clip(25, 100),  # Нормальное распределение
    'sleep_hours': np.random.normal(6.5, 1.5, n_students).clip(3, 10),     # Нормальное распределение
    'coffee_cups': np.random.poisson(2, n_students).clip(0, 8),            # Пуассоновское распределение
    'extracurricular': np.random.choice([0, 1], n_students, p=[0.35, 0.65]),  # 65% занимаются доп.
    'major': np.random.choice(['Computer Science', 'Mathematics', 'Physics', 'Biology', 
                              'Economics', 'Psychology', 'Engineering'], n_students),
    'semester': np.random.randint(1, 9, n_students),  # Семестр от 1 до 8
    'part_time_job': np.random.choice([0, 1], n_students, p=[0.6, 0.4])  # 40% работают
}

df = pd.DataFrame(data)

# Округляем числовые колонки
df['hours_studied'] = df['hours_studied'].round(1)
df['attendance'] = df['attendance'].round(2)
df['previous_score'] = df['previous_score'].round(0).astype(int)
df['sleep_hours'] = df['sleep_hours'].round(1)

# Создаем целевую переменную на основе сложной логики с шумом
def calculate_pass_probability(row):
    probability = 0
    
    # Основные факторы успеха
    # 1. Учеба (самый важный фактор)
    if row['hours_studied'] > 12:
        probability += 0.30
    elif row['hours_studied'] > 8:
        probability += 0.20
    elif row['hours_studied'] > 4:
        probability += 0.10
    
    # 2. Посещаемость (очень важна)
    if row['attendance'] > 0.9:
        probability += 0.25
    elif row['attendance'] > 0.7:
        probability += 0.15
    elif row['attendance'] > 0.5:
        probability += 0.05
    
    # 3. Предыдущая успеваемость
    if row['previous_score'] > 85:
        probability += 0.20
    elif row['previous_score'] > 70:
        probability += 0.10
    elif row['previous_score'] > 55:
        probability += 0.05
    
    # 4. Сон (важен для продуктивности)
    if row['sleep_hours'] >= 7:
        probability += 0.15
    elif row['sleep_hours'] >= 5:
        probability += 0.05
    else:
        probability -= 0.10  # Недостаток сна вредит
    
    # 5. Кофе (немного помогает, но слишком много вредит)
    if 1 <= row['coffee_cups'] <= 3:
        probability += 0.05
    elif row['coffee_cups'] > 5:
        probability -= 0.10
    
    # 6. Дополнительные занятия
    if row['extracurricular'] == 1:
        probability += 0.08
    
    # 7. Специальность (некоторые сложнее)
    if row['major'] in ['Computer Science', 'Physics', 'Mathematics']:
        probability -= 0.05  # Более сложные специальности
    elif row['major'] in ['Psychology', 'Economics']:
        probability += 0.03  # Более легкие специальности
    
    # 8. Семестр (опыт помогает)
    if row['semester'] > 6:
        probability += 0.07
    elif row['semester'] > 3:
        probability += 0.03
    
    # 9. Работа (отнимает время)
    if row['part_time_job'] == 1:
        probability -= 0.08
    
    return probability

print("Расчет вероятности сдачи экзамена...")
df['pass_probability'] = df.apply(calculate_pass_probability, axis=1)

# Добавляем случайный шум для реалистичности
noise = np.random.normal(0, 0.1, n_students)  # 10% шума
df['pass_probability'] = (df['pass_probability'] + noise).clip(0, 1)

# Создаем целевую переменную
df['passed_exam'] = (df['pass_probability'] > 0.5).astype(int)

# Удаляем промежуточные колонки
df = df.drop(['pass_probability', 'student_id'], axis=1)

# Сохраняем в CSV
df.to_csv('large_students_data.csv', index=False)

print("✅ Файл 'large_students_data.csv' успешно создан!")
print(f"📊 Размер данных: {df.shape}")
print(f"🎯 Процент сдавших экзамен: {df['passed_exam'].mean():.1%}")
print(f"📈 Баланс классов: {df['passed_exam'].value_counts().to_dict()}")

print("\n📋 Статистика по признакам:")
print(f"   Средние часы учебы: {df['hours_studied'].mean():.1f}")
print(f"   Средняя посещаемость: {df['attendance'].mean():.1%}")
print(f"   Средний предыдущий балл: {df['previous_score'].mean():.1f}")
print(f"   Средние часы сна: {df['sleep_hours'].mean():.1f}")

print("\n🎓 Распределение по специальностям:")
print(df['major'].value_counts())

print("\n📅 Распределение по семестрам:")
print(df['semester'].value_counts().sort_index())

print("\n👀 Первые 5 строк данных:")
print(df.head())