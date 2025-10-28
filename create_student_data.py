import pandas as pd
import numpy as np

# Устанавливаем seed для воспроизводимости
np.random.seed(42)

# Количество студентов
n_students = 100

# Генерируем данные
data = {
    'hours_studied': np.random.randint(1, 16, n_students),
    'attendance': np.round(np.random.uniform(0.3, 1.0, n_students), 2),
    'previous_score': np.random.randint(25, 96, n_students),
    'sleep_hours': np.random.randint(3, 9, n_students),
    'coffee_cups': np.random.randint(0, 7, n_students),
    'extracurricular': np.random.choice([0, 1], n_students, p=[0.4, 0.6])
}

df = pd.DataFrame(data)

# Создаем целевую переменную на основе логики
# Студент с большей вероятностью сдает экзамен если:
# - учился больше 6 часов
# - посещаемость выше 0.8  
# - предыдущие оценки выше 70
# - спал достаточно (6+ часов)
# - не перебрал с кофе (<4 чашек)

def calculate_pass_probability(row):
    probability = 0
    
    # Часы учебы
    if row['hours_studied'] > 10:
        probability += 0.4
    elif row['hours_studied'] > 6:
        probability += 0.3
    elif row['hours_studied'] > 3:
        probability += 0.1
    
    # Посещаемость
    if row['attendance'] > 0.9:
        probability += 0.3
    elif row['attendance'] > 0.7:
        probability += 0.2
    
    # Предыдущие оценки
    if row['previous_score'] > 85:
        probability += 0.4
    elif row['previous_score'] > 70:
        probability += 0.2
    
    # Сон
    if row['sleep_hours'] >= 7:
        probability += 0.2
    elif row['sleep_hours'] >= 5:
        probability += 0.1
    
    # Кофе (отрицательное влияние)
    if row['coffee_cups'] > 4:
        probability -= 0.3
    elif row['coffee_cups'] > 2:
        probability -= 0.1
    
    # Дополнительные занятия
    if row['extracurricular'] == 1:
        probability += 0.1
    
    return probability

# Применяем функцию и создаем целевую переменную
df['pass_probability'] = df.apply(calculate_pass_probability, axis=1)
df['passed_exam'] = (df['pass_probability'] > 0.5).astype(int)

# Удаляем промежуточную колонку
df = df.drop('pass_probability', axis=1)

# Сохраняем в CSV
df.to_csv('students_data.csv', index=False)

print("Файл 'students_data.csv' успешно создан!")
print(f"Размер данных: {df.shape}")
print(f"Процент сдавших: {df['passed_exam'].mean():.1%}")
print("\nПервые 10 строк:")
print(df.head(10))