import pandas as pd

# Загружаем исходный файл
df = pd.read_csv('students_final.csv', sep=';')
df.columns = df.columns.str.replace('"', '').str.replace('\t', '').str.strip()

# Список колонок, которые могут содержать нечисловые значения
grade_cols = ['Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)']

for col in grade_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# Сохраняем очищенный файл
df.to_csv('students_cleaned.csv', sep=';', index=False)
print("Очищенный файл сохранён как students_cleaned.csv")