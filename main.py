# main.py с меню
import joblib
import pandas as pd
import sys

def login():
    print("=== СИСТЕМА ПРОГНОЗИРОВАНИЯ УСПЕВАЕМОСТИ ===")
    for attempt in range(3):
        user = input("Логин: ")
        pwd = input("Пароль: ")
        if user == "admin" and pwd == "pass":
            print("Доступ разрешён.\n")
            return True
        else:
            print(f"Неверный логин или пароль. Осталось попыток: {2 - attempt}\n")
    print("Превышено число попыток. Выход.")
    return False

def load_model():
    try:
        model = joblib.load('best_student_model.pkl')
        print("Модель успешно загружена.\n")
        return model
    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        sys.exit(1)

def clean_data(df):
    df.columns = df.columns.str.replace('"', '').str.replace('\t', '').str.strip()
    grade_cols = ['Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)']
    for col in grade_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    return df

def load_students_data(csv_path):
    try:
        df = pd.read_csv(csv_path, sep=';')
        df = clean_data(df)
        if 'Target' in df.columns:
            X = df.drop(columns=['Target'])
        else:
            X = df.copy()
        return df, X
    except Exception as e:
        print(f"Ошибка загрузки CSV: {e}")
        sys.exit(1)

def show_students_list(df, limit=10):
    print(f"\n--- СПИСОК СТУДЕНТОВ (первые {limit}) ---")
    display_cols = [col for col in df.columns if col in ['Age at enrollment', 'Curricular units 2nd sem (approved)', 'Curricular units 2nd sem (grade)', 'Scholarship holder', 'Tuition fees up to date']]
    if not display_cols:
        display_cols = df.columns[:5]
    print(df[display_cols].head(limit).to_string())
    print(f"\nВсего студентов: {len(df)}")

def predict_student(model, student_data):
    pred = model.predict(student_data)[0]
    proba = model.predict_proba(student_data)[0]
    return pred, proba

def main():
    if not login():
        return
    model = load_model()
    csv_path = input("Введите путь к CSV-файлу (Enter для students_final.csv): ").strip()
    if csv_path == "":
        csv_path = "students_final.csv"
    df_full, X = load_students_data(csv_path)

    while True:
        print("\n" + "="*40)
        print("МЕНЮ:")
        print("1 - Показать список студентов")
        print("2 - Прогноз по номеру студента")
        print("3 - Выход")
        choice = input("Выберите действие (1-3): ").strip()

        if choice == '1':
            show_students_list(df_full)
        elif choice == '2':
            try:
                idx = int(input("Введите номер строки студента: "))
                if idx < 0 or idx >= len(df_full):
                    print("Неверный номер. Попробуйте снова.")
                    continue
                student_data = X.iloc[[idx]]
                pred, proba = predict_student(model, student_data)
                print(f"\n--- РЕЗУЛЬТАТ ПРОГНОЗА ДЛЯ СТУДЕНТА №{idx} ---")
                if pred == 1:
                    print("✅ Студент, скорее всего, ЗАКОНЧИТ обучение (Graduate)")
                else:
                    print("❌ Студент, скорее всего, ОТЧИСЛИТСЯ (Dropout)")
                print(f"Вероятность отчисления: {proba[0]*100:.1f}%")
                print(f"Вероятность успешного завершения: {proba[1]*100:.1f}%")
            except ValueError:
                print("Ошибка: введите целое число.")
        elif choice == '3':
            print("Работа завершена.")
            break
        else:
            print("Неверный пункт меню. Попробуйте снова.")

if __name__ == "__main__":
    main()