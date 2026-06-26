import streamlit as st
import pandas as pd
import joblib

# ------------------- АВТОРИЗАЦИЯ -------------------
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if not st.session_state.authenticated:
        st.title("Авторизация")
        login = st.text_input("Логин")
        password = st.text_input("Пароль", type="password")
        if st.button("Войти"):
            if login == "admin" and password == "pass":
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Неверный логин или пароль")
        return False
    return True

# ------------------- ЗАГРУЗКА МОДЕЛИ -------------------
@st.cache_resource
def load_model():
    return joblib.load('best_student_model.pkl')

# ------------------- ОЧИСТКА ДАННЫХ (как в main.py) -------------------
def clean_data(df):
    df.columns = df.columns.str.replace('"', '').str.replace('\t', '').str.strip()
    grade_cols = ['Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)']
    for col in grade_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    return df

# ------------------- ОСНОВНОЙ ИНТЕРФЕЙС -------------------
def main():
    st.title("Прогнозирование успеваемости студентов")
    st.markdown("Загрузите CSV-файл с данными студентов или используйте файл по умолчанию.")

    # Загрузка CSV
    csv_file = st.file_uploader("Выберите CSV-файл", type="csv")
    if csv_file is not None:
        df = pd.read_csv(csv_file, sep=';')
        st.success("Файл загружен.")
    else:
        try:
            df = pd.read_csv('students_final.csv', sep=';')
            st.info("Используется файл students_final.csv (по умолчанию).")
        except:
            st.error("Файл students_final.csv не найден. Загрузите файл вручную.")
            return

    df = clean_data(df)
    if 'Target' in df.columns:
        X = df.drop(columns=['Target'])
    else:
        X = df.copy()

    st.subheader("Список студентов (первые 10)")
    display_cols = [col for col in df.columns if col in ['Age at enrollment', 'Curricular units 2nd sem (approved)',
                                                         'Curricular units 2nd sem (grade)', 'Scholarship holder',
                                                         'Tuition fees up to date']]
    if not display_cols:
        display_cols = df.columns[:5]
    st.dataframe(df[display_cols].head(10))
    st.write(f"Всего студентов: {len(df)}")

    # Ввод номера строки
    idx = st.number_input("Введите номер строки студента", min_value=0, max_value=len(df)-1, step=1, value=0)
    if st.button("Прогноз"):
        model = load_model()
        student_data = X.iloc[[idx]]
        pred = model.predict(student_data)[0]
        proba = model.predict_proba(student_data)[0]

        st.markdown("---")
        st.subheader("Результат прогноза")
        if pred == 1:
            st.success(f"✅ **Graduate** – студент, скорее всего, закончит обучение")
        else:
            st.error(f"❌ **Dropout** – студент, скорее всего, отчислится")
        st.write(f"**Вероятность отчисления:** {proba[0]*100:.1f}%")
        st.write(f"**Вероятность успешного завершения:** {proba[1]*100:.1f}%")

if __name__ == "__main__":
    if check_password():
        main()