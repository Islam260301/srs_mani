# Streamlit - фреймворк для веб-интерфейса (колонки, метрики, навигация)
import streamlit as st
# Pandas - работа с табличными данными
import pandas as pd
# OS - проверка существования файлов и папок
import os
# prepare_data - загрузка и предобработка данных
from data.preprocessing import prepare_data
# train_ridge - обучение гребневой регрессии
from models.ridge_model import train_ridge
# train_linear - обучение линейной регрессии
from models.linear_model import train_linear
# train_rf - обучение случайного леса
from models.random_forest import train_rf
# train_gb - обучение градиентного бустинга
from models.gradient_boosting import train_gb

# Настройка страницы Streamlit
st.set_page_config(
    page_title="Student Performance Prediction System",  # заголовок вкладки браузера
    page_icon="🎓",  # иконка вкладки
    layout="wide"  # широкий режим отображения
)

# Скрытие системных элементов Streamlit (UI для красоты)
hide_st_style = """
            <style>
            #MainMenu {visibility: hidden;}  /* скрыть главное меню */
            footer {visibility: hidden;}     /* скрыть футер */
            header {visibility: hidden;}     /* скрыть хедер */
            .stDeployButton {display:none;}  /* скрыть кнопку деплоя */
            #stDecoration {display:none;}    /* скрыть декоративные элементы */
            </style>
            """
st.markdown(hide_st_style, unsafe_allow_html=True)  # применяем CSS

def main():
    """
    Главная функция приложения: навигация, инициализация данных и моделей
    """

    st.sidebar.title("Навигация")  # заголовок сайдбара (боковое меню)

    # Проверяем, существует ли файл с данными
    if not os.path.exists("data/dataset.csv"):
        st.warning("Датасет не найден. Сгенерируйте его в модуле данных.")  # предупреждение
        return  # прерываем выполнение, если данных нет

    # Загрузка и обучение при первом запуске (проверяем флаг в session_state)
    if 'models_trained' not in st.session_state:
        # 1. Загружаем и подготавливаем данные
        X_train, X_test, y_train, y_test = prepare_data()  # разделяем на train/test

        # 2. Обучаем все 4 модели и получаем метрики
        _, _, metrics_ridge = train_ridge(X_train, X_test, y_train, y_test)  # гребневая
        _, _, metrics_linear = train_linear(X_train, X_test, y_train, y_test)  # линейная
        _, _, metrics_rf = train_rf(X_train, X_test, y_train, y_test)  # случайный лес
        _, _, metrics_gb = train_gb(X_train, X_test, y_train, y_test)  # градиентный бустинг

        # 3. Сохраняем метрики всех моделей в session_state
        st.session_state.metrics = {
            'Ridge': metrics_ridge,
            'Linear': metrics_linear,
            'Random Forest': metrics_rf,
            'Gradient Boosting': metrics_gb
        }
        st.session_state.models_trained = True  # флаг, что модели обучены
        st.session_state.X_test = X_test  # тестовые признаки для аналитики
        st.session_state.y_test = y_test  # тестовые целевые значения
        st.session_state.df = pd.read_csv("data/dataset.csv")  # исходный датасет

    # Дополнительное скрытие элементов интерфейса (повторно для всех страниц)
    hide_st_style = """
                <style>
                #MainMenu {visibility: hidden;}  /* скрыть главное меню */
                footer {visibility: hidden;}     /* скрыть футер */
                header {visibility: hidden;}     /* скрыть хедер */
                .stDeployButton {display:none;}  /* скрыть кнопку деплоя */
                #stDecoration {display:none;}    /* скрыть декоративные элементы */
                [data-testid="stSidebarNav"] {display: none !important;}  /* скрыть навигацию в сайдбаре */
                /* Увеличение высоты таблицы датасета */
                [data-testid="stTable"] { height: 600px !important; }  /* таблица выше */
                </style>
                """
    st.markdown(hide_st_style, unsafe_allow_html=True)

    # Радиокнопки для выбора страницы
    page = st.sidebar.radio("Перейти к:", ["Главная", "Датасет", "Прогноз", "Аналитика"])

    # Навигация: показываем нужную страницу в зависимости от выбора
    if page == "Главная":
        show_home()  # главная страница
    elif page == "Датасет":
        from pages.Dataset import show_dataset  # импортируем функцию из модуля
        show_dataset()  # страница с датасетом
    elif page == "Прогноз":
        from pages.Prediction import show_prediction  # импортируем функцию
        show_prediction()  # страница прогнозирования
    elif page == "Аналитика":
        from pages.Analytics import show_analytics  # импортируем функцию
        show_analytics()  # страница аналитики

def show_home():
    """
    Главная страница приложения с информацией о проекте и метриками
    """

    st.title("🎓 Student Performance Prediction System")  # заголовок страницы
    st.write("""
    Добро пожаловать в систему прогнозирования успеваемости студентов!
    Эта платформа использует машинное обучение для предсказания итогового балла на основе различных факторов.
    """)  # приветственное сообщение

    col1, col2 = st.columns(2)  # создаём две колонки для информации

    with col1:  # левая колонка
        st.subheader("О проекте")  # подзаголовок
        st.write("""
        Проект направлен на раннее выявление студентов из группы риска 
        и предоставление рекомендаций по улучшению их академических результатов.
        """)  # описание проекта

        # Отображаем количество студентов в базе
        if 'df' in st.session_state:
            st.metric("Количество студентов в базе", len(st.session_state.df))  # из сессии
        else:
            # если данных в сессии нет - загружаем из файла
            df = pd.read_csv("data/dataset.csv")
            st.metric("Количество студентов в базе", len(df))

    with col2:  # правая колонка
        st.subheader("Используемые модели")  # подзаголовок
        # Список используемых моделей
        st.write("* **Ridge Regression** (Основная)")  # гребневая - основная
        st.write("* Linear Regression")  # линейная
        st.write("* Random Forest Regressor")  # случайный лес
        st.write("* Gradient Boosting Regressor")  # градиентный бустинг

# Точка входа при запуске
if __name__ == "__main__":
    main()  # запускаем главную функцию