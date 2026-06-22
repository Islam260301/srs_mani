# Streamlit - фреймворк для создания веб-интерфейса (UI элементы)
import streamlit as st
# Pandas - работа с табличными данными
import pandas as pd
# Matplotlib - построение базовых графиков
import matplotlib.pyplot as plt
# Seaborn - более красивая визуализация поверх matplotlib
import seaborn as sns
# Joblib - загрузка сохранённых моделей из файлов
import joblib

def show_analytics():
    """
    Страница аналитики: показывает графики, важность признаков и метрики моделей
    """

    st.title("📈 Аналитика и оценка моделей")  # заголовок страницы с иконкой

    # Проверяем, что модели обучены и данные загружены (хранятся в session_state)
    if 'models_trained' in st.session_state and 'df' in st.session_state:

        df = st.session_state.df  # загружаем датасет из сессии

        # Создаём две колонки для размещения графиков рядом
        col1, col2 = st.columns(2)

        with col1:  # левая колонка
            st.subheader("Корреляционная матрица")  # заголовок подсекции

            # Выбираем только числовые колонки (для корреляции нужны числа)
            numeric_df = df.select_dtypes(include=['float64', 'int64'])

            # Создаём фигуру (размер 10x8 дюймов)
            fig, ax = plt.subplots(figsize=(10, 8))

            # Строим тепловую карту корреляции
            # annot=True - показывать числа в ячейках
            # fmt=".2f" - округление до 2 знаков
            # cmap='coolwarm' - цветовая схема (синий-красный)
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap='coolwarm', ax=ax)

            st.pyplot(fig)  # отображаем график в Streamlit

        with col2:  # правая колонка
            st.subheader("Распределение итогового балла")  # заголовок подсекции

            fig, ax = plt.subplots()  # создаём фигуру (авторазмер)

            # Гистограмма с ядерной оценкой плотности (kde=True)
            # color='skyblue' - голубой цвет
            sns.histplot(df['final_score'], kde=True, ax=ax, color='skyblue')

            st.pyplot(fig)  # отображаем график

        st.divider()  # горизонтальная разделительная линия

        # Создаём ещё две колонки для следующего ряда графиков
        col3, col4 = st.columns(2)

        with col3:  # левая колонка
            st.subheader("Важность признаков (Ridge)")  # заголовок подсекции

            # Загружаем обученную Ridge-модель
            model = joblib.load("storage/models/ridge_model.pkl")

            # Список признаков в том же порядке, что и при обучении
            features = [
                'attendance_percent', 'study_hours', 'labs_percent',
                'course', 'gender', 'discipline', 'teacher',
                'age', 'work_experience'
            ]

            # Для линейной модели важность = абсолютное значение коэффициента
            # Чем больше коэффициент, тем сильнее признак влияет на предсказание
            importance = pd.DataFrame({
                'feature': features,  # названия признаков
                'importance': abs(model.coef_)  # модуль коэффициента
            })

            # Сортируем по убыванию важности
            importance = importance.sort_values('importance', ascending=False)

            fig, ax = plt.subplots()  # создаём фигуру

            # Горизонтальная столбчатая диаграмма важности признаков
            sns.barplot(x='importance', y='feature', data=importance, ax=ax)

            st.pyplot(fig)  # отображаем график

        with col4:  # правая колонка
            st.subheader("Actual vs Predicted (Ridge)")  # заголовок подсекции

            # Берём тестовые данные из сессии
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test

            # Делаем предсказания для тестовой выборки
            y_pred = model.predict(X_test)

            fig, ax = plt.subplots()  # создаём фигуру

            # Точечная диаграмма: реальные vs предсказанные значения
            # alpha=0.5 - полупрозрачные точки (чтобы видеть плотность)
            plt.scatter(y_test, y_pred, alpha=0.5)

            # Красная пунктирная линия y=x (идеальные предсказания)
            # Чем ближе точки к линии, тем лучше модель
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)

            plt.xlabel('Actual')    # подпись оси X
            plt.ylabel('Predicted') # подпись оси Y

            st.pyplot(fig)  # отображаем график

        st.divider()  # разделительная линия

        # Блок сравнения всех моделей
        st.subheader("Сравнение моделей")  # заголовок подсекции

        # Достаём метрики из сессии и транспонируем
        # T - меняет местами строки и столбцы (модели становятся строками)
        metrics_df = pd.DataFrame(st.session_state.metrics).T

        st.table(metrics_df)  # отображаем как таблицу (не интерактивную)

        # Визуализация метрик в виде столбчатых диаграмм
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))  # 1 строка, 3 колонки графиков

        # График для R² (чем выше, тем лучше)
        metrics_df['R2'].plot(kind='bar', ax=ax[0], title='R² (Higher is better)')

        # График для MAE (чем ниже, тем лучше)
        metrics_df['MAE'].plot(kind='bar', ax=ax[1], title='MAE (Lower is better)')

        # График для RMSE (чем ниже, тем лучше)
        metrics_df['RMSE'].plot(kind='bar', ax=ax[2], title='RMSE (Lower is better)')

        plt.tight_layout()  # автоматически подгоняет расстояния между графиками
        st.pyplot(fig)  # отображаем графики

    else:
        # Если модели не обучены или данные не загружены
        st.error("Инициализируйте систему на главной странице.")

# Запуск при прямом вызове файла
if __name__ == "__main__":
    show_analytics()