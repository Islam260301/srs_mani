# Streamlit - фреймворк для веб-интерфейса (кнопки, колонки, метрики)
import streamlit as st
# Pandas - работа с табличными данными (DataFrame, отображение таблиц)
import pandas as pd
# explain_prediction - генерация текстового объяснения прогноза (LLM)
from llm.explain_prediction import explain_prediction
# recommend_student - генерация рекомендаций для студента (LLM)
from llm.recommendations import recommend_student
# predict_student - получение предсказаний от всех моделей
from models.predictor import predict_student

def show_prediction():
    """
    Страница прогнозирования: поиск студента, предсказание баллов и LLM-анализ
    """

    st.title("🔮 Прогноз успеваемости")  # заголовок страницы с иконкой

    # Проверяем, что данные загружены (хранятся в session_state)
    if 'df' in st.session_state:
        df = st.session_state.df  # загружаем датасет из сессии

        # Инициализация последнего поиска, если его нет
        # session_state хранит состояние между перезагрузками страницы
        if 'last_search' not in st.session_state:
            st.session_state.last_search = ""  # пустая строка по умолчанию

        st.subheader("Поиск студента")  # заголовок подсекции

        # Поле ввода с сохранённым значением последнего поиска
        search_name = st.text_input("Введите ФИО студента для прогноза", value=st.session_state.last_search)

        # Сохраняем поиск в session_state, если он изменился
        if search_name != st.session_state.last_search:
            st.session_state.last_search = search_name  # обновляем последний поиск
            st.session_state.selected_student = None    # сбрасываем выбранного студента
            st.rerun()  # перезапускаем страницу для обновления

        selected_student = st.session_state.get('selected_student', None)  # получаем выбранного студента

        # Логика поиска студента (если есть текст поиска и студент ещё не выбран)
        if search_name and selected_student is None:
            # Поиск точного совпадения (без учёта регистра, убираем пробелы по краям)
            matches = df[df['full_name'].str.lower() == search_name.lower().strip()]

            if len(matches) == 0:
                # Если точного совпадения нет, ищем частичное (содержит подстроку)
                matches = df[df['full_name'].str.contains(search_name, case=False, na=False)]

                if len(matches) == 0:
                    st.warning("Студент не найден. Попробуйте уточнить ФИО.")  # предупреждение
                elif len(matches) == 1:  # найдено ровно одно совпадение
                    selected_student = matches.iloc[0]  # берём первую (и единственную) запись
                    st.session_state.selected_student = selected_student  # сохраняем в сессию
                    st.success(f"Найден студент: {selected_student['full_name']}")  # сообщение об успехе
                    st.rerun()  # перезапускаем страницу
                else:  # найдено несколько совпадений
                    st.info(f"Найдено несколько совпадений ({len(matches)}). Выберите нужного студента из списка:")
                    # Отображаем краткую информацию для выбора (ID, ФИО, курс, дисциплина)
                    display_matches = matches[['student_id', 'full_name', 'course', 'discipline']]
                    st.dataframe(display_matches, use_container_width=True)  # таблица на всю ширину

                    # Выпадающий список для выбора студента по ID
                    student_id_to_select = st.selectbox(
                        "Выберите ID студента",
                        options=matches['student_id'].tolist(),  # варианты: список ID
                        format_func=lambda x: f"ID: {x} - {matches[matches['student_id']==x]['full_name'].values[0]}"
                        # format_func - как отображать каждый вариант в списке
                    )

                    if st.button("Подтвердить выбор"):  # кнопка подтверждения
                        selected_student = matches[matches['student_id'] == student_id_to_select].iloc[0]
                        st.session_state.selected_student = selected_student  # сохраняем
                        st.rerun()  # перезапускаем страницу

            elif len(matches) == 1:  # точное совпадение с одним студентом
                selected_student = matches.iloc[0]
                st.session_state.selected_student = selected_student
                st.rerun()

            else:  # несколько студентов с одинаковым ФИО
                st.info(f"Найдено несколько студентов с ФИО '{search_name}'. Выберите нужного:")
                display_matches = matches[['student_id', 'full_name', 'course', 'discipline']]
                st.dataframe(display_matches, use_container_width=True)

                student_id_to_select = st.selectbox(
                    "Выберите ID студента",
                    options=matches['student_id'].tolist(),
                    format_func=lambda x: f"ID: {x} - {matches[matches['student_id']==x]['full_name'].values[0]}"
                )

                if st.button("Подтвердить выбор"):
                    selected_student = matches[matches['student_id'] == student_id_to_select].iloc[0]
                    st.session_state.selected_student = selected_student
                    st.rerun()

        # Блок отображения данных выбранного студента
        if selected_student is not None:
            # Заголовок и кнопка сброса в одной строке
            col_header1, col_header2 = st.columns([5, 1])  # 5:1 - пропорция ширины колонок
            with col_header1:
                st.subheader(f"Прогноз для: {selected_student['full_name']}")  # ФИО студента
            with col_header2:
                if st.button("Сбросить"):  # кнопка сброса
                    st.session_state.selected_student = None  # очищаем выбранного студента
                    st.session_state.last_search = ""  # очищаем поиск
                    st.rerun()  # перезапускаем страницу

            st.divider()  # разделительная линия

            # Отображение данных студента в виде таблицы
            st.subheader("Данные студента")
            student_row = pd.DataFrame([selected_student])  # превращаем Series в DataFrame

            # Список колонок для отображения (без ID и даты рождения)
            cols_to_show = [
                'full_name', 'course', 'discipline', 'teacher',
                'attendance_percent', 'study_hours', 'labs_percent',
                'gender', 'age', 'work_experience'
            ]
            st.dataframe(student_row[cols_to_show], use_container_width=True, hide_index=True)  # таблица без индекса

            st.divider()  # разделительная линия

            # Подготовка данных для предиктора (словарь из строки студента)
            input_data = selected_student.to_dict()  # Series → dict

            # Вызов прогноза (все модели)
            predictions = predict_student(input_data)  # возвращает словарь с предсказаниями

            # Отображение результатов в двух колонках (основной прогноз + остальные модели)
            col_main, col_metrics = st.columns([1, 2])  # 1:2 - основная прогноз шире

            with col_main:  # левая колонка (основной прогноз)
                st.metric("Основной прогноз (Ridge)", f"{predictions['ridge']} баллов")  # крупная метрика
                st.info("Ridge Regression является основной моделью системы.")  # пояснение

            with col_metrics:  # правая колонка (другие модели)
                c1, c2, c3 = st.columns(3)  # 3 колонки для 3 моделей
                c1.metric("Linear", predictions['linear'])  # линейная регрессия
                c2.metric("Random Forest", predictions['rf'])  # случайный лес
                c3.metric("Gradient Boosting", predictions['gb'])  # градиентный бустинг

            st.divider()  # разделительная линия

            # Расширенное объяснение и рекомендации с помощью LLM
            st.subheader("🤖 Анализ и рекомендации (LLM)")

            # Генерация объяснения прогноза (на основе данных и предсказания Ridge)
            explanation = explain_prediction(input_data, predictions['ridge'])
            # Генерация рекомендаций для студента
            recommendations = recommend_student(input_data)

            # Отображение в двух колонках
            col_exp, col_rec = st.columns(2)
            with col_exp:
                st.markdown("### Объяснение прогноза")  # заголовок
                st.write(explanation)  # вывод текста объяснения

            with col_rec:
                st.markdown("### Рекомендации")  # заголовок
                st.write(recommendations)  # вывод текста рекомендаций

    else:
        # Если данные не загружены
        st.error("Инициализируйте систему на главной странице.")

# Запуск при прямом вызове файла
if __name__ == "__main__":
    show_prediction()