import streamlit as st
import pandas as pd

def show_dataset():
    st.title("📊 Исследование данных")

    if 'df' in st.session_state:
        df = st.session_state.df
        
        st.subheader("Фильтры")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            course_filter = st.multiselect("Курс", options=sorted(df['course'].unique()), default=sorted(df['course'].unique()))
        with col2:
            discipline_filter = st.multiselect("Дисциплина", options=df['discipline'].unique(), default=df['discipline'].unique())
        with col3:
            teacher_filter = st.multiselect("Преподаватель", options=df['teacher'].unique(), default=df['teacher'].unique())
        with col4:
            gender_filter = st.multiselect("Пол", options=df['gender'].unique(), default=df['gender'].unique())
            
        filtered_df = df[
            (df['course'].isin(course_filter)) &
            (df['discipline'].isin(discipline_filter)) &
            (df['teacher'].isin(teacher_filter)) &
            (df['gender'].isin(gender_filter))
        ]
        
        # Убираем указанные колонки полностью из отображения
        display_df = filtered_df.drop(columns=['final_score'])
        
        st.dataframe(display_df, height=600, use_container_width=True)
        
        st.subheader("Статистика по выборке")
        c1, = st.columns(1)
        c1.metric("Средняя посещаемость (%)", round(filtered_df['attendance_percent'].mean(), 2))
    else:
        st.error("Данные не загружены. Пожалуйста, вернитесь на главную страницу.")

if __name__ == "__main__":
    show_dataset()
