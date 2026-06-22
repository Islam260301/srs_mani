# pandas - работа с табличными данными (DataFrame, чтение/запись CSV)
import pandas as pd
# numpy - математические операции
import numpy as np
# Faker - генерация реалистичных фейковых данных (имена, даты рождения)
from faker import Faker
# random - генерация случайных чисел (randint, choice, seed)
import random
# os - работа с файловой системой (создание папок, пути)
import os
# date - работа с датами (вычисление возраста)
from datetime import date

def generate_dataset(n_samples: int = 300, output_path: str = "data/dataset.csv"):
    """Генерирует синтетический датасет студентов с целевой переменной final_score."""

    fake = Faker('ru_RU')                      # генератор русских фейковых данных
    np.random.seed(42)                         # фиксация seed для воспроизводимости
    random.seed(42)                            # фиксация seed для встроенного random

    disciplines = ['Математика', 'Физика', 'Информатика', 'История', 'Экономика']
    teachers = ['Иванов И.И.', 'Петров П.П.', 'Сидоров С.С.', 'Кузнецова А.А.', 'Смирнов В.В.']
    genders = ['М', 'Ж']                       # возможные значения для категориальных признаков

    data = []                                  # список для накопления записей

    for i in range(n_samples):                 # цикл генерации записей
        student_id = i + 1                     # уникальный ID студента
        full_name = fake.name()                # случайное ФИО
        course = random.randint(1, 4)          # курс от 1 до 4
        discipline = random.choice(disciplines) # случайная дисциплина
        teacher = random.choice(teachers)      # случайный преподаватель

        total_classes = 30                     # всего занятий (константа)
        attended_classes = random.randint(10, 30) # сколько посетил
        attendance_percent = (attended_classes / total_classes) * 100 # % посещаемости

        study_hours = random.uniform(2, 20)    # часы самост. работы в неделю

        gender = random.choice(genders)        # пол студента
        birth_date = fake.date_of_birth(minimum_age=17, maximum_age=25) # дата рождения
        age = (date(2026, 6, 21) - birth_date).days // 365 # возраст

        total_labs = 10                        # всего лабораторных (константа)
        completed_labs = random.randint(0, 10) # сколько выполнил
        labs_percent = (completed_labs / total_labs) * 100 # % выполненных лаб

        work_experience = random.choice(['Да', 'Нет']) # есть ли опыт работы

        noise = np.random.normal(0, 5)         # гауссов шум для реалистичности
        final_score = (                        # формула итогового балла
            0.50 * attendance_percent +        # 50% - посещаемость
            0.25 * study_hours +               # 25% - самост. работа
            0.25 * labs_percent +              # 25% - лабораторные
            noise                              # + шум
        )
        final_score = max(0, min(100, round(final_score, 2))) # обрезка до [0, 100]

        data.append({                          # добавляем запись в список
            'student_id': student_id,
            'full_name': full_name,
            'course': course,
            'discipline': discipline,
            'teacher': teacher,
            'attended_classes': attended_classes,
            'total_classes': total_classes,
            'attendance_percent': attendance_percent,
            'study_hours': study_hours,
            'gender': gender,
            'birth_date': birth_date,
            'age': age,
            'completed_labs': completed_labs,
            'labs_percent': labs_percent,
            'work_experience': work_experience,
            'final_score': final_score         # ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
        })

    df = pd.DataFrame(data)                    # создаём таблицу из списка словарей
    os.makedirs(os.path.dirname(output_path), exist_ok=True) # создаём папку, если нет
    df.to_csv(output_path, index=False, encoding='utf-8-sig') # сохраняем в CSV

    print(f"Датасет успешно сохранен в {output_path}")

if __name__ == "__main__":                     # запуск при прямом вызове файла
    generate_dataset()                         # генерация с параметрами по умолчанию