# pandas - работа с табличными данными (чтение CSV, обработка)
import pandas as pd
# numpy - математические операции
import numpy as np
# train_test_split - разделение данных на обучающую и тестовую выборки
from sklearn.model_selection import train_test_split
# LabelEncoder - преоброзование в числа
from sklearn.preprocessing import LabelEncoder
# joblib - сохранение/загрузка моделей и энкодеров
import joblib
# os - работа с файловой системой (проверка существования файлов, создание папок)
import os

def prepare_data(csv_path: str = "data/dataset.csv"):
    """
    Загружает данные, выполняет предобработку и разделяет на train/test.
    
    Параметры:
        csv_path (str): путь к CSV-файлу с данными
        
    Возвращает:
        X_train, X_test, y_train, y_test - признаки и целевая переменная для обучения
    """

    # Проверяем, существует ли файл с данными
    # Если нет - выбрасываем исключение с понятным сообщением
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл {csv_path} не найден.")

    # Читаем CSV-файл в pandas DataFrame
    # pandas автоматически определит типы данных
    df = pd.read_csv(csv_path)

    # 2. Преобразование даты рождения (уже есть age, но преобразуем birth_date в datetime)
    # pd.to_datetime() - конвертирует строки в формат datetime для работы с датами
    df['birth_date'] = pd.to_datetime(df['birth_date'])

    # 3. LabelEncoder для категориальных признаков
    # Список колонок, которые нужно закодировать (преобразовать текст в числа)
    categorical_cols = ['gender', 'discipline', 'teacher', 'work_experience']
    encoders = {}  # словарь для хранения обученных энкодеров

    # Цикл по каждому категориальному признаку
    for col in categorical_cols:
        le = LabelEncoder()  # создаём новый энкодер для каждой колонки
        # fit_transform() - обучаем энкодер и сразу преобразуем данные
        # astype(str) - гарантируем, что данные в строковом формате
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le  # сохраняем энкодер для будущего использования

    # Сохраним энкодеры для будущего использования в Predictor
    # Создаём папку storage/models, если её нет
    os.makedirs("storage/models", exist_ok=True)
    # joblib.dump() - сохраняем объект в файл (аналог pickle, но эффективнее для больших данных)
    joblib.dump(encoders, "storage/models/encoders.pkl")

    # 4. Выбор признаков для обучения
    # features - список колонок, которые будут использоваться для предсказания
    features = [
        'attendance_percent', 'study_hours', 'labs_percent',
        'course', 'gender', 'discipline', 'teacher',
        'age', 'work_experience'
    ]
    target = 'final_score'  # целевая переменная (то, что будем предсказывать)

    # X - матрица признаков (все колонки из списка features)
    X = df[features]
    # y - целевая переменная (final_score)
    y = df[target]

    # 5. Разделение на train и test
    # test_size=0.2 - 20% данных уходит на тест, 80% на обучение
    # random_state=42 - фиксируем seed для воспроизводимости разбиения
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Возвращаем 4 компонента: признаки и целевую переменную для обучения и теста
    return X_train, X_test, y_train, y_test

# Запуск при прямом вызове файла
if __name__ == "__main__":
    # Вызываем функцию подготовки данных
    X_train, X_test, y_train, y_test = prepare_data()
    print("Данные успешно подготовлены.")