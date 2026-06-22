import pandas as pd
import joblib
import os

def predict_student(data: dict) -> dict:
    """
    Делает предсказание итогового балла на основе входных данных.
    Возвращает словарь с предсказаниями всех моделей.
    """
    # Загрузка энкодеров
    encoders = joblib.load("storage/models/encoders.pkl")
    
    # Подготовка данных
    df = pd.DataFrame([data])
    
    # Применяем LabelEncoder
    categorical_cols = ['gender', 'discipline', 'teacher', 'work_experience']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = encoders[col].transform(df[col].astype(str))
            
    # Признаки в правильном порядке (как при обучении)
    features = [
        'attendance_percent', 'study_hours', 'labs_percent', 
        'course', 'gender', 'discipline', 'teacher', 
        'age', 'work_experience'
    ]
    X = df[features]
    
    # Загрузка моделей и предсказание
    models = {
        'ridge': "storage/models/ridge_model.pkl",
        'linear': "storage/models/linear_model.pkl",
        'rf': "storage/models/random_forest.pkl",
        'gb': "storage/models/gradient_boosting.pkl"
    }
    
    results = {}
    for name, path in models.items():
        if os.path.exists(path):
            model = joblib.load(path)
            score = model.predict(X)[0]
            results[name] = max(0, min(100, round(score, 2)))
            
    return results
