import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def calculate_metrics(y_true, y_pred) -> dict:
    """
    Рассчитывает метрики качества регрессии.
    """
    # R2 (коэффициент детерминации) - от 0 до 1, чем ближе к 1, тем лучше
    # Показывает, сколько процентов дисперсии объясняет модель
    r2 = r2_score(y_true, y_pred)

    # MAE (Mean Absolute Error) - средняя абсолютная ошибка
    # Показывает среднее отклонение предсказаний от реальных значений (в тех же единицах)
    mae = mean_absolute_error(y_true, y_pred)

    # RMSE (Root Mean Squared Error) - корень из среднеквадратичной ошибки
    # Более чувствителен к большим ошибкам, чем MAE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    return {
        "R2": round(r2, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4)
    }
