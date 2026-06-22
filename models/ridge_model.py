from sklearn.linear_model import Ridge
import joblib
import os
from models.evaluation import calculate_metrics

def train_ridge(X_train, X_test, y_train, y_test):
    """
    Обучает модель Ridge Regression.
    """
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)
    
    os.makedirs("storage/models", exist_ok=True)
    joblib.dump(model, "storage/models/ridge_model.pkl")
    
    return model, predictions, metrics
