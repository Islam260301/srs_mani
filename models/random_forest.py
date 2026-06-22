from sklearn.ensemble import RandomForestRegressor
import joblib
import os
from models.evaluation import calculate_metrics

def train_rf(X_train, X_test, y_train, y_test):
    """
    Обучает модель Random Forest Regressor.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)
    
    os.makedirs("storage/models", exist_ok=True)
    joblib.dump(model, "storage/models/random_forest.pkl")
    
    return model, predictions, metrics
