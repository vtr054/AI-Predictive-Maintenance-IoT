from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

class PredictiveMaintenanceModel:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, 
            random_state=random_state,
            class_weight='balanced'  # Handle imbalance between healthy and failure logs
        )
        self.is_trained = False

    def train(self, X, y):
        """Trains the model."""
        print("Training Random Forest model...")
        self.model.fit(X, y)
        self.is_trained = True
        return self

    def predict(self, X):
        """Makes predictions (0 or 1)."""
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        return self.model.predict(X)

    def save(self, path='models/model.joblib'):
        """Saves the trained model."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path='models/model.joblib'):
        """Loads a saved model."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found at {path}")
        model_obj = PredictiveMaintenanceModel()
        model_obj.model = joblib.load(path)
        model_obj.is_trained = True
        return model_obj
