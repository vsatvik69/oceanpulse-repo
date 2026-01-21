
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from utils.model_utils import save_model
import numpy as np
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)


RF_PARAMS = {
    'n_estimators': 200,          
    'max_depth': 15,              # Limit tree depth
    'min_samples_leaf': 3,        
    'random_state': 42,
    'n_jobs': -1                  # Using available CPU cores for speed
}

def train_model(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, save_path: str = "models/oceanpulse_model.pkl") -> RandomForestClassifier:
    
    logger.info("Initializing Random Forest Classifier with improved parameters.")
    clf = RandomForestClassifier(**RF_PARAMS)
    
    
    clf.fit(X_train, y_train)
    logger.info("Model training complete.")

    
    y_pred = clf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    
    
    target_names = ['Genuine (0)', 'Spoofed (1)', 'Corrupted (2)']
    report = classification_report(y_test, y_pred, target_names=target_names, zero_division=0)
    logger.info("\n--- Classification Report ---\n" + report)

    
    save_model(clf, save_path)
    logger.info(f"Trained model saved to {save_path}")
    
    return clf

def predict(model: RandomForestClassifier, features: np.ndarray) -> Dict[str, Any]:
    
    
    features_2d = features.reshape(1, -1)
    
    
    pred_id = model.predict(features_2d)[0]
    
    
    probabilities = model.predict_proba(features_2d)[0]

    label_map = {0:'Genuine', 1:'Spoofed', 2:'Corrupted'}
    
    
    prob_map = {label_map[i]: prob for i, prob in enumerate(probabilities)}
    
    return {
        'predicted_id': int(pred_id),
        'predicted_label': label_map[pred_id],
        'probabilities': prob_map
    }
