

from utils.audio_loader import load_dataset
from utils.feature_utils import extract_features
from utils.model_utils import save_model
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

SCALER_PATH = 'models/scaler.pkl'

def prepare_dataset(data_folder: str, validation_size: float = 0.2, test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    
    
    X_audio, y = load_dataset(data_folder)
    
    if not X_audio:
        logger.error("No audio signals loaded from the dataset.")
        raise ValueError("No audio signals loaded.")

    X_features = []
    logger.info(f"Found {len(X_audio)} audio files. Starting feature extraction...")
    
    for audio in tqdm(X_audio, desc="Extracting Features"):
        X_features.append(extract_features(audio))

    X_full = np.array(X_features)
    y_full = np.array(y)
    
    if X_full.size == 0:
        raise ValueError("No features extracted. Check your audio files or feature_utils.")

    logger.info(f"Feature matrix shape: {X_full.shape}. Starting Scaling...")

    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    
    save_model(scaler, SCALER_PATH)
    logger.info(f"Feature scaler saved to {SCALER_PATH}")

    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, 
        y_full, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y_full
    )

    
    val_rel_size = validation_size / (1 - test_size)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_rel_size, 
        random_state=random_state,
        stratify=y_temp
    )

    logger.info(f"Data split complete. Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test