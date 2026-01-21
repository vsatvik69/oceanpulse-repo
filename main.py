from utils.audio_loader import load_audio_file
from utils.feature_utils import extract_features
from utils.model_utils import load_model
from modules.detection import predict
from modules.scoring import signal_integrity_score
from modules.heatmap_generator import generate_anomaly_heatmap
from utils.feature_utils import extract_features as feature_fn
from utils.plot_utils import plot_anomaly_heatmap
from modules.heatmap_generator import HOP_LENGTH
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as pl
import numpy as np
import logging
import sys



logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = "models/oceanpulse_model.pkl"
SCALER_PATH = "models/scaler.pkl"

OCEANPULSE_MODEL = None
FEATURE_SCALER = None

try:
    OCEANPULSE_MODEL = load_model(MODEL_PATH)
    FEATURE_SCALER = load_model(SCALER_PATH)
    logger.info("Successfully loaded trained model and feature scaler.")
except FileNotFoundError as e:
    logger.error(f"FATAL ERROR: Could not find required artifact file: {e}")
    sys.exit(1)


def process_new_signal(file_path: str):
    file_path_obj = Path(file_path)
    
    if not file_path_obj.exists():
        logger.error(f"File not found: {file_path}")
        return

    audio, sr = load_audio_file(file_path_obj)
    if audio is None:
        logger.error("Failed to load audio signal.")
        return

    features = feature_fn(audio, sr)
    if features.size == 0:
        logger.error("Failed to extract features from audio.")
        return
    
    features_2d = features.reshape(1, -1)
    scaled_features = FEATURE_SCALER.transform(features_2d)

    prediction_result = predict(OCEANPULSE_MODEL, scaled_features)
    
    score = signal_integrity_score(audio, sr)


    # --- Anomaly Heatmap Generation ---
    if prediction_result['predicted_id'] == 0:
        target_id = 1
        target_class_name = "Spoofed"
    else:
        target_id = prediction_result['predicted_id']
        target_class_name = prediction_result['predicted_label']

    spec, heatmap_array = generate_anomaly_heatmap(
        audio, 
        OCEANPULSE_MODEL, 
        FEATURE_SCALER, 
        feature_fn,
        target_class_id=target_id
    )
    # -----------------------------------
    
    print("\n================= OCEANPULSE SIGNAL ANALYSIS =================")
    print(f"File Processed        : {file_path_obj.name}")
    print("--------------")
    print(f"Prediction Type       : {prediction_result['predicted_label']}")
    
    predicted_label = prediction_result['predicted_label']
    confidence = prediction_result['probabilities'].get(predicted_label, 0.0)
    

    print("--- Integrity Score ---")
    print(f"Integrity Score (0-100) : {score:.2f} / 100")
    
    print("--- Diagnostic Heatmap ---")
    print(f"Heatmap Generated targeting Class: {target_class_name}")
    
    
    plot_anomaly_heatmap(spec, heatmap_array, sr, HOP_LENGTH, target_class_name)
    print("===============================================================\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    else:
        input_path = input("Enter path to new signal: ")
        
    process_new_signal(input_path)