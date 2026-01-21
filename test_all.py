from utils.audio_loader import load_dataset, load_audio_file
from utils.feature_utils import extract_features
from modules.preprocessing import prepare_dataset
from modules.detection import train_model, load_model, predict
from modules.scoring import signal_integrity_score
from modules.forecasting import forecast_degradation
from modules.heatmap import generate_heatmap
import os

# Test file (replace with a real FLAC from your dataset)
test_file = "data/genuine/sample1.flac"
audio, sr = load_audio_file(test_file)
print(f"Audio loaded: shape={audio.shape}, sr={sr}")

# Extract features
features = extract_features(audio, sr)
print(f"Feature vector shape: {features.shape}")

# Prepare dataset
X, y = prepare_dataset("data")
print(f"Dataset X shape: {X.shape}, y shape: {y.shape}")

# Train or load model
model_path = "models/oceanpulse_model.pkl"
if not os.path.exists(model_path):
    print("Training model...")
    model = train_model(X, y, save_path=model_path)
else:
    print("Loading existing model...")
    model = load_model(model_path)

# Predict test file
prediction = predict(model, features)
print(f"Prediction: {prediction}")

# Compute integrity score
score = signal_integrity_score(audio)
print(f"Integrity Score: {score:.2f}/100")

# Forecast next score
forecast = forecast_degradation([score-5, score])
print(f"Forecasted Score: {forecast:.2f}/100")

# Heatmap
generate_heatmap(features, title=f"{prediction} Heatmap Test")
