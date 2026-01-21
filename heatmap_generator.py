import librosa
import numpy as np
from tqdm import tqdm
from typing import Callable, Tuple
import logging

logger = logging.getLogger(__name__)

N_FFT = 2048
HOP_LENGTH = 512
SR = 22050

def generate_anomaly_heatmap(
    audio: np.ndarray,
    model: object,
    scaler: object,
    feature_extractor: Callable,
    target_class_id: int = 1,
    perturbation_level: float = 0.05,
    window_frames: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    
    stft_result = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude_spectrogram = np.abs(stft_result)
    
    n_freq_bins, n_time_frames = magnitude_spectrogram.shape
    
    heatmap = np.zeros(magnitude_spectrogram.shape)
    
    baseline_features = feature_extractor(audio, sr=SR)
    scaled_baseline = scaler.transform(baseline_features.reshape(1, -1))
    
    baseline_prob = model.predict_proba(scaled_baseline)[0][target_class_id]

    logger.info(f"Baseline P(Target Class {target_class_id}): {baseline_prob:.4f}")
    
    for t in tqdm(range(0, n_time_frames - window_frames + 1), desc="Generating Heatmap"):
        t_start = t
        t_end = t + window_frames
        
        temp_stft = stft_result.copy()
        temp_stft[:, t_start:t_end] *= (1.0 - perturbation_level)
        
        temp_audio = librosa.istft(temp_stft, hop_length=HOP_LENGTH)
        
        perturbed_features = feature_extractor(temp_audio, sr=SR)
        scaled_perturbed = scaler.transform(perturbed_features.reshape(1, -1))
        
        perturbed_prob = model.predict_proba(scaled_perturbed)[0][target_class_id]
        
        contribution = baseline_prob - perturbed_prob
        
        heatmap[:, t_start:t_end] += contribution
        
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    return magnitude_spectrogram, heatmap