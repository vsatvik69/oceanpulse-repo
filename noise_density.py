import librosa
import numpy as np
import matplotlib.pyplot as plt
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


FRAME_SIZE = 512
HOP_SIZE = 256
SAMPLE_RATE = 22050 # Standard sample rate for consistent analysis

def plot_noise_density(audio: np.ndarray, sr: int):
    
    try:
        # Calculate RMS energy per frame
        rms_energy = librosa.feature.rms(y=audio, frame_length=FRAME_SIZE, hop_length=HOP_SIZE)[0]
        times = librosa.times_like(rms_energy, sr=sr, hop_length=HOP_SIZE)
        
        
        plt.figure(figsize=(12, 4))
        plt.plot(times, rms_energy, label='RMS Energy Trend', color='darkred', linewidth=1.5)
        
        
        mean_rms = np.mean(rms_energy)
        plt.axhline(mean_rms, color='grey', linestyle='--', label=f'Average Noise Floor ({mean_rms:.3f})')
        
        
        spike_threshold = 3 * mean_rms
        plt.axhline(spike_threshold, color='red', linestyle=':', label='Spike Threshold (3x Mean)')
        
        spike_indices = np.where(rms_energy > spike_threshold)[0]
        
        if len(spike_indices) > 0:
            plt.scatter(times[spike_indices], rms_energy[spike_indices], 
                        color='red', marker='o', s=50, label='Potential Interference Spike')

        
        plt.title('Noise Density Plot (RMS Energy Trend)', fontsize=16)
        plt.xlabel('Time (s)')
        plt.ylabel('Noise Amplitude (RMS)')
        plt.legend()
        plt.grid(True, alpha=0.5)
        plt.show()
        plt.close()

    except Exception as e:
        logger.error(f"Error generating Noise Density Plot: {e}")


if __name__ == "__main__":
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = input("Enter path to audio signal for Noise Density analysis: ")

    file_path_obj = Path(file_path)

    if not file_path_obj.exists():
        print(f"ERROR: File not found at path: {file_path}")
        sys.exit(1)
        
    try:
        
        audio, sr = librosa.load(file_path_obj, sr=SAMPLE_RATE)
        print(f"INFO: Successfully loaded {file_path_obj.name} (SR: {sr} Hz). Generating plot...")
        
        
        plot_noise_density(audio, sr)
        
    except Exception as e:
        print(f"FATAL ERROR during analysis: {e}")  