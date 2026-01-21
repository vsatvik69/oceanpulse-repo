import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import logging

logger = logging.getLogger(__name__)

def plot_anomaly_heatmap(
    magnitude_spectrogram: np.ndarray, 
    heatmap_array: np.ndarray, 
    sr: int, 
    hop_length: int,
    target_class_name: str
):
    
    
    try:
        
        ref_db = np.max(librosa.amplitude_to_db(magnitude_spectrogram, ref=1.0))

        fig, ax = plt.subplots(figsize=(12, 6))
        
        
        img = librosa.display.specshow(
            librosa.amplitude_to_db(magnitude_spectrogram, ref=1.0, top_db=ref_db),
            sr=sr,
            hop_length=hop_length,
            y_axis='log',
            x_axis='time',
            ax=ax,
            cmap='viridis'
        )
        
        
        librosa.display.specshow(
            heatmap_array,
            sr=sr,
            hop_length=hop_length,
            y_axis='log',
            x_axis='time',
            ax=ax,
            cmap='Reds',
            alpha=0.7 
        )
        
       
        ax.set_title(f'Anomaly Heatmap: Regions Contributing to "{target_class_name}" Prediction', fontsize=14)
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        
        plt.tight_layout()
        plt.show()

    except Exception as e:
        logger.error(f"Error generating heatmap visualization: {e}")


FRAME_SIZE = 512
HOP_SIZE = 256 
