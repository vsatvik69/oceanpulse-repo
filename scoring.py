import librosa
import numpy as np
import logging
import matplotlib.pyplot as plt 
import matplotlib 

logger = logging.getLogger(__name__)

# Normalization Constants 
MAX_RMS = 1.0                     
MAX_SPECTRAL_CENTROID = 11025.0   
WEIGHT_RMS = 40
WEIGHT_ZCR = 30
WEIGHT_CENTROID = 30

def signal_integrity_score(audio: np.ndarray, sr: int = 22050) -> float:
    
    if audio is None or len(audio) == 0:
        logger.warning("Cannot score empty audio signal.")
        return 0.0
        
    rmse = np.mean(librosa.feature.rms(y=audio))
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    
    norm_rmse = np.clip(rmse / MAX_RMS, 0, 1)
    norm_zcr_inverted = 1.0 - zcr
    norm_centroid = np.clip(spec_centroid / MAX_SPECTRAL_CENTROID, 0, 1)

    score = (norm_rmse * WEIGHT_RMS) + \
            (norm_zcr_inverted * WEIGHT_ZCR) + \
            (norm_centroid * WEIGHT_CENTROID)
    
    return float(np.clip(score, 0.0, 100.0))


def plot_integrity_gauge(score: float): 
    
    max_score = 100
    zone_limits = [0, 40, 70, 100]
    zone_colors = ['red', 'yellow', 'green']
    
    # Calculate the angle for the pointer (using a 220 degree sweep)
    angle = 180 - (score / max_score) * 220 
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})
    
    for i in range(len(zone_colors)):
        start_angle = zone_limits[i] / max_score * 220 - 40
        end_angle = zone_limits[i+1] / max_score * 220 - 40
        
        ax.bar(
            x=np.radians(180 - (start_angle + end_angle) / 2),
            height=1.0, 
            width=np.radians(end_angle - start_angle),
            bottom=0.5, 
            color=zone_colors[i], 
            edgecolor='black',
            linewidth=1.5,
            alpha=0.8
        )

    ax.plot(
        [np.radians(angle), np.radians(angle)], 
        [0.5, 1.0], 
        color='black', 
        linewidth=4, 
        linestyle='-',
        zorder=5
    )

    ax.set_theta_zero_location("W") 
    ax.set_theta_direction(-1)      
    ax.set_rgrids([]) 
    ax.set_rlim(0, 1)
    
    ax.set_xticks(np.radians(np.linspace(180 - 40, 180 - 180, 5)))
    ax.set_xticklabels([f'{i}' for i in [0, 25, 50, 75, 100]], fontsize=10)
    ax.set_thetamin(-40)
    ax.set_thetamax(180)
    
    ax.text(0, 0.4, f'Score: {score:.2f}', 
            ha='center', va='center', fontsize=18, weight='bold')
    
    ax.set_title('Signal Integrity Health Check', va='bottom', fontsize=16)
    
    plt.show()
    plt.close()