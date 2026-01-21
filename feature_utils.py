

import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)


N_FFT = 2048
HOP_LENGTH = 512

def extract_features(audio: np.ndarray, sr: int = 22050, n_mfcc: int = 40):
    
    if audio is None or len(audio) == 0:
        logger.warning("Received empty audio array for feature extraction.")
        return np.array([])
        
    all_features = []

    # 1. MFCCs 
    try:
        
        mfccs = librosa.feature.mfcc(
            y=audio, 
            sr=sr, 
            n_mfcc=n_mfcc, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH
        )
        
        
        mfccs_delta = librosa.feature.delta(mfccs)
        mfccs_delta2 = librosa.feature.delta(mfccs, order=2)

        
        mfccs_all = np.concatenate((mfccs, mfccs_delta, mfccs_delta2), axis=0)

        
        all_features.extend(np.mean(mfccs_all, axis=1)) 
        all_features.extend(np.std(mfccs_all, axis=1)) 

    except Exception as e:
        logger.error(f"MFCC feature extraction failed: {e}")
        
        zero_features = n_mfcc * 3 * 2
        all_features.extend(np.zeros(zero_features))


    
    
    spec_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rmse = librosa.feature.rms(y=audio, frame_length=N_FFT, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=N_FFT, hop_length=HOP_LENGTH)
    
    
    other_features = np.concatenate((spec_centroid, rmse, zcr), axis=0)

    
    all_features.extend(np.mean(other_features, axis=1))
    all_features.extend(np.std(other_features, axis=1))

    return np.array(all_features)
