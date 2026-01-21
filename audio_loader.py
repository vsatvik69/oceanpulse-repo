
import librosa
import numpy as np
from pathlib import Path
import logging


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def load_audio_file(file_path: Path, sr: int = 22050):
    
    try:
        
        y, sr = librosa.load(str(file_path), sr=sr, mono=True) 
        
        
        max_abs = np.max(np.abs(y))
        if max_abs > 0:
            y = y / max_abs
        
        return y, sr
    except Exception as e:
        
        logger.error(f"Error loading {file_path}: {e}")
        return None, None

def load_dataset(data_folder: str):
    
    data_path = Path(data_folder)
    
    if not data_path.is_dir():
        logger.error(f"Data folder not found: {data_folder}")
        return [], []
        
    X = []  # List for audio signals
    y = []  # List for  labels
    
    
    labels = [('genuine', 0), ('spoofed', 1), ('corrupted', 2)]
    
    for label_name, label_id in labels:
        folder_path = data_path / label_name
        
        if not folder_path.is_dir():
            logger.warning(f"Label folder not found: {folder_path}. Skipping.")
            continue
            
        
        audio_files = sorted(list(folder_path.glob('**/*.wav')) + list(folder_path.glob('**/*.flac')))
        logger.info(f"Attempting to load {len(audio_files)} files from '{label_name}' folder...")

        for file_path in audio_files:
            audio, sr = load_audio_file(file_path)
            if audio is not None:
                X.append(audio)
                y.append(label_id)
                
    logger.info(f"Successfully loaded {len(X)} audio signals across all categories.")
    return X, y

if __name__ == '__main__':
    
    path_to_data = '../data' 
    print(f"--- TESTING {__file__} ---")
    
    