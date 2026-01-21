


from modules.preprocessing import prepare_dataset
from modules.detection import train_model
import logging

# Configure basic logging for the entire training process
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_training_pipeline():
    # 1. Prepare Dataset: Now returns X_train, X_val, X_test, y_train, y_val, y_test
    try:
        logging.info("Starting data preparation and feature engineering...")
        X_train, X_val, X_test, y_train, y_val, y_test = prepare_dataset("data")
    except ValueError as e:
        logging.error(f"FATAL: {e}")
        return

    # 2. Train Model: We will now pass the validation set for an early check, 
    # but the model will still be trained only on the *training* set.
    logging.info("Starting model training and evaluation...")
    
    # We pass the VALIDATION set for evaluation during training, 
    # and keep the TEST set untouched for final reporting later.
    clf = train_model(X_train, y_train, X_val, y_val) 
    
    logging.info("--- Pipeline Complete ---")
    logging.info(f"Model trained and saved as 'models/oceanpulse_model.pkl'")
    logging.info(f"Scaler saved as 'models/scaler.pkl'")
    
if __name__ == '__main__':
    run_training_pipeline()