

import joblib
from typing import Any
from pathlib import Path

def save_model(model: Any, path: str | Path):

    joblib.dump(model, str(path))

def load_model(path: str | Path) -> Any:
    
    return joblib.load(str(path))
