from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1] # src/config.py -> project root
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJ_ROOT / "models"

def load_config(path=None):
    pass
