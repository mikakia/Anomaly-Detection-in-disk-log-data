from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1] # src/config.py -> project root
DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PARQUET_DATA_DIR = DATA_DIR / "processed" / "data_Q4_2025.parquet"
MODELS_DIR = PROJ_ROOT / "models"

def load_config(path=None):
    pass
