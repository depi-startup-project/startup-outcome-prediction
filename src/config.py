from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
RANDOM_STATE = 42