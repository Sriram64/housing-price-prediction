from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"

TARGET = "SalePrice"
ID = "Id"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT_NAME = "xgboost_optuna_housing"