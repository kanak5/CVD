from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "heart.csv"
OUT_DIR = ROOT / "outputs"
MODEL_NAME = "model.joblib"

TARGET = "HeartDisease"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER = 25                 # random-search iterations per model
TARGET_RECALL = 0.90        # screening goal: catch at least 90% of disease cases

NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
FEATURES = NUMERIC + CATEGORICAL

# A value of 0 in these columns is physiologically impossible -> treat as missing
ZERO_AS_MISSING = ["Cholesterol", "RestingBP"]
