from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src import config

RS = config.RANDOM_STATE


def get_models():
    """name -> (estimator, hyperparameter search space). 'clf__' = pipeline step."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=3000),
            {
                "clf__C": loguniform(1e-2, 1e2),
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RS, n_jobs=-1),
            {
                "clf__n_estimators": randint(200, 600),
                "clf__max_depth": [None, 4, 6, 8, 12],
                "clf__min_samples_leaf": randint(1, 8),
                "clf__max_features": ["sqrt", "log2", 0.5],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RS),
            {
                "clf__n_estimators": randint(100, 400),
                "clf__learning_rate": loguniform(0.01, 0.3),
                "clf__max_depth": randint(2, 5),
                "clf__subsample": uniform(0.6, 0.4),
            },
        ),
        "SVM": (
            CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False, cv=3),
            {
                "clf__estimator__C": loguniform(0.1, 50),
                "clf__estimator__gamma": loguniform(1e-3, 1e-1),
            },
        ),
    }
