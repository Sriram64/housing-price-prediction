import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

def eval(model, X, y):
    predictions = model.predict(X)

    metrics = {
        "rmse": np.sqrt(mean_squared_error(y, predictions)),
        "mae": mean_absolute_error(y, predictions),
        "r2": r2_score(y, predictions)
    }

    return metrics
