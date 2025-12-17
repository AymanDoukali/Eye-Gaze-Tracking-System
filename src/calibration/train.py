from calibration.models import build_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_error
import numpy as np


def train_and_evaluate(X, Y, model_type="ridge"):
    """
    Train gaze regression model and evaluate error.

    Returns:
        trained model, mean error in pixels
    """
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    model = build_model(model_type)
    model.fit(X_train, Y_train)

    preds = model.predict(X_test)
    error = np.linalg.norm(preds - Y_test, axis=1).mean()

    return model, error
