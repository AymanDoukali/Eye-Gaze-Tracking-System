import numpy as np
from sklearn.model_selection import KFold
from calibration.models import build_model


def cross_validate_model(X, Y, model_type, k=5):
    """
    Performs k-fold cross-validation.

    Returns:
        mean pixel error
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    errors = []

    for train_idx, test_idx in kf.split(X):
        model = build_model(model_type)
        model.fit(X[train_idx], Y[train_idx])

        preds = model.predict(X[test_idx])
        error = np.linalg.norm(preds - Y[test_idx], axis=1).mean()
        errors.append(error)

    return float(np.mean(errors))
