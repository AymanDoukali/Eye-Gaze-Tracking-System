from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_model(model_type: str):
    """
    Factory function for gaze regression models.

    Args:
        model_type: 'linear', 'ridge', or 'mlp'

    Returns:
        sklearn Pipeline
    """
    if model_type == "linear":
        model = LinearRegression()

    elif model_type == "ridge":
        model = Ridge(alpha=1.0)

    elif model_type == "mlp":
        model = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            max_iter=1000,
            random_state=42
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", model)
    ])
