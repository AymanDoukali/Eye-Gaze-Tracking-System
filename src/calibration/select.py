from evaluate import cross_validate_model

def select_best_model(dataset):
    """
    Evaluate different models and select the best one.
    Arguments:
        dataset: CalibrationDataset instance
    Returns:
        List of results sorted by error
    """
    results = []

    for mode in ["left_eye", "right_eye", "both_eyes"]:
        X, Y = dataset.as_arrays(mode)

        for model_type in ["linear", "ridge", "mlp"]:
            error = cross_validate_model(X, Y, model_type)
            results.append({
                "mode": mode,
                "model": model_type,
                "error_px": error
            })

    return sorted(results, key=lambda r: r["error_px"])
