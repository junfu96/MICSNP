import numpy as np


def regression_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    diff = pred - true
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    return {"MSE": mse, "MAE": mae, "RMSE": float(np.sqrt(mse))}


def summarize_runs(rows, group_keys, metric_keys):
    """Mean, sample variance and standard deviation across independent seeds."""
    import pandas as pd
    frame = pd.DataFrame(rows)
    records = []
    for key, group in frame.groupby(group_keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        record = dict(zip(group_keys, key))
        record["n_runs"] = int(len(group))
        for metric in metric_keys:
            values = group[metric].astype(float).values
            record[metric + "_mean"] = float(np.mean(values))
            record[metric + "_var"] = float(np.var(values, ddof=1)) if len(values) > 1 else 0.0
            record[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        for field in ["best_epoch", "epochs_trained", "train_seconds", "params", "FLOPs_est"]:
            if field in group.columns:
                record[field + "_mean"] = float(group[field].astype(float).mean())
                record[field + "_std"] = float(group[field].astype(float).std(ddof=1)) if len(group) > 1 else 0.0
        records.append(record)
    return pd.DataFrame(records)
