import hashlib
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DATASET_FILES = {
    "ETTh1": ["ETTh1.csv"],
    "ETTh2": ["ETTh2.csv"],
    "ETTm1": ["ETTm1.csv"],
    "ETTm2": ["ETTm2.csv"],
    "Exchange": ["exchange_rate.csv", "Exchange.csv"],
    "Weather": ["weather.csv", "Weather.csv"],
    "Traffic": ["traffic.csv", "Traffic.csv"],
    "Solar-Energy": ["solar_AL.csv", "solar_AL.txt", "solar-energy.csv"],
    "PEMS08": ["PEMS08.npz", "pems08.npz", "PEMS08.csv"],
    "Electricity": ["electricity.csv", "Electricity.csv"],
    "Flight": ["Flight.csv", "flight.csv"],
}

HORIZONS = {
    "default": [96, 192, 336, 720],
    "PEMS08": [12, 24, 48, 96],
}

BATCH_SIZES = {
    "ETTh1": 32, "ETTh2": 32, "ETTm1": 32, "ETTm2": 32,
    "Exchange": 32, "Weather": 16, "Traffic": 8,
    "Solar-Energy": 16, "PEMS08": 8, "Electricity": 8, "Flight": 32,
}


@dataclass
class DataBundle:
    dataset: str
    normalized: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    corr_diff: np.ndarray
    corr_level: np.ndarray
    splits: Dict[str, Tuple[int, int, int, int]]
    audit: Dict
    source_path: str
    cache_key: str


class ForecastWindowDataset(Dataset):
    """Window dataset. Each target interval is fully contained in its split."""
    def __init__(self, values, input_len, pred_len, target_start, target_end):
        self.values = values
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.target_start = int(target_start)
        self.target_end = int(target_end)
        self.start_min = self.target_start - self.input_len
        self.start_max = self.target_end - self.input_len - self.pred_len
        if self.start_max < self.start_min:
            self.starts = []
        else:
            self.starts = list(range(self.start_min, self.start_max + 1))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        x = self.values[start:start + self.input_len]
        y = self.values[start + self.input_len:start + self.input_len + self.pred_len]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def _find_file(data_root, dataset):
    if not os.path.isdir(data_root):
        raise FileNotFoundError("数据目录不存在: {}".format(data_root))
    candidates = DATASET_FILES[dataset]
    for root, _, files in os.walk(data_root):
        lower = {f.lower(): os.path.join(root, f) for f in files}
        for name in candidates:
            if name.lower() in lower:
                return lower[name.lower()]
    raise FileNotFoundError(
        "找不到数据集 {}。请将以下任一文件放入 {}: {}".format(
            dataset, data_root, ", ".join(candidates)
        )
    )


def _file_hash(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _load_csv(path, dataset, pems_channel=0, weather_deduplicate=True):
    audit = {"dataset": dataset, "source": os.path.basename(path)}
    if dataset == "Solar-Energy":
        # solar_AL.csv is headerless. Treating the first observation as a header
        # silently drops one complete time step.
        frame = pd.read_csv(path, header=None)
        values = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        audit["headerless_csv"] = True
        audit["date_column"] = False
    else:
        frame = pd.read_csv(path)
        date_col = None
        for col in frame.columns:
            if str(col).strip().lower() in ("date", "datetime", "timestamp", "time"):
                date_col = col
                break
        if date_col is not None:
            dates = pd.to_datetime(frame[date_col], errors="coerce")
            audit["date_column"] = str(date_col)
            audit["bad_timestamps"] = int(dates.isna().sum())
            if dates.notna().all():
                dup_mask = dates.duplicated(keep="first")
                duplicate_count = int(dup_mask.sum())
                audit["duplicate_timestamps"] = duplicate_count
                if duplicate_count and dataset == "Weather" and weather_deduplicate:
                    # Only discard duplicate timestamps when duplicate rows are
                    # exact copies. Conflicting observations are not silently lost.
                    duplicated_dates = dates[dup_mask].unique()
                    for ts in duplicated_dates:
                        group = frame.loc[dates == ts].drop(columns=[date_col])
                        if len(group.drop_duplicates()) > 1:
                            raise ValueError(
                                "Weather 存在相同时间戳但数值不同的记录: {}。请先明确去重规则。".format(ts)
                            )
                    frame = frame.loc[~dup_mask].reset_index(drop=True)
                    dates = dates.loc[~dup_mask].reset_index(drop=True)
                    audit["weather_duplicates_removed"] = duplicate_count
                delta = dates.diff().dropna()
                if len(delta):
                    expected = {
                        "ETTh1": pd.Timedelta(hours=1), "ETTh2": pd.Timedelta(hours=1),
                        "ETTm1": pd.Timedelta(minutes=15), "ETTm2": pd.Timedelta(minutes=15),
                        "Weather": pd.Timedelta(minutes=10), "Traffic": pd.Timedelta(hours=1),
                        "Electricity": pd.Timedelta(hours=1), "Flight": pd.Timedelta(hours=1), "Exchange": pd.Timedelta(days=1),
                    }.get(dataset)
                    if expected is not None:
                        irregular = delta[delta != expected]
                        audit["expected_interval"] = str(expected)
                        audit["irregular_intervals"] = int(len(irregular))
                        audit["irregular_interval_examples"] = [str(v) for v in irregular.iloc[:5].tolist()]
            numeric = frame.drop(columns=[date_col]).apply(pd.to_numeric, errors="coerce")
        else:
            numeric = frame.apply(pd.to_numeric, errors="coerce")
            audit["date_column"] = False
        values = numeric.to_numpy(dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("{} 数据必须为二维 [时间步, 变量]，当前形状 {}".format(dataset, values.shape))
    if dataset == "Weather":
        # The supplied Weather CSV uses -9999 as a missing-value sentinel in
        # three variables. Keep NaNs until the split is known, then apply a
        # causal forward-fill using training-only fallback medians.
        sentinel_count = int(np.sum(values == -9999.0))
        values[values == -9999.0] = np.nan
        audit["missing_sentinel_-9999"] = sentinel_count
    if not np.isfinite(values).all() and dataset != "Weather":
        bad = int((~np.isfinite(values)).sum())
        raise ValueError("{} 包含 {} 个 NaN/Inf。为避免静默改变数据，本程序不会自动插值。".format(dataset, bad))
    audit["rows"] = int(values.shape[0])
    audit["variables"] = int(values.shape[1])
    audit["missing_or_inf_before_imputation"] = int((~np.isfinite(values)).sum())
    audit["zero_fraction"] = float(np.mean(values == 0))
    audit["value_min"] = float(np.min(values))
    audit["value_max"] = float(np.max(values))
    return values.astype(np.float32), audit


def _load_pems(path, channel=0):
    audit = {"dataset": "PEMS08", "source": os.path.basename(path)}
    if path.lower().endswith(".npz"):
        archive = np.load(path, allow_pickle=False)
        if "data" in archive.files:
            raw = archive["data"]
        else:
            raw = archive[archive.files[0]]
        audit["npz_keys"] = list(archive.files)
        audit["raw_shape"] = list(raw.shape)
        if raw.ndim == 3:
            if channel < 0 or channel >= raw.shape[-1]:
                raise ValueError("PEMS08 channel={} 超出范围，数据通道数为 {}".format(channel, raw.shape[-1]))
            values = raw[:, :, channel]
            audit["selected_channel"] = int(channel)
        elif raw.ndim == 2:
            values = raw
            audit["selected_channel"] = None
        else:
            raise ValueError("PEMS08 NPZ 需要二维或三维数组，实际为 {}".format(raw.shape))
    else:
        frame = pd.read_csv(path)
        values = frame.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        audit["raw_shape"] = list(values.shape)
        audit["selected_channel"] = None
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("PEMS08 处理后的数据异常，形状 {}".format(values.shape))
    audit["rows"] = int(values.shape[0])
    audit["variables"] = int(values.shape[1])
    audit["missing_or_inf"] = int((~np.isfinite(values)).sum())
    audit["zero_fraction"] = float(np.mean(values == 0))
    audit["value_min"] = float(np.min(values))
    audit["value_max"] = float(np.max(values))
    return values.astype(np.float32), audit


def _split_boundaries(dataset, total_length):
    """Return raw target ranges (train, validation, test) in chronological order."""
    if dataset in ("ETTh1", "ETTh2"):
        train_len, val_len, test_len = 8640, 2880, 2880
        if total_length < train_len + val_len + test_len:
            raise ValueError("{} 长度 {} 小于 ETT 官方划分所需长度 {}".format(dataset, total_length, train_len + val_len + test_len))
        train_end = train_len
        val_end = train_len + val_len
        test_start = total_length - test_len
        return {"train": (0, 0, 0, train_end), "val": (train_end - 1, train_end, train_end, val_end),
                "test": (test_start - 1, test_start, test_start, total_length)}, {
                    "train_end": train_end, "val_end": val_end, "test_start": test_start,
                    "protocol": "ETT official 12/4/4 month split; final 4 months used as test"}
    if dataset in ("ETTm1", "ETTm2"):
        train_len, val_len, test_len = 34560, 11520, 11520
        if total_length < train_len + val_len + test_len:
            raise ValueError("{} 长度 {} 小于 ETTm 官方划分所需长度 {}".format(dataset, total_length, train_len + val_len + test_len))
        train_end = train_len
        val_end = train_len + val_len
        test_start = total_length - test_len
        return {"train": (0, 0, 0, train_end), "val": (train_end - 1, train_end, train_end, val_end),
                "test": (test_start - 1, test_start, test_start, total_length)}, {
                    "train_end": train_end, "val_end": val_end, "test_start": test_start,
                    "protocol": "ETTm official 12/4/4 month split; final 4 months used as test"}
    if dataset == "PEMS08":
        train_end = int(total_length * 0.6)
        val_end = int(total_length * 0.8)
        protocol = "chronological 60/20/20 split"
    else:
        train_end = int(total_length * 0.7)
        val_end = int(total_length * 0.8)
        protocol = "chronological 70/10/20 split"
    return {"train": (0, 0, 0, train_end),
            "val": (train_end - 1, train_end, train_end, val_end),
            "test": (val_end - 1, val_end, val_end, total_length)}, {
                "train_end": train_end, "val_end": val_end, "test_start": val_end,
                "protocol": protocol}


def _compute_correlation(values):
    values = values.astype(np.float64)
    values = values - np.mean(values, axis=0, keepdims=True)
    # Matrix multiplication is substantially faster than a Python pairwise loop,
    # including for the 862-variable Traffic dataset.
    gram = np.matmul(values.T, values)
    norm = np.sqrt(np.maximum(np.diag(gram), 1e-12))
    corr = gram / np.outer(norm, norm)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(corr, 0.0)
    return corr


def _compute_diff_correlation(train_values):
    return _compute_correlation(np.diff(train_values.astype(np.float64), axis=0))


def build_sparse_graph(corr, neighbors, threshold):
    n = int(corr.shape[0])
    k = max(1, min(int(neighbors), max(1, n - 1)))
    indices = np.zeros((n, k), dtype=np.int64)
    mask = np.zeros((n, k), dtype=np.bool_)
    values = np.zeros((n, k), dtype=np.float32)
    abs_corr = np.abs(corr)
    for i in range(n):
        row = abs_corr[i].copy()
        row[i] = -1.0
        candidates = np.where(row > float(threshold))[0]
        if len(candidates) == 0:
            continue
        order = candidates[np.argsort(row[candidates])[::-1]][:k]
        count = len(order)
        indices[i, :count] = order
        mask[i, :count] = True
        values[i, :count] = corr[i, order]
    return indices, mask, values


def load_data_bundle(dataset, data_root, cache_dir, pems_channel=0, weather_deduplicate=True):
    source_path = _find_file(data_root, dataset)
    key = _file_hash(source_path)
    os.makedirs(cache_dir, exist_ok=True)
    prefix = os.path.join(cache_dir, "micsnpv2_{}_{}".format(dataset.replace("-", "_"), key))
    series_cache = prefix + "_normalized.npy"
    mean_cache = prefix + "_mean.npy"
    std_cache = prefix + "_std.npy"
    corr_cache = prefix + "_diff_pearson.npy"
    level_corr_cache = prefix + "_level_pearson.npy"

    if dataset == "PEMS08":
        raw, audit = _load_pems(source_path, pems_channel)
    else:
        raw, audit = _load_csv(source_path, dataset, pems_channel, weather_deduplicate)

    splits, split_info = _split_boundaries(dataset, len(raw))
    train_end = split_info["train_end"]
    if dataset == "Weather" and not np.isfinite(raw).all():
        train_median = np.nanmedian(raw[:train_end].astype(np.float64), axis=0)
        train_median = np.nan_to_num(train_median, nan=0.0, posinf=0.0, neginf=0.0)
        cleaned = pd.DataFrame(raw).ffill().to_numpy(dtype=np.float64)
        for col in range(cleaned.shape[1]):
            missing = ~np.isfinite(cleaned[:, col])
            if missing.any():
                cleaned[missing, col] = train_median[col]
        raw = cleaned.astype(np.float32)
        audit["weather_imputation"] = "causal forward-fill; leading gaps use training-segment median"
        audit["missing_or_inf_after_imputation"] = int((~np.isfinite(raw)).sum())
        audit["value_min_after_cleaning"] = float(np.min(raw))
        audit["value_max_after_cleaning"] = float(np.max(raw))
        audit["zero_fraction_after_cleaning"] = float(np.mean(raw == 0))
        audit["value_min"] = float(np.min(raw))
        audit["value_max"] = float(np.max(raw))
        audit["zero_fraction"] = float(np.mean(raw == 0))
    if os.path.exists(series_cache) and os.path.exists(mean_cache) and os.path.exists(std_cache):
        normalized = np.load(series_cache, mmap_mode=None)
        mean = np.load(mean_cache)
        std = np.load(std_cache)
    else:
        train = raw[:train_end].astype(np.float64)
        mean = train.mean(axis=0).astype(np.float32)
        std = train.std(axis=0).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        normalized = ((raw - mean) / std).astype(np.float32)
        np.save(series_cache, normalized)
        np.save(mean_cache, mean)
        np.save(std_cache, std)
    if os.path.exists(corr_cache):
        corr_diff = np.load(corr_cache)
    else:
        corr_diff = _compute_diff_correlation(raw[:train_end])
        np.save(corr_cache, corr_diff)
    if os.path.exists(level_corr_cache):
        corr_level = np.load(level_corr_cache)
    else:
        corr_level = _compute_correlation(raw[:train_end])
        np.save(level_corr_cache, corr_level)

    audit.update(split_info)
    audit["normalized_cache"] = os.path.basename(series_cache)
    audit["pearson_source"] = "level and first-difference Pearson correlations computed on training segment only"
    audit["variables"] = int(raw.shape[1])
    audit["rows_after_cleaning"] = int(raw.shape[0])
    audit["train_rows"] = int(train_end)
    audit["val_rows"] = int(splits["val"][3] - splits["val"][2])
    audit["test_rows"] = int(splits["test"][3] - splits["test"][2])
    return DataBundle(dataset, normalized, mean, std, corr_diff, corr_level, splits, audit, source_path, key)


def make_datasets(bundle, input_len, pred_len):
    train_range = bundle.splits["train"]
    val_range = bundle.splits["val"]
    test_range = bundle.splits["test"]
    train_ds = ForecastWindowDataset(bundle.normalized, input_len, pred_len, input_len, train_range[3])
    val_ds = ForecastWindowDataset(bundle.normalized, input_len, pred_len, val_range[2], val_range[3])
    test_ds = ForecastWindowDataset(bundle.normalized, input_len, pred_len, test_range[2], test_range[3])
    if min(len(train_ds), len(val_ds), len(test_ds)) <= 0:
        raise ValueError("{} horizon={} 产生空数据集。input_len={}，请检查数据长度或预测长度。".format(
            bundle.dataset, pred_len, input_len))
    return train_ds, val_ds, test_ds


def make_graph(bundle, neighbors, threshold, source="level"):
    if source == "level":
        matrix = bundle.corr_level
    elif source == "diff":
        matrix = bundle.corr_diff
    else:
        raise ValueError("correlation source must be 'level' or 'diff'")
    return build_sparse_graph(matrix, neighbors, threshold)


def dataset_horizons(dataset):
    return HORIZONS["PEMS08"] if dataset == "PEMS08" else HORIZONS["default"]


def dataset_batch_size(dataset):
    return BATCH_SIZES.get(dataset, 32)
