import argparse
import json
import os
import yaml
import pandas as pd

from utils.data import load_data_bundle, make_datasets, make_graph, dataset_horizons, DATASET_FILES
from utils.engine import train_one_run
from utils.metrics import summarize_runs
from utils.seed import set_seed


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(root, path):
    return path if os.path.isabs(path) else os.path.join(root, path)


def upsert_csv(path, row, key_columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_row = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        # Replace only the exact experiment identity. The former implementation
        # filtered each key independently and accidentally deleted unrelated runs.
        if all(key in old.columns for key in key_columns):
            keep = pd.Series(True, index=old.index)
            for key in key_columns:
                keep &= old[key].astype(str) == str(row.get(key))
            old = old.loc[~keep]
        new_row = pd.concat([old, new_row], ignore_index=True)
    new_row.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="MICSNP-v2 multi-horizon forecasting")
    parser.add_argument("--dataset", required=True, help="ETTh1/ETTh2/ETTm1/ETTm2/Exchange/Weather/Traffic/Solar-Energy/PEMS08/Electricity/all")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--overwrite", action="store_true", help="清除该数据集旧的 runs.csv/summary 后重新汇总")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    config = load_config(resolve_path(root, args.config))
    if args.device:
        config["project"]["device"] = args.device
    data_root = resolve_path(root, args.data_root or config["data"]["root"])
    cache_dir = resolve_path(root, config["data"]["cache_dir"])
    datasets = list(DATASET_FILES.keys()) if args.dataset.lower() == "all" else [args.dataset]
    for dataset in datasets:
        if dataset not in DATASET_FILES:
            raise ValueError("未知数据集 {}，可选：{}".format(dataset, list(DATASET_FILES.keys())))
        print("\n========== 主实验：{} ==========".format(dataset))
        bundle = load_data_bundle(dataset, data_root, cache_dir,
                                  pems_channel=int(config["data"].get("pems_channel", 0)),
                                  weather_deduplicate=bool(config["data"].get("weather_deduplicate", True)))
        result_dir = resolve_path(root, config["paths"]["results"])
        dataset_dir = os.path.join(result_dir, dataset)
        os.makedirs(dataset_dir, exist_ok=True)
        if args.overwrite:
            for filename in ("runs.csv", "summary.csv", "summary.log"):
                target = os.path.join(dataset_dir, filename)
                if os.path.exists(target):
                    os.remove(target)
        with open(os.path.join(dataset_dir, "data_audit.json"), "w", encoding="utf-8") as f:
            json.dump(bundle.audit, f, ensure_ascii=False, indent=2, default=str)
        horizon_cfg = config["experiments"].get("main_horizons", {})
        horizons = args.horizons or horizon_cfg.get(dataset, horizon_cfg.get("default", dataset_horizons(dataset)))
        repeats = int(args.repeats or config["training"]["main_repeats"])
        graph = make_graph(bundle, config["model"]["neighbors"], config["model"]["pearson_threshold"], source="level")
        for horizon in horizons:
            train_ds, val_ds, test_ds = make_datasets(bundle, config["data"]["input_len"], horizon)
            print("{} | H={} | windows train/val/test={}/{}/{}".format(
                dataset, horizon, len(train_ds), len(val_ds), len(test_ds)))
            for repeat in range(repeats):
                seed = int(config["project"]["seed"]) + repeat
                set_seed(seed)
                run_dir = os.path.join(dataset_dir, "logs", "h{}".format(horizon), "seed{}".format(seed))
                checkpoint_path = os.path.join(resolve_path(root, config["paths"]["models"]),
                                                "main", dataset, "h{}".format(horizon), "seed{}.pt".format(seed))
                image_dir = os.path.join(resolve_path(root, config["paths"]["image"]),
                                          dataset, "h{}".format(horizon), "seed{}".format(seed))
                record = train_one_run(
                    bundle, train_ds, val_ds, test_ds, graph, config, horizon,
                    "main", "MICSNP-v2", seed, run_dir, checkpoint_path, image_dir,
                    ablation={}, batch_size=args.batch_size or config["training"].get("batch_sizes", {}).get(
                        dataset, config["training"].get("batch_size_default", 32)),
                    epochs_override=args.epochs, amp_override=args.amp)
                upsert_csv(os.path.join(dataset_dir, "runs.csv"), record, ["dataset", "horizon", "seed"])

        runs_path = os.path.join(dataset_dir, "runs.csv")
        if os.path.exists(runs_path):
            runs = pd.read_csv(runs_path)
            summary = summarize_runs(runs.to_dict("records"), ["dataset", "horizon"],
                                     ["MSE", "MAE", "RMSE", "MSE_raw", "MAE_raw", "RMSE_raw", "sMAPE", "sMAPE_raw", "WAPE_raw"])
            summary.to_csv(os.path.join(dataset_dir, "summary.csv"), index=False, encoding="utf-8-sig")
            with open(os.path.join(dataset_dir, "summary.log"), "w", encoding="utf-8") as f:
                f.write("MICSNP-v2 mean / sample variance / standard deviation across seeds\n")
                f.write(summary.to_string(index=False))
                f.write("\n")
            print("\n主实验汇总：")
            print(summary.to_string(index=False))
    print("\n主实验完成。")


if __name__ == "__main__":
    main()
