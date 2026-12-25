import argparse
import os
import yaml
import pandas as pd

from utils.data import load_data_bundle, make_datasets, make_graph, dataset_horizons, DATASET_FILES
from utils.engine import train_one_run
from utils.metrics import summarize_runs
from utils.seed import set_seed
from utils.visualization import (plot_metric_bars, plot_sensitivity,
                                 plot_structural_ablation_composite, plot_sensitivity_composite)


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


def structural_configs():
    return [
        ("Full", {}),
        ("w_o_interaction_comp", {"use_inter_comp": False}),
        ("w_o_self_comp", {"use_self_comp": False}),
        ("w_o_multivariate_interaction", {"use_interaction": False, "use_inter_comp": False}),
        ("static_Pearson", {"interaction_mode": "static_pearson", "correlation_source": "level"}),
        ("dynamic_DiffPearsonGraph", {"interaction_mode": "dynamic", "correlation_source": "diff"}),
        ("static_DiffPearson", {"interaction_mode": "static_pearson", "correlation_source": "diff"}),
        ("w_o_temporal_encoder", {"use_temporal_encoder": False}),
    ]


def sensitivity_configs(config):
    exp = config["experiments"]
    groups = [
        ("neurons", "neurons", exp["neurons"]),
        ("neighbors", "neighbors", exp["neighbors"]),
        ("heads", "heads", exp["heads"]),
        ("pearson_threshold", "pearson_threshold", exp["pearson_thresholds"]),
        ("learning_rate", "learning_rate", exp["learning_rates"]),
        ("compensation_strength", "compensation_strength", exp["compensation_strengths"]),
        ("allocation_prior", "allocation_prior", exp["allocation_priors"]),
    ]
    configs = []
    for group_name, param_name, values in groups:
        for value in values:
            configs.append((group_name, param_name, value))
    return configs


def main():
    parser = argparse.ArgumentParser(description="MICSNP-v2 structural ablation and parameter sensitivity")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--overwrite", action="store_true", help="清除该数据集旧的 all_runs.csv 和汇总文件")
    parser.add_argument("--only-structural", action="store_true")
    parser.add_argument("--only-sensitivity", action="store_true")
    parser.add_argument("--sensitivity-all-horizons", action="store_true")
    parser.add_argument("--limit-configs", type=int, default=None, help="仅用于流程测试，限制每类配置数量")
    args = parser.parse_args()
    if args.only_structural and args.only_sensitivity:
        parser.error("--only-structural 和 --only-sensitivity 不能同时使用")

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
        print("\n========== 消融实验：{} ==========".format(dataset))
        bundle = load_data_bundle(dataset, data_root, cache_dir,
                                  pems_channel=int(config["data"].get("pems_channel", 0)),
                                  weather_deduplicate=bool(config["data"].get("weather_deduplicate", True)))
        out_dir = os.path.join(resolve_path(root, config["paths"]["ablation"]), dataset)
        os.makedirs(out_dir, exist_ok=True)
        horizon_cfg = config["experiments"].get("main_horizons", {})
        horizons = args.horizons or horizon_cfg.get(dataset, horizon_cfg.get("default", dataset_horizons(dataset)))
        repeats = int(args.repeats or config["training"]["ablation_repeats"])
        all_runs_path = os.path.join(out_dir, "all_runs.csv")
        if args.overwrite:
            for filename in ("all_runs.csv", "structural_summary.csv", "sensitivity_summary.csv",
                            "structural_summary.log", "sensitivity_summary.log"):
                target = os.path.join(out_dir, filename)
                if os.path.exists(target):
                    os.remove(target)
        completed_rows = []

        def execute_one(horizon, variant, ablation, experiment_type,
                        parameter_group="", parameter_name="", parameter_value=""):
            neighbors = int(ablation.get("neighbors", config["model"]["neighbors"]))
            threshold = float(ablation.get("pearson_threshold", config["model"]["pearson_threshold"]))
            graph_source = ablation.get("correlation_source", "level")
            graph = make_graph(bundle, neighbors, threshold, source=graph_source)
            train_ds, val_ds, test_ds = make_datasets(bundle, config["data"]["input_len"], horizon)
            for repeat in range(repeats):
                seed = int(config["project"]["seed"]) + repeat
                set_seed(seed)
                run_dir = os.path.join(out_dir, "logs", experiment_type, variant,
                                       "h{}".format(horizon), "seed{}".format(seed))
                checkpoint_path = os.path.join(resolve_path(root, config["paths"]["models"]),
                                                "ablation", dataset, experiment_type, variant,
                                                "h{}".format(horizon), "seed{}.pt".format(seed))
                image_dir = os.path.join(resolve_path(root, config["paths"]["image"]),
                                          "ablation", dataset, experiment_type, variant,
                                          "h{}".format(horizon), "seed{}".format(seed))
                lr_override = ablation.get("learning_rate")
                record = train_one_run(
                    bundle, train_ds, val_ds, test_ds, graph, config, horizon,
                    experiment_type, variant, seed, run_dir, checkpoint_path, image_dir,
                    ablation=ablation, batch_size=args.batch_size or config["training"].get("batch_sizes", {}).get(
                        dataset, config["training"].get("batch_size_default", 32)),
                    epochs_override=args.epochs, learning_rate_override=lr_override,
                    amp_override=args.amp)
                record["parameter_group"] = parameter_group
                record["parameter_name"] = parameter_name
                record["parameter_value"] = str(parameter_value)
                upsert_csv(all_runs_path, record, ["dataset", "horizon", "seed", "experiment_type", "variant"])
                completed_rows.append(record)

        if not args.only_sensitivity:
            struct = structural_configs()
            if args.limit_configs:
                struct = struct[:args.limit_configs]
            for horizon in horizons:
                print("结构消融 H={}".format(horizon))
                for variant, ablation in struct:
                    execute_one(horizon, variant, ablation, "structural")

        if not args.only_structural:
            if args.horizons:
                sensitivity_horizons = args.horizons
            elif args.sensitivity_all_horizons or config["experiments"].get("sensitivity_all_horizons", False):
                sensitivity_horizons = horizons
            else:
                sensitivity_horizons = config["experiments"].get("sensitivity_horizons", [96])
            sens = sensitivity_configs(config)
            if args.limit_configs:
                sens = sens[:args.limit_configs]
            for horizon in sensitivity_horizons:
                print("参数敏感性 H={}".format(horizon))
                for group_name, param_name, value in sens:
                    ablation = {param_name: value}
                    variant = "{}={}".format(param_name, value).replace(".", "p")
                    execute_one(horizon, variant, ablation, "sensitivity",
                                group_name, param_name, value)

        if os.path.exists(all_runs_path):
            all_runs = pd.read_csv(all_runs_path)
            structural = all_runs[all_runs["experiment_type"] == "structural"]
            sensitivity = all_runs[all_runs["experiment_type"] == "sensitivity"]
            metrics = ["MSE", "MAE", "RMSE", "MSE_raw", "MAE_raw", "RMSE_raw", "sMAPE", "sMAPE_raw", "WAPE_raw"]
            if not structural.empty:
                summary = summarize_runs(structural.to_dict("records"),
                                         ["dataset", "horizon", "variant"], metrics)
                summary.to_csv(os.path.join(out_dir, "structural_summary.csv"), index=False, encoding="utf-8-sig")
                with open(os.path.join(out_dir, "structural_summary.log"), "w", encoding="utf-8") as f:
                    f.write(summary.to_string(index=False))
                    f.write("\n")
                for horizon in sorted(summary["horizon"].unique()):
                    part = summary[summary["horizon"] == horizon]
                    plot_metric_bars(os.path.join(resolve_path(root, config["paths"]["image"]),
                                                  "ablation", dataset, "structural_H{}.png".format(horizon)),
                                     part, "variant", "MSE_mean", "{} structural ablation | H={}".format(dataset, horizon))
                plot_structural_ablation_composite(
                    os.path.join(resolve_path(root, config["paths"]["image"]), "ablation", dataset,
                                 "fig5_structural_ablation_composite.png"),
                    summary, "{} | structural ablation overview".format(dataset))
            if not sensitivity.empty:
                summary = summarize_runs(sensitivity.to_dict("records"),
                                         ["dataset", "horizon", "parameter_group", "parameter_name", "parameter_value"], metrics)
                summary.to_csv(os.path.join(out_dir, "sensitivity_summary.csv"), index=False, encoding="utf-8-sig")
                with open(os.path.join(out_dir, "sensitivity_summary.log"), "w", encoding="utf-8") as f:
                    f.write(summary.to_string(index=False))
                    f.write("\n")
                for (horizon, group_name), part in summary.groupby(["horizon", "parameter_group"]):
                    try:
                        part = part.copy()
                        part["x_numeric"] = pd.to_numeric(part["parameter_value"])
                        part = part.sort_values("x_numeric")
                        plot_sensitivity(
                            os.path.join(resolve_path(root, config["paths"]["image"]),
                                         "ablation", dataset, "sensitivity_{}_H{}.png".format(group_name, horizon)),
                            part["x_numeric"].tolist(), part["MSE_mean"].tolist(),
                            group_name, "Normalized test MSE",
                            "{} sensitivity | {} | H={}".format(dataset, group_name, horizon))
                    except Exception as exc:
                        print("绘制敏感性图失败 {}: {}".format(group_name, exc))
                plot_sensitivity_composite(
                    os.path.join(resolve_path(root, config["paths"]["image"]), "ablation", dataset,
                                 "fig6_parameter_sensitivity_composite.png"),
                    summary, "{} | parameter sensitivity overview".format(dataset))
            print("消融结果保存在：{}".format(out_dir))
    print("\n消融与参数敏感性实验完成。")


if __name__ == "__main__":
    main()
