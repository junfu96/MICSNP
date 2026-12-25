import argparse
import json
import os
import pandas as pd
import numpy as np
import yaml

from utils.data import DATASET_FILES, load_data_bundle


def main():
    parser = argparse.ArgumentParser(description="Inspect the uploaded MICSNP benchmark datasets")
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_FILES.keys()))
    args = parser.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(root, p)
    with open(resolve(args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    records = []
    for name in args.datasets:
        bundle = load_data_bundle(name, resolve(args.data_root), resolve(args.cache_dir),
                                  pems_channel=config["data"].get("pems_channel", 0),
                                  weather_deduplicate=config["data"].get("weather_deduplicate", True))
        audit_record = dict(bundle.audit)
        tri = np.triu_indices(bundle.corr_level.shape[0], 1)
        level_abs = np.abs(bundle.corr_level[tri])
        diff_abs = np.abs(bundle.corr_diff[tri])
        audit_record["level_pearson_abs_median"] = float(np.median(level_abs))
        audit_record["level_pearson_abs_p90"] = float(np.quantile(level_abs, 0.90))
        audit_record["diff_pearson_abs_median"] = float(np.median(diff_abs))
        audit_record["diff_pearson_abs_p90"] = float(np.quantile(diff_abs, 0.90))
        audit_record["level_pearson_pair_fraction_gt_0p2"] = float(np.mean(level_abs > 0.2))
        audit_record["diff_pearson_pair_fraction_gt_0p2"] = float(np.mean(diff_abs > 0.2))
        records.append(audit_record)
        print(json.dumps(audit_record, ensure_ascii=False, indent=2, default=str))
    out = os.path.join(resolve("results"), "dataset_audit.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(records).to_csv(out, index=False, encoding="utf-8-sig")
    print("\n数据检查报告：{}".format(out))


if __name__ == "__main__":
    main()
