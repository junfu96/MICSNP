import argparse
import glob
import os
import pandas as pd

from utils.visualization import plot_mse_comparison_heatmap, plot_pareto


def load_micsnp_summaries(results_root, input_len):
    rows = []
    for path in glob.glob(os.path.join(results_root, "*", "summary.csv")):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if frame.empty or "MSE_mean" not in frame.columns:
            continue
        if "input_len" in frame.columns:
            frame = frame[frame["input_len"].astype(int) == int(input_len)]
        for _, row in frame.iterrows():
            item = {"model": "MICSNP-v2", "dataset": row.get("dataset"),
                    "horizon": int(row.get("horizon")), "input_len": int(input_len),
                    "MSE": float(row.get("MSE_mean")), "MAE": row.get("MAE_mean"),
                    "params": row.get("params_mean"), "FLOPs_est": row.get("FLOPs_est_mean"),
                    "source_type": "this_project", "comparison_track": "standard_long_term_96"}
            rows.append(item)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Plot MICSNP against literature-reported forecasting results")
    parser.add_argument("--literature-csv", default="literature_results.csv")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="image/comparison")
    parser.add_argument("--track", default="standard_long_term_96")
    parser.add_argument("--input-len", type=int, default=96)
    parser.add_argument("--complexity", choices=["params", "FLOPs_est"], default="FLOPs_est")
    args = parser.parse_args()

    literature = pd.read_csv(args.literature_csv)
    required = {"model", "dataset", "horizon", "input_len", "MSE", "comparison_track", "source_paper"}
    missing = required - set(literature.columns)
    if missing:
        raise ValueError("literature_results.csv missing columns: {}".format(sorted(missing)))
    literature = literature[(literature["comparison_track"] == args.track) &
                            (literature["input_len"].astype(int) == args.input_len)].copy()
    literature = literature.dropna(subset=["MSE"])
    micsnp = load_micsnp_summaries(args.results_root, args.input_len)
    if not micsnp.empty:
        micsnp = micsnp[micsnp["comparison_track"] == args.track]
    combined = pd.concat([literature, micsnp], ignore_index=True, sort=False)
    if combined.empty:
        raise RuntimeError("No rows for track '{}'. Add published values and run MICSNP first.".format(args.track))
    os.makedirs(args.output_dir, exist_ok=True)
    combined.to_csv(os.path.join(args.output_dir, "comparison_merged.csv"), index=False, encoding="utf-8-sig")
    plot_mse_comparison_heatmap(os.path.join(args.output_dir, "fig1_mse_comparison_heatmap.png"),
                                combined, "{} | published MSE comparison".format(args.track), normalize=True)
    complexity_col = args.complexity
    if complexity_col == "params":
        # Literature parameter counts must be filled from the cited papers or official configs.
        pareto = combined.rename(columns={"params": "params"}).copy()
    else:
        pareto = combined.rename(columns={"FLOPs_est": "FLOPs_est"}).copy()
    complexity_rows = pareto.dropna(subset=[complexity_col, "MSE", "model"])
    if complexity_rows["model"].nunique() >= 2:
        # Do not pool different datasets/horizons into one frontier: their tensor sizes differ.
        for (dataset, horizon), part in complexity_rows.groupby(["dataset", "horizon"]):
            if part["model"].nunique() < 2:
                continue
            plot_pareto(os.path.join(args.output_dir,
                                     "fig2_pareto_{}_H{}.png".format(dataset, int(horizon))),
                        part, complexity_col=complexity_col,
                        title="{} | {} H={} | accuracy vs {}".format(args.track, dataset, int(horizon), complexity_col))
    else:
        print("Figure 2 not generated: fewer than two models have comparable {} values. "
              "Do not fill missing complexity with guessed values.".format(complexity_col))
    print("Wrote comparison figures to {}".format(args.output_dir))
    print("Rows: {} | models: {} | datasets: {}".format(
        len(combined), combined["model"].nunique(), combined["dataset"].nunique()))


if __name__ == "__main__":
    main()
