# Literature-reported baseline comparison protocol

## Decision
The benchmark will no longer integrate and train all six external baseline repositories. Instead, it will use exact MSE/MAE values reported in the six supplied papers, while training MICSNP-v2 on the matching public dataset and forecast setting. This is a **literature-reported comparison**, not a fully controlled rerun of all baselines.

## Primary comparable track
Use the common long-term forecasting setup shared by the five papers that use the standard ETT/Time-Series-Library family of datasets:

- Datasets: ETTh1, ETTh2, ETTm1, ETTm2, Electricity (ECL), Weather.
- Input length: 96.
- Prediction lengths: 96, 192, 336, 720.
- Split: chronological standard split; ETT uses the conventional 6:2:2 calendar split; other datasets use 7:1:2.
- Scaling: standardization fitted on the training partition only.
- Primary metrics: normalized-space MSE and MAE.
- Candidate published models: BasisFormer, iTransformer, Leddam, MSGNet, TimesNet; DLinear may be retained as a shared lightweight reference when its source table uses the same dataset and setting.

The local MICSNP runner already uses input length 96 and the corresponding ETT / 7:1:2 split conventions for these datasets. Before final publication, confirm exact raw data versions, target-channel conventions, and table-level metrics against each source paper. If a paper's table differs in any of these, do not silently merge it into the primary track; create a separate track or mark it non-comparable.

## FourierGNN: separate native track only
FourierGNN's paper uses a materially different benchmark suite and protocol: examples include Traffic with 963 variables, Electricity with 370 variables, min-max scaling, chronological 7:2:1 splits, and a main input/prediction length of 12/12. The supplied local files for Traffic and Electricity have 862 and 321 variables respectively, and therefore are not the same data variants. In addition, its main comparison table reports MAE/RMSE/MAPE rather than MSE. Its published values must **not** be placed in the same MSE heatmap/Pareto frontier as the standard long-term track. Keep FourierGNN as a separate literature-context row/table unless its exact original datasets are obtained and MICSNP is evaluated under that native protocol.

## Important interpretation limits

1. Published MSEs from different papers are not automatically apples-to-apples, even when dataset names and horizons match. Training epochs, optimizer schedules, seeds, code versions, data cleaning, and checkpoint selection may differ.
2. Label the result as "published/reported baseline values" and label MICSNP as "our reproduction under the matched data protocol". Do not say all models were rerun under identical code or seeds.
3. Use only exact values printed in the cited paper tables. Do not estimate missing values or copy a paper's average across horizons into a horizon-specific cell.
4. For the heatmap, compare rows only within a single `comparison_track`. Normalize each dataset-horizon column by its best reported MSE to show relative error; raw values remain in the merged CSV.
5. The Pareto chart should include only models with complexity values reported or measured under a clearly stated method. Do not treat missing baseline FLOPs/parameter counts as zero. The current MICSNP `FLOPs_est` is an estimate, not a hardware-profiler measurement.
6. DLinear can be retained as a published lightweight baseline. TimeMixer is not included in the six supplied papers' common tables; omit it from this reduced-scope comparison unless a suitable paper/table is selected.

## CSV schema
The package now includes `literature_results.csv`, prefilled with the exact MSE values transcribed from BasisFormer Table 1/Appendix Table 8, iTransformer Appendix Table 10, Leddam Appendix Table 15, MSGNet Table 1, TimesNet Appendix Table 13, and DLinear values from TimesNet Appendix Table 13. The companion `literature_results_template.csv` is the blank editable template. One row is one model × dataset × prediction horizon. Required fields: `model,dataset,horizon,input_len,MSE,comparison_track,source_paper,source_table`. Keep `params` and `FLOPs_est` blank unless the source reports the value or it is measured separately with the same profiler and input shape. `comparison_track` should be `standard_long_term_96` for the primary track and a different identifier for any native paper-specific protocol.

## Commands

```bash
# Train only MICSNP on the primary shared dataset set.
python run_forecast.py --dataset ETTh1
python run_forecast.py --dataset ETTh2
python run_forecast.py --dataset ETTm1
python run_forecast.py --dataset ETTm2
python run_forecast.py --dataset Electricity
python run_forecast.py --dataset Weather

# After filling literature_results.csv with exact values:
python plot_literature_comparison.py --literature-csv literature_results.csv \
  --results-root results --track standard_long_term_96
```

The script generates Figure 1 and Figure 2 when the required data exist. Mechanism plots (Figures 3, 4 and 7) are saved automatically by `run_forecast.py` for the full MICSNP model. Figures 5 and 6 are saved automatically by `run_ablation.py`.
