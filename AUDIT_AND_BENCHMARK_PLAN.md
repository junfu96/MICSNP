# MICSNP benchmark: code audit and experiment protocol

## Applied fixes in this package
1. Added Flight to the dataset registry, hourly interval audit, batch-size config and forecasting horizon config.
2. Fixed CSV upsert semantics in `run_forecast.py` and `run_ablation.py`: rows are now replaced only when the complete experiment key matches.
3. Added sMAPE and raw-scale WAPE reporting alongside normalized/raw MSE, MAE and RMSE.
4. Changed log files to timestamped, non-overwriting names so reruns preserve previous logs.
5. Added the 11 uploaded data files to `dataset/` under the canonical filenames expected by the loader.

## Important remaining work before claiming a full benchmark
The six baseline architectures are NOT implemented in this audit patch. Their official repositories must be pinned to commit hashes and ported/adapted through a shared data/metric interface before comparison. Do not describe a hand-written approximation as an official reproduction.

## Recommended benchmark models
Core user-selected baselines:
- BasisFormer: https://github.com/nzl5116190/Basisformer
- FourierGNN: https://github.com/aikunyi/FourierGNN
- iTransformer: https://github.com/thuml/iTransformer
- Leddam: https://github.com/Levi-Ackman/Leddam
- MSGNet: https://github.com/YoZhibo/MSGNet
- TimesNet: https://github.com/thuml/Time-Series-Library (official TimesNet source is also linked from https://github.com/thuml/TimesNet)

Additional recommended baselines:
- DLinear: essential lightweight linear reference; widely used and present in Leddam's own comparison.
- TimeMixer: strong 2024 multiscale MLP baseline, complementary to MICSNP's recurrent spiking state mechanism. Official code: https://github.com/kwuking/TimeMixer
- ModernTCN: optional recent convolutional baseline; use only if compute budget permits. Official code: https://github.com/luodhhh/ModernTCN

## Fair comparison protocol
- Same chronological train/validation/test target intervals, same input length, same prediction horizons, same scaling policy, same target variables and same seed list.
- Fit normalization and all graph/statistical preprocessing on training data only.
- Select checkpoints using validation MSE; evaluate test only once after model selection.
- Report mean ± standard deviation across at least 3 seeds (prefer 5).
- Report normalized MSE/MAE/RMSE as primary cross-dataset metrics and raw-scale metrics as supplementary; sMAPE/WAPE require explicit zero handling.
- Report parameters, MACs/FLOPs with a named profiler and exact input shape, inference latency and peak GPU memory.
- For PEMS08, use horizons 12/24/48/96; for the other datasets use 96/192/336/720. Flight is a chronological 70/10/20 split unless its source paper specifies an official split.
- Record each baseline repository URL, commit hash, config file, training command and any adaptation in `baseline_manifest.csv`.

## Reproducibility cautions
The six papers do not all use identical datasets, preprocessing, lookback lengths or evaluation protocols. Their reported table values must not be copied into this experiment as if they were reruns. Reproduce each model under the shared protocol and disclose any model-specific adaptation.


## Revised reduced-scope comparison decision
The project now supports a literature-reported baseline track rather than integrating all external baseline repositories. The primary common track is BasisFormer, iTransformer, Leddam, MSGNet and TimesNet (optionally DLinear) on ETTh1/ETTh2/ETTm1/ETTm2/Electricity/Weather with input 96 and horizons 96/192/336/720. Exact values must be transcribed from the supplied paper tables into `literature_results.csv` with a source table reference.

FourierGNN is kept separate: its paper uses min-max scaling, 7:2:1 chronological splits, a 12-step input/12-step forecast for its main table, and data variants with 963 Traffic variables / 370 Electricity variables, unlike the local 862/321-variable files. It is not valid to pool those numbers into the standard long-term comparison heatmap. TimeMixer is removed from the reduced-scope must-have list; DLinear is retained as the common lightweight reference where source table values are available.

New visualizations: `fig3_interaction_attention.png`, `fig4_compensation_allocation.png`, `fig5_structural_ablation_composite.png`, `fig6_parameter_sensitivity_composite.png`, and `fig7_joint_mechanism.png`. The literature-comparison script can optionally generate cross-model figures 1/2, but they are outside the requested internal-mechanism figure set and are not invoked in the current workflow.


## MICSNP internal visualizations added

The project now includes the requested MICSNP-only figures 3–7. Figures 1 (cross-model MSE heatmap) and 2 (cross-model Pareto plot) are intentionally not generated because the current literature-comparison plan uses published baseline tables and the user does not want cross-model plots.

- Figure 3: sparse dynamic interaction-attention heatmaps (mean and mid-window).
- Figure 4: self-/interaction-compensation allocation heatmaps over time and variables.
- Figure 5: structural ablation composite (relative-MSE heatmap plus grouped mean±std bars).
- Figure 6: parameter sensitivity panels, split by parameter group and horizon.
- Figure 7: joint interaction/allocation visualization and descriptive message-strength/allocation association.

Mechanism diagnostics are saved as `mechanism_diagnostics.npz` for the first sample in the first test batch of the full MICSNP run and the `Full` structural reference only. Other ablation variants skip diagnostics to avoid redundant outputs. The standalone `plot_micsnp_diagnostics.py` regenerates figures from saved NPZ/CSV files without retraining. See README section 12 for paths and commands.
