# MICSNP
Interaction-Compensated Spiking Neural Systems for Multivariate Time Series Forecasting

## 1. Repository Structure

```text
├── models/
│   ├── micsnp.py
│   └── checkpoints/
│
├── configs/
│   ├── default.yaml
│   └── literature_comparison.yaml
│
├── utils/
│   ├── data.py
│   ├── engine.py
│   ├── metrics.py
│   ├── complexity.py
│   ├── visualization.py
│   ├── seed.py
│   └── logger.py
│
├── dataset/(https://pan.baidu.com/s/1pevPijzdP5b713WXfwzNsg?pwd=iref 提取码: iref )
│
├── results/
│
├── ablation/
│
├── image/
│
├── cache/
│
├── tests/
│   ├── test_smoke.py
│   └── test_micsnp_figures.py
│
├── run_forecast.py
├── run_ablation.py
├── audit_datasets.py
├── plot_micsnp_diagnostics.py
├── plot_literature_comparison.py
│
├── baseline_manifest.csv
├── literature_results.csv
├── literature_results_template.csv
│
├── DATASET_ANALYSIS.md
├── AUDIT_AND_BENCHMARK_PLAN.md
├── LITERATURE_COMPARISON_PROTOCOL.md
├── requirements.txt
└── README.md
```

### Main Files

| File | Description |
|---|---|
| `models/micsnp.py` | MICSNP model implementation |
| `utils/data.py` | Dataset loading, preprocessing, chronological splitting, and sparse graph construction |
| `utils/engine.py` | Model training, validation, testing, and checkpoint selection |
| `utils/metrics.py` | Forecasting metrics and multi-seed statistical summaries |
| `utils/complexity.py` | Parameter counting and FLOPs estimation |
| `utils/visualization.py` | Forecasting, mechanism, and ablation visualization |
| `run_forecast.py` | Main forecasting experiment |
| `run_ablation.py` | Structural ablation and parameter sensitivity experiments |
| `audit_datasets.py` | Dataset inspection and preprocessing audit |
| `plot_micsnp_diagnostics.py` | Regeneration of mechanism and ablation figures |
| `plot_literature_comparison.py` | Visualization of published baseline comparisons |

---

## 2. Experimental Environment

The reference experimental environment is:

| Component | Version |
|---|---|
| Operating System | Ubuntu 20.04 |
| Python | 3.8 |
| PyTorch | 2.0.0 |
| CUDA | 11.8 |
| GPU | NVIDIA RTX 4090 (24 GB) |


## 3. Datasets
| Dataset | Expected File Name | Prediction Horizons |
|---|---|---|
| ETTh1 | `ETTh1.csv` | 96, 192, 336, 720 |
| ETTh2 | `ETTh2.csv` | 96, 192, 336, 720 |
| ETTm1 | `ETTm1.csv` | 96, 192, 336, 720 |
| ETTm2 | `ETTm2.csv` | 96, 192, 336, 720 |
| Exchange | `exchange_rate.csv` | 96, 192, 336, 720 |
| Weather | `weather.csv` | 96, 192, 336, 720 |
| Traffic | `traffic.csv` | 96, 192, 336, 720 |
| Solar-Energy | `solar_AL.csv` | 96, 192, 336, 720 |
| PEMS08 | `PEMS08.npz` | 12, 24, 48, 96 |
| Electricity | `electricity.csv` | 96, 192, 336, 720 |
| Flight | `Flight.csv` | 96, 192, 336, 720 |

## 4. Default Model Configuration

The default configuration is defined in `configs/default.yaml`.

| Parameter | Default Value |
|---|---:|
| Input length | 96 |
| Hidden neurons | 8 |
| Attention heads | 4 |
| Top-K neighbors | 16 |
| Pearson threshold | 0.2 |
| Interaction prior strength | 0.5 |
| Interaction mode | Dynamic |
| Compensation strength (\(\lambda\)) | 1.0 |
| Interaction allocation prior | 0.5 |
| Dropout | 0.1 |
| Learning rate | 0.001 |
| Training epochs | 30 |
| Early stopping patience | 7 |
| Main experiment repetitions | 5 |
| Ablation repetitions | 3 |

The main experiments use random seeds 2026–2030, while ablation experiments use seeds 2026–2028 by default.

Configuration parameters can be modified through `configs/default.yaml` or overridden through command-line arguments where supported.

---

## 5. Main Forecasting Experiments

```bash
python run_forecast.py --dataset all
```

### Main Experiment Outputs

The main experimental results are organized as follows:

```text
results/
└── ETTh1/
    ├── data_audit.json
    ├── runs.csv
    ├── summary.csv
    ├── summary.log
    └── logs/
        └── h96/
            └── seed2026/
                ├── run.log
                ├── epochs.csv
                ├── summary.json
                ├── prediction_sample.npz
                └── mechanism_diagnostics.npz

## 6. Structural Ablation and Interaction Strategy Experiments

The structural ablation and interaction strategy experiments are implemented in `run_ablation.py`.

Run all default ablation experiments on ETTh1:

```bash
python run_ablation.py --dataset ETTh1
```

### 6.1 Structural Ablation Configurations

Eight configurations are implemented:

| Variant | Description |
|---|---|
| Full | Complete MICSNP model |
| w/o Interaction Compensation | Removes the interaction-compensation pathway |
| w/o Self-Compensation | Removes the self-compensation pathway |
| w/o Multivariate Interaction | Removes multivariate interaction and interaction compensation |
| Static Pearson | Uses static original-series Pearson interaction |
| Dynamic Diff-Pearson Graph | Uses dynamic interaction with a first-difference Pearson graph |
| Static Diff-Pearson | Uses static interaction based on first-difference Pearson correlation |
| w/o Temporal Encoder | Removes the multi-scale causal temporal encoder |

### 6.2 Multivariate Interaction Strategy Comparison

The interaction strategy experiments compare four configurations:

- **Full:** Original-series Pearson candidate graph with dynamic interaction weights.
- **SP:** Static-Pearson interaction.
- **DD:** Dynamic interaction using a first-difference Pearson graph.
- **SD:** Static interaction using a first-difference Pearson graph.

These configurations are designed to investigate the contributions of correlation-based structural guidance and dynamically updated interaction weights.

### 6.3 Parameter Sensitivity Analysis

Seven parameter groups are investigated:

| Parameter | Tested Values |
|---|---|
| Hidden neurons | 4, 8, 16, 32 |
| Top-K neighbors | 4, 8, 16, 32 |
| Attention heads | 1, 2, 4, 8 |
| Pearson threshold | 0.0, 0.1, 0.2, 0.3, 0.4 |
| Learning rate | 0.0001, 0.0005, 0.001, 0.002 |
| Compensation strength | 0.25, 0.5, 0.75, 1.0, 1.25 |
| Interaction allocation prior | 0.25, 0.5, 0.75 |

By default, sensitivity experiments are conducted at prediction horizon 96 to reduce computational costs. All-horizon sensitivity experiments can be enabled through the corresponding command-line option.

### Ablation Outputs

```text
ablation/
└── ETTh1/
    ├── all_runs.csv
    ├── structural_summary.csv
    ├── sensitivity_summary.csv
    ├── structural_summary.log
    └── sensitivity_summary.log
```

The corresponding model checkpoints are stored in:

```text
models/checkpoints/ablation/
```
