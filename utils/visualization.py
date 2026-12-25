import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_forecast(path, y_true, y_pred, dataset, horizon, max_vars=5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # arrays [samples, horizon, variables]
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim == 2:
        y_true = y_true[None, ...]
        y_pred = y_pred[None, ...]
    n_vars = min(y_true.shape[-1], max_vars)
    n_rows = n_vars
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, max(2.4 * n_rows, 4)), squeeze=False)
    sample = 0
    for i in range(n_rows):
        ax = axes[i, 0]
        ax.plot(y_true[sample, :, i], label="Ground truth", linewidth=1.2)
        ax.plot(y_pred[sample, :, i], label="MICSNP-v2", linewidth=1.1)
        ax.set_title("Variable {}".format(i), fontsize=9)
        ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(loc="upper right")
    fig.suptitle("{} | prediction horizon {}".format(dataset, horizon))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_training(path, epoch_rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not epoch_rows:
        return
    epochs = [r["epoch"] for r in epoch_rows]
    train = [r["train_loss"] for r in epoch_rows]
    val = [r["val_mse"] for r in epoch_rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, train, label="Train MSE")
    ax.plot(epochs, val, label="Validation MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(path, frame, group_col, metric_col, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if frame.empty:
        return
    frame = frame.sort_values(metric_col)
    fig, ax = plt.subplots(figsize=(max(8, len(frame) * 1.1), 4.8))
    ax.bar(frame[group_col].astype(str), frame[metric_col].astype(float))
    ax.set_ylabel(metric_col)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(path, x_values, y_values, xlabel, ylabel, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_values, y_values, marker="o", linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)



def _select_interaction_nodes(attention, neighbor_idx, neighbor_mask, max_vars=30):
    """Choose the most active variables without constructing a huge dense graph."""
    attention = np.asarray(attention, dtype=float)  # [L,N,K]
    neighbor_idx = np.asarray(neighbor_idx, dtype=int)
    neighbor_mask = np.asarray(neighbor_mask, dtype=bool)
    n = neighbor_idx.shape[0]
    activity = np.zeros(n, dtype=float)
    for i in range(n):
        valid = neighbor_mask[i]
        if valid.any():
            activity[i] += np.mean(np.abs(attention[:, i, valid]))
            for j, w in zip(neighbor_idx[i, valid], attention[:, i, valid].mean(axis=0)):
                if 0 <= j < n:
                    activity[j] += abs(float(w)) / max(1, n)
    count = min(int(max_vars), n)
    return np.argsort(activity)[-count:][::-1]


def _dense_attention(attention, neighbor_idx, neighbor_mask, time_index=None):
    """Scatter sparse [L,N,K] attention weights into a dense [N,N] matrix."""
    attention = np.asarray(attention, dtype=float)
    neighbor_idx = np.asarray(neighbor_idx, dtype=int)
    neighbor_mask = np.asarray(neighbor_mask, dtype=bool)
    selected = attention if time_index is None else attention[int(time_index):int(time_index)+1]
    dense_list = []
    for weights_t in selected:
        dense = np.zeros((neighbor_idx.shape[0], neighbor_idx.shape[0]), dtype=float)
        for i in range(neighbor_idx.shape[0]):
            valid = neighbor_mask[i]
            js = neighbor_idx[i, valid]
            ws = weights_t[i, valid]
            good = (js >= 0) & (js < dense.shape[1])
            dense[i, js[good]] = ws[good]
        dense_list.append(dense)
    if not dense_list:
        return np.zeros((neighbor_idx.shape[0], neighbor_idx.shape[0]), dtype=float)
    return np.mean(dense_list, axis=0)


def plot_interaction_heatmap(path, diagnostics, dataset, horizon, max_vars=30):
    """Mean and representative-step signed dynamic cross-variable attention."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    attn = diagnostics["interaction_attention"]
    idx = diagnostics["neighbor_idx"]
    mask = diagnostics["neighbor_mask"]
    if attn.size == 0 or idx.shape[1] == 0:
        return
    if not np.any(mask):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.text(0.5, 0.5, "No valid interaction edges under the selected Pearson threshold / Top-K setting",
                ha="center", va="center", wrap=True)
        ax.set_axis_off()
        ax.set_title("{} | no selected variable interactions | H={}".format(dataset, horizon))
        fig.tight_layout()
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return
    nodes = _select_interaction_nodes(attn, idx, mask, max_vars=max_vars)
    mean_dense = _dense_attention(attn, idx, mask)
    mid_dense = _dense_attention(attn, idx, mask, time_index=attn.shape[0] // 2)
    mean_sub = mean_dense[np.ix_(nodes, nodes)]
    mid_sub = mid_dense[np.ix_(nodes, nodes)]
    vmax = max(float(np.max(np.abs(mean_sub))), float(np.max(np.abs(mid_sub))), 1e-8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, matrix, title in zip(axes, [mean_sub, mid_sub],
                                ["Mean signed attention over lookback", "Mid-window signed attention"]):
        im = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Source variable")
        ax.set_ylabel("Target variable")
        ax.set_xticks(range(len(nodes)))
        ax.set_yticks(range(len(nodes)))
        ax.set_xticklabels(nodes, rotation=90, fontsize=6)
        ax.set_yticklabels(nodes, fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("{} | dynamic cross-variable interaction | H={}".format(dataset, horizon))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_compensation_heatmap(path, diagnostics, dataset, horizon, max_vars=40):
    """Time-by-variable maps of the self/inter compensation allocation shares."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a_self = np.asarray(diagnostics["alpha_self"], dtype=float)  # [L,N]
    a_inter = np.asarray(diagnostics["alpha_inter"], dtype=float)
    if a_self.size == 0 or a_inter.size == 0:
        return
    score = np.nanmean(a_inter, axis=0) + np.nanstd(a_inter, axis=0)
    nodes = np.argsort(score)[-min(max_vars, a_inter.shape[1]):][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, len(nodes) * 0.16)))
    for ax, matrix, title in zip(axes, [a_self[:, nodes].T, a_inter[:, nodes].T],
                                ["Self-compensation allocation", "Interaction-compensation allocation"]):
        im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("Lookback time step")
        ax.set_ylabel("Variable index")
        ax.set_yticks(range(len(nodes)))
        ax.set_yticklabels(nodes, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("{} | dual-path compensation | H={}".format(dataset, horizon))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _safe_corr(x, y, method="pearson"):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    if method == "spearman":
        try:
            from scipy.stats import spearmanr
            return float(spearmanr(x, y).statistic)
        except Exception:
            x = np.argsort(np.argsort(x)).astype(float)
            y = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(x, y)[0, 1])


def plot_joint_interaction_compensation(path, diagnostics, dataset, horizon, max_vars=24):
    """Connect the learned interaction map with the learned compensation allocation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    attn = diagnostics["interaction_attention"]
    idx = diagnostics["neighbor_idx"]
    mask = diagnostics["neighbor_mask"]
    a_inter = np.asarray(diagnostics["alpha_inter"], dtype=float)
    msg = np.asarray(diagnostics["message_norm"], dtype=float)
    if attn.size == 0 or a_inter.size == 0 or msg.size == 0:
        return
    nodes = _select_interaction_nodes(attn, idx, mask, max_vars=max_vars)
    dense = _dense_attention(attn, idx, mask)
    sub = dense[np.ix_(nodes, nodes)]
    inter_sub = a_inter[:, nodes].T
    # Message magnitude is used as the operational measure of cross-variable signal strength.
    xx, yy = msg.reshape(-1), a_inter.reshape(-1)
    pearson = _safe_corr(xx, yy, "pearson")
    spearman = _safe_corr(xx, yy, "spearman")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    vmax = max(float(np.max(np.abs(sub))), 1e-8)
    im0 = axes[0].imshow(sub, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[0].set_title("Mean signed interaction weights")
    axes[0].set_xlabel("Source variable")
    axes[0].set_ylabel("Target variable")
    axes[0].set_xticks(range(len(nodes))); axes[0].set_yticks(range(len(nodes)))
    axes[0].set_xticklabels(nodes, rotation=90, fontsize=6); axes[0].set_yticklabels(nodes, fontsize=6)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(inter_sub, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("Interaction-compensation share")
    axes[1].set_xlabel("Lookback time step")
    axes[1].set_ylabel("Variable index")
    axes[1].set_yticks(range(len(nodes))); axes[1].set_yticklabels(nodes, fontsize=6)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[2].scatter(xx, yy, s=8, alpha=0.22)
    axes[2].set_xlabel("Cross-variable message magnitude")
    axes[2].set_ylabel("Interaction-compensation share")
    axes[2].set_title("Message strength vs allocation\nPearson={:.3f}; Spearman={:.3f}".format(pearson, spearman))
    axes[2].grid(alpha=0.2)
    fig.suptitle("{} | joint interaction-compensation analysis | H={}".format(dataset, horizon))
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_mse_comparison_heatmap(path, frame, title="Published-results comparison", normalize=True):
    """MSE heatmap for one explicitly comparable track; x-axis is dataset × horizon."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if frame.empty:
        return
    required = {"model", "dataset", "horizon", "MSE"}
    if not required.issubset(frame.columns):
        raise ValueError("comparison data must contain {}".format(sorted(required)))
    data = frame.copy()
    data["MSE"] = data["MSE"].astype(float)
    data["horizon"] = data["horizon"].astype(int)
    data["column"] = data["dataset"].astype(str) + "-" + data["horizon"].astype(str)
    pivot = data.pivot_table(index="model", columns="column", values="MSE", aggfunc="mean")
    if pivot.empty:
        return
    dataset_order = [d for d in ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Weather", "Exchange", "Traffic", "Solar-Energy", "PEMS08", "Flight"] if d in set(data["dataset"].astype(str))]
    dataset_order += [d for d in sorted(set(data["dataset"].astype(str))) if d not in dataset_order]
    horizon_order = sorted(set(data["horizon"].astype(int)))
    ordered_columns = ["{}-{}".format(ds, h) for ds in dataset_order for h in horizon_order
                       if "{}-{}".format(ds, h) in pivot.columns]
    pivot = pivot.reindex(columns=ordered_columns)
    values = pivot.to_numpy(dtype=float)
    if normalize:
        minima = np.nanmin(values, axis=0, keepdims=True)
        values = values / np.maximum(minima, 1e-12)
        color_label = "Relative MSE (1.0 = best in column)"
    else:
        color_label = "MSE"
    fig_w = max(9, 0.7 * pivot.shape[1])
    fig_h = max(4.5, 0.55 * pivot.shape[0])
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(values, aspect="auto", cmap="magma_r")
    ax.set_xticks(range(pivot.shape[1])); ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(pivot.shape[0])); ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Dataset × prediction horizon")
    ax.set_ylabel("Model")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=color_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pareto(path, frame, complexity_col="FLOPs", title="Accuracy-complexity Pareto frontier"):
    """Pareto plot; complexity must be measured or explicitly labeled as estimated."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if frame.empty or complexity_col not in frame.columns:
        return
    data = frame.dropna(subset=[complexity_col, "MSE", "model"]).copy()
    if data.empty:
        return
    data[complexity_col] = data[complexity_col].astype(float)
    data["MSE"] = data["MSE"].astype(float)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for _, row in data.iterrows():
        ax.scatter(row[complexity_col], row["MSE"], s=55)
        ax.annotate(str(row["model"]), (row[complexity_col], row["MSE"]), xytext=(4, 4),
                    textcoords="offset points", fontsize=8)
    # Mark non-dominated points (lower complexity and lower MSE are preferred).
    pts = data[[complexity_col, "MSE"]].to_numpy()
    frontier = []
    for i, (cx, my) in enumerate(pts):
        dominated = any((ox <= cx and oy <= my and (ox < cx or oy < my))
                        for j, (ox, oy) in enumerate(pts) if j != i)
        if not dominated:
            frontier.append((cx, my))
    frontier.sort(key=lambda z: z[0])
    if len(frontier) > 1:
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], linestyle="--", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(complexity_col + (" (estimated)" if complexity_col.endswith("_est") else ""))
    ax.set_ylabel("MSE (lower is better)")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_structural_ablation_composite(path, frame, title="Structural ablation overview"):
    """One figure with relative-MSE heatmap and grouped mean±std bars for all horizons."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if frame.empty:
        return
    data = frame.copy()
    value_col = "MSE_mean" if "MSE_mean" in data.columns else "MSE"
    std_col = "MSE_std" if "MSE_std" in data.columns else None
    pivot = data.pivot_table(index="variant", columns="horizon", values=value_col, aggfunc="mean")
    if pivot.empty:
        return
    # Put the complete model first, then retain a stable readable order.
    order = (["Full"] if "Full" in pivot.index else []) + [v for v in pivot.index if v != "Full"]
    pivot = pivot.reindex(order)
    relative = pivot.copy()
    for h in relative.columns:
        base = relative.loc["Full", h] if "Full" in relative.index and pd.notna(relative.loc["Full", h]) else np.nanmin(relative[h].values)
        relative[h] = relative[h] / max(float(base), 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(17, max(6, 0.48 * len(pivot.index))))
    im = axes[0].imshow(relative.to_numpy(dtype=float), aspect="auto", cmap="magma_r")
    axes[0].set_title("Relative MSE (Full = 1.0)")
    axes[0].set_xticks(range(len(relative.columns)))
    axes[0].set_xticklabels([str(x) for x in relative.columns])
    axes[0].set_yticks(range(len(relative.index)))
    axes[0].set_yticklabels(relative.index, fontsize=8)
    axes[0].set_xlabel("Prediction horizon")
    axes[0].set_ylabel("Ablation variant")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    variants = list(pivot.index)
    horizons = list(pivot.columns)
    x = np.arange(len(variants), dtype=float)
    width = 0.8 / max(1, len(horizons))
    for hi, horizon in enumerate(horizons):
        vals = [float(pivot.loc[v, horizon]) for v in variants]
        if std_col:
            std_lookup = data[data["horizon"] == horizon].set_index("variant")[std_col].to_dict()
            errors = [float(std_lookup.get(v, 0.0) or 0.0) for v in variants]
        else:
            errors = None
        offset = (hi - (len(horizons) - 1) / 2.0) * width
        axes[1].bar(x + offset, vals, width=width, yerr=errors, capsize=2, label="H={}".format(horizon))
    axes[1].set_title("Test MSE mean ± std across horizons")
    axes[1].set_ylabel("Normalized test MSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants, rotation=35, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_composite(path, frame, title="Parameter sensitivity overview"):
    """One multi-panel figure; each panel represents one parameter and horizon."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if frame.empty:
        return
    group_cols = ["parameter_group"]
    if "horizon" in frame.columns and frame["horizon"].nunique() > 1:
        group_cols.append("horizon")
    group_keys = list(frame.groupby(group_cols, dropna=False).groups.keys())
    if not group_keys:
        return
    ncols = 3
    nrows = int(np.ceil(len(group_keys) / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.8 * nrows), squeeze=False)
    for ax, key in zip(axes.flat, group_keys):
        if not isinstance(key, tuple):
            key = (key,)
        mask = np.ones(len(frame), dtype=bool)
        for col, value in zip(group_cols, key):
            mask &= frame[col].astype(str).values == str(value)
        part = frame.loc[mask].copy()
        part["x"] = pd.to_numeric(part["parameter_value"], errors="coerce")
        part = part.dropna(subset=["x"]).sort_values("x")
        if part.empty:
            ax.set_visible(False)
            continue
        ycol = "MSE_mean" if "MSE_mean" in part.columns else "MSE"
        errors = part["MSE_std"].astype(float).values if "MSE_std" in part.columns else None
        ax.errorbar(part["x"], part[ycol].astype(float), yerr=errors, marker="o", capsize=2)
        panel_title = str(key[0])
        if len(key) > 1:
            panel_title += " | H={}".format(key[1])
        ax.set_title(panel_title)
        ax.set_xlabel(str(part["parameter_name"].iloc[0]) if "parameter_name" in part.columns else "Parameter value")
        ax.set_ylabel("Normalized test MSE")
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(group_keys):]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
