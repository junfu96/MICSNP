import os
import time
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.micsnp_v2 import build_model
from utils.complexity import estimate_flops
from utils.logger import make_logger, write_epoch_csv
from utils.metrics import regression_metrics
from utils.seed import seed_worker
from utils.visualization import (plot_forecast, plot_training, plot_interaction_heatmap,
                                 plot_compensation_heatmap, plot_joint_interaction_compensation)


def _device_from_config(config):
    requested = config.get("project", {}).get("device", "auto")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _evaluate(model, loader, mean, std, device, collect_sample=False, collect_diagnostics=False):
    model.eval()
    sum_sq_norm = 0.0
    sum_abs_norm = 0.0
    sum_sq_raw = 0.0
    sum_abs_raw = 0.0
    sum_smape_norm = 0.0
    sum_smape_raw = 0.0
    sum_abs_true_raw = 0.0
    count = 0
    sample_true = None
    sample_pred = None
    aux_result = {}
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device).view(1, 1, -1)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=device).view(1, 1, -1)
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if batch_idx == 0 and collect_diagnostics:
                pred, aux_result = model(x, return_aux=True)
            else:
                pred = model(x)
            diff = pred.float() - y.float()
            sum_sq_norm += float(torch.sum(diff * diff).item())
            sum_abs_norm += float(torch.sum(torch.abs(diff)).item())
            count += int(diff.numel())
            pred_raw = pred.float() * std_t + mean_t
            y_raw = y.float() * std_t + mean_t
            raw_diff = pred_raw - y_raw
            sum_sq_raw += float(torch.sum(raw_diff * raw_diff).item())
            sum_abs_raw += float(torch.sum(torch.abs(raw_diff)).item())
            sum_smape_norm += float(torch.sum(
                2.0 * torch.abs(diff) / (torch.abs(pred.float()) + torch.abs(y.float())).clamp_min(1e-8)
            ).item())
            sum_smape_raw += float(torch.sum(
                2.0 * torch.abs(raw_diff) / (torch.abs(pred_raw) + torch.abs(y_raw)).clamp_min(1e-8)
            ).item())
            sum_abs_true_raw += float(torch.sum(torch.abs(y_raw)).item())
            if collect_sample and sample_true is None:
                take = min(2, int(y.size(0)))
                n_show = min(5, int(y.size(-1)))
                sample_true = y_raw[:take, :, :n_show].detach().cpu().numpy()
                sample_pred = pred_raw[:take, :, :n_show].detach().cpu().numpy()
    denom = float(max(1, count))
    mse_norm = sum_sq_norm / denom
    mse_raw = sum_sq_raw / denom
    metrics = {
        "MSE": mse_norm,
        "MAE": sum_abs_norm / denom,
        "RMSE": float(np.sqrt(mse_norm)),
        "MSE_raw": mse_raw,
        "MAE_raw": sum_abs_raw / denom,
        "RMSE_raw": float(np.sqrt(mse_raw)),
        "sMAPE": 100.0 * sum_smape_norm / denom,
        "sMAPE_raw": 100.0 * sum_smape_raw / denom,
        "WAPE_raw": 100.0 * sum_abs_raw / max(sum_abs_true_raw, 1e-8),
    }
    return metrics, sample_true, sample_pred, aux_result


def _save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def train_one_run(bundle, train_ds, val_ds, test_ds, graph, config, horizon,
                  experiment_type, variant, seed, run_dir, checkpoint_path,
                  image_dir, ablation=None, batch_size=None, epochs_override=None,
                  learning_rate_override=None, amp_override=None):
    ablation = ablation or {}
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    logger = make_logger(run_dir, "{}_{}_{}_{}".format(bundle.dataset, horizon, variant, seed))

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = _device_from_config(config)
    training_cfg = config["training"]
    model_cfg = dict(config["model"])
    if "neurons" in ablation:
        model_cfg["neurons"] = ablation["neurons"]
    if "heads" in ablation:
        model_cfg["heads"] = ablation["heads"]
    if "compensation_strength" in ablation:
        model_cfg["compensation_strength"] = ablation["compensation_strength"]
    if "allocation_prior" in ablation:
        model_cfg["allocation_prior"] = ablation["allocation_prior"]
    if "interaction_mode" in ablation:
        model_cfg["interaction_mode"] = ablation["interaction_mode"]

    model = build_model(
        input_len=int(config["data"]["input_len"]),
        pred_len=int(horizon),
        n_vars=int(bundle.normalized.shape[1]),
        graph=graph,
        model_cfg=model_cfg,
        ablation=ablation,
    ).to(device)

    bsz = int(batch_size or training_cfg.get("batch_sizes", {}).get(
        bundle.dataset, training_cfg.get("batch_size_default", 32)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=bsz, shuffle=True,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
        generator=generator, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bsz, shuffle=False,
                            num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=bsz, shuffle=False,
                             num_workers=0, pin_memory=(device.type == "cuda"))

    complexity = estimate_flops(model, int(config["data"]["input_len"]),
                                int(bundle.normalized.shape[1]), device)
    lr = float(learning_rate_override if learning_rate_override is not None
               else ablation.get("learning_rate", training_cfg["learning_rate"]))
    epochs = int(epochs_override if epochs_override is not None else training_cfg["epochs"])
    patience = int(training_cfg["patience"])
    amp = bool(training_cfg.get("amp", False) if amp_override is None else amp_override)
    amp = amp and device.type == "cuda"

    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                  weight_decay=float(training_cfg.get("weight_decay", 0.0)))
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    epoch_rows = []
    start_time = time.time()
    logger.info("Start | dataset=%s horizon=%d seed=%d device=%s train=%d val=%d test=%d params=%d FLOPs_est=%d",
                bundle.dataset, horizon, seed, device, len(train_ds), len(val_ds), len(test_ds),
                complexity["params"], complexity["FLOPs_est"])
    logger.info("Model config: %s | ablation=%s", model_cfg, ablation)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    pred = model(x)
                    loss = torch.mean((pred - y) ** 2)
            else:
                pred = model(x)
                loss = torch.mean((pred - y) ** 2)
            if amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg.get("grad_clip", 1.0)))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg.get("grad_clip", 1.0)))
                optimizer.step()
            batch_count = int(y.numel())
            train_loss_sum += float(loss.detach().item()) * batch_count
            train_count += batch_count

        train_loss = train_loss_sum / float(max(1, train_count))
        val_metrics, _, _, _ = _evaluate(model, val_loader, bundle.mean, bundle.std, device, False)
        current_lr = float(optimizer.param_groups[0]["lr"])
        row = {"epoch": epoch, "train_loss": train_loss,
               "val_mse": val_metrics["MSE"], "val_mae": val_metrics["MAE"],
               "learning_rate": current_lr}
        epoch_rows.append(row)
        logger.info("Epoch %03d/%03d | train_mse=%.7f val_mse=%.7f val_mae=%.7f lr=%.6g",
                    epoch, epochs, train_loss, val_metrics["MSE"], val_metrics["MAE"], current_lr)

        if val_metrics["MSE"] < best_val - 1e-9:
            best_val = val_metrics["MSE"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "dataset": bundle.dataset,
                "horizon": int(horizon),
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "model_config": model_cfg,
                "ablation": ablation,
                "data_cache_key": bundle.cache_key,
            }, checkpoint_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("Early stopping at epoch %d; best epoch=%d", epoch, best_epoch)
                break

    epochs_trained = len(epoch_rows)
    if not os.path.exists(checkpoint_path):
        raise RuntimeError("未生成 checkpoint: {}".format(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    # Mechanism plots are generated for the full MICSNP model and the dedicated
    # Full structural-ablation reference only. Other ablations avoid diagnostic
    # tensor collection and redundant plot files.
    collect_diagnostics = (experiment_type == "main" or
                           (experiment_type == "structural" and variant == "Full"))
    test_metrics, sample_true, sample_pred, aux = _evaluate(
        model, test_loader, bundle.mean, bundle.std, device,
        collect_sample=True, collect_diagnostics=collect_diagnostics)
    train_seconds = float(time.time() - start_time)

    write_epoch_csv(os.path.join(run_dir, "epochs.csv"), epoch_rows)
    if sample_true is not None:
        np.savez_compressed(os.path.join(run_dir, "prediction_sample.npz"),
                            y_true=sample_true, y_pred=sample_pred)
        plot_forecast(os.path.join(image_dir, "forecast.png"), sample_true, sample_pred,
                      bundle.dataset, horizon)
    diagnostics = aux.get("diagnostics") if isinstance(aux, dict) else None
    if diagnostics:
        diag_path = os.path.join(run_dir, "mechanism_diagnostics.npz")
        diagnostics_to_save = dict(diagnostics)
        diagnostics_to_save["dataset"] = np.asarray(bundle.dataset)
        diagnostics_to_save["horizon"] = np.asarray(int(horizon), dtype=np.int32)
        diagnostics_to_save["sample_scope"] = np.asarray("first sample in first chronological test batch")
        np.savez_compressed(diag_path, **diagnostics_to_save)
        logger.info("Mechanism diagnostics saved from %s", "first sample in first chronological test batch")
        plot_interaction_heatmap(os.path.join(image_dir, "fig3_interaction_attention.png"),
                                 diagnostics, bundle.dataset, horizon)
        plot_compensation_heatmap(os.path.join(image_dir, "fig4_compensation_allocation.png"),
                                  diagnostics, bundle.dataset, horizon)
        plot_joint_interaction_compensation(os.path.join(image_dir, "fig7_joint_mechanism.png"),
                                            diagnostics, bundle.dataset, horizon)

    record = {
        "dataset": bundle.dataset,
        "data_cache_key": bundle.cache_key,
        "input_len": int(config["data"]["input_len"]),
        "horizon": int(horizon),
        "seed": int(seed),
        "experiment_type": experiment_type,
        "variant": variant,
        "MSE": float(test_metrics["MSE"]),
        "MAE": float(test_metrics["MAE"]),
        "RMSE": float(test_metrics["RMSE"]),
        "MSE_raw": float(test_metrics["MSE_raw"]),
        "MAE_raw": float(test_metrics["MAE_raw"]),
        "RMSE_raw": float(test_metrics["RMSE_raw"]),
        "sMAPE": float(test_metrics["sMAPE"]),
        "sMAPE_raw": float(test_metrics["sMAPE_raw"]),
        "WAPE_raw": float(test_metrics["WAPE_raw"]),
        "best_epoch": int(best_epoch),
        "epochs_trained": int(epochs_trained),
        "train_seconds": train_seconds,
        "params": int(complexity["params"]),
        "MACs_est": int(complexity["MACs_est"]),
        "FLOPs_est": int(complexity["FLOPs_est"]),
        "learning_rate": lr,
        "neurons": int(model_cfg.get("neurons", 8)),
        "heads": int(model_cfg.get("heads", 4)),
        "neighbors": int(ablation.get("neighbors", config["model"]["neighbors"])),
        "neighbors_effective": int(graph[0].shape[1]),
        "graph_edges": int(graph[1].sum()),
        "graph_mean_degree": float(graph[1].sum() / float(max(1, bundle.normalized.shape[1]))),
        "graph_isolated_nodes": int((graph[1].sum(axis=1) == 0).sum()),
        "pearson_threshold": float(ablation.get("pearson_threshold", config["model"]["pearson_threshold"])),
        "compensation_strength": float(model_cfg.get("compensation_strength", 1.0)),
        "allocation_prior": float(model_cfg.get("allocation_prior", 0.5)),
        "interaction_mode": model_cfg.get("interaction_mode", "dynamic"),
        "correlation_source": ablation.get("correlation_source", "level"),
        "alpha_self": float(aux.get("alpha_self", 0.0)),
        "alpha_inter": float(aux.get("alpha_inter", 0.0)),
        "gate_k": float(aux.get("gate_k", 0.0)),
        "gate_r": float(aux.get("gate_r", 0.0)),
        "gate_c": float(aux.get("gate_c", 0.0)),
        "n_train": int(len(train_ds)),
        "n_val": int(len(val_ds)),
        "n_test": int(len(test_ds)),
        "checkpoint": checkpoint_path,
    }
    _save_json(os.path.join(run_dir, "summary.json"), record)
    logger.info("Test | MSE=%.7f MAE=%.7f RMSE=%.7f | raw_MSE=%.7f raw_MAE=%.7f | best_epoch=%d/%d | seconds=%.1f",
                record["MSE"], record["MAE"], record["RMSE"], record["MSE_raw"], record["MAE_raw"],
                best_epoch, epochs_trained, train_seconds)
    logger.info("Compensation diagnostics | alpha_self=%.4f alpha_inter=%.4f gate_k=%.4f gate_r=%.4f gate_c=%.4f",
                record["alpha_self"], record["alpha_inter"], record["gate_k"], record["gate_r"], record["gate_c"])
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record
