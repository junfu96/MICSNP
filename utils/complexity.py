import torch
import torch.nn as nn


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def estimate_flops(model, input_len, n_vars, device):
    """Estimate one-sample forward FLOPs (2 FLOPs per MAC).

    Linear/Conv MACs are counted with forward hooks. Sparse QK and AV products
    are added analytically. Elementwise ops, indexing and memory traffic are not
    included, so this is an estimate rather than a hardware profiler result.
    """
    macs = {"value": 0}
    handles = []

    def linear_hook(module, inputs, output):
        macs["value"] += int(output.numel() * module.in_features)

    def conv_hook(module, inputs, output):
        kernel = module.kernel_size[0]
        per_out = (module.in_channels // module.groups) * kernel
        macs["value"] += int(output.numel() * per_out)

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, nn.Conv1d):
            handles.append(module.register_forward_hook(conv_hook))
    was_training = model.training
    model.eval()
    dtype = next(model.parameters()).dtype
    dummy = torch.zeros(1, input_len, n_vars, device=device, dtype=dtype)
    with torch.no_grad():
        model(dummy)
    for handle in handles:
        handle.remove()
    if was_training:
        model.train()

    if getattr(model, "use_interaction", False) and model.neighbor_idx.numel() > 0:
        k = int(model.neighbor_idx.size(1))
        d = int(model.hidden_dim)
        # Per time step: Q dot K and weighted V aggregation.
        macs["value"] += int(input_len * n_vars * k * d * 2)
    total_macs = int(macs["value"])
    return {"params": count_parameters(model), "MACs_est": total_macs,
            "FLOPs_est": int(2 * total_macs)}
