import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleCausalEncoder(nn.Module):
    """Shared, variable-wise causal convolutions at three temporal scales."""
    def __init__(self, dropout=0.1):
        super(MultiScaleCausalEncoder, self).__init__()
        self.kernels = (3, 5, 7)
        self.convs = nn.ModuleList([nn.Conv1d(1, 1, kernel_size=k, bias=False) for k in self.kernels])
        self.scale_logits = nn.Parameter(torch.zeros(len(self.kernels)))
        self.residual_gate = nn.Parameter(torch.tensor(-2.0))
        self.dropout = nn.Dropout(dropout)
        for conv in self.convs:
            nn.init.normal_(conv.weight, mean=0.0, std=0.02)

    def forward(self, x):
        # x: [B,L,N]. The same temporal filters are shared across variables.
        b, length, n_vars = x.shape
        seq = x.permute(0, 2, 1).contiguous().view(b * n_vars, 1, length)
        outputs = []
        for conv, kernel in zip(self.convs, self.kernels):
            outputs.append(conv(F.pad(seq, (kernel - 1, 0))))
        weights = torch.softmax(self.scale_logits, dim=0)
        mixed = sum(weights[i] * outputs[i] for i in range(len(outputs)))
        encoded = seq + torch.tanh(self.residual_gate) * self.dropout(mixed)
        return encoded.view(b, n_vars, length).permute(0, 2, 1).contiguous()


class SparseVariableInteraction(nn.Module):
    """Top-K sparse variable interaction; O(B*N*K*D), not O(B*N^2*D).

    Candidate edges are determined by the selected training-only Pearson graph;
    the attention weights are recalculated from the current hidden states.
    """
    def __init__(self, hidden_dim, heads, mode="dynamic", prior_strength=0.5):
        super(SparseVariableInteraction, self).__init__()
        if hidden_dim % heads != 0:
            raise ValueError("neurons={} 必须能被 heads={} 整除".format(hidden_dim, heads))
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.mode = mode
        self.prior_strength = float(prior_strength)
        if self.mode == "static_pearson":
            self.qkv_proj = None
            self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
            self.v_proj = None
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, h, neighbor_idx, neighbor_mask, neighbor_corr, return_attention=False):
        # h [B,N,D], graph arrays [N,K]
        b, n, d = h.shape
        if neighbor_idx.size(1) == 0:
            empty_attention = h.new_zeros((b, n, 0))
            return (torch.zeros_like(h), empty_attention) if return_attention else torch.zeros_like(h)
        safe_idx = neighbor_idx.clamp(min=0)
        valid = neighbor_mask.unsqueeze(0).unsqueeze(-1)  # [1,N,K,1]
        corr_sign = torch.sign(neighbor_corr)

        if self.mode == "static_pearson":
            v_all = self.v_proj(h).view(b, n, self.heads, self.head_dim)
            v_nb = v_all[:, safe_idx, :, :]
            weights = neighbor_corr / neighbor_corr.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
            weights = weights.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            weights = weights * valid.unsqueeze(-1)
            message = (weights * v_nb).sum(dim=2).reshape(b, n, d)
            attention_for_viz = weights.squeeze(0).squeeze(-1).squeeze(-1).unsqueeze(0).expand(b, -1, -1)
        else:
            q_all, k_all, v_all = self.qkv_proj(h).chunk(3, dim=-1)
            q = q_all.view(b, n, self.heads, self.head_dim)
            k_all = k_all.view(b, n, self.heads, self.head_dim)
            v_all = v_all.view(b, n, self.heads, self.head_dim)
            k_nb = k_all[:, safe_idx, :, :]
            v_nb = v_all[:, safe_idx, :, :]
            corr_abs = neighbor_corr.abs().clamp_min(1e-8)
            scores = (q.unsqueeze(2) * k_nb).sum(dim=-1) / math.sqrt(float(self.head_dim))
            prior = self.prior_strength * torch.log(corr_abs).unsqueeze(0).unsqueeze(-1)
            scores = scores + prior
            scores = scores.masked_fill(~valid, -1e4)
            weights = torch.softmax(scores, dim=2)
            weights = weights * valid.to(weights.dtype)
            weights = weights / weights.sum(dim=2, keepdim=True).clamp_min(1e-8)
            signed_weights = weights * corr_sign.unsqueeze(0).unsqueeze(-1)
            message = (signed_weights.unsqueeze(-1) * v_nb).sum(dim=2).reshape(b, n, d)
            attention_for_viz = signed_weights.mean(dim=-1)
        projected = self.out_proj(message)
        return (projected, attention_for_viz) if return_attention else projected


class MICSNPv2(nn.Module):
    """MICSNP-v2 with CBLSTM-SNP state dynamics and dual compensation paths."""
    GATE_NAMES = ("r", "c", "o", "a", "k")

    def __init__(self, input_len, pred_len, n_vars, graph, neurons=8, heads=4,
                 dropout=0.1, use_temporal_encoder=True, use_interaction=True,
                 use_self_comp=True, use_inter_comp=True, interaction_mode="dynamic",
                 interaction_prior_strength=0.5, compensation_strength=1.0,
                 allocation_prior=0.5):
        super(MICSNPv2, self).__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.n_vars = int(n_vars)
        self.hidden_dim = int(neurons)
        self.use_temporal_encoder = bool(use_temporal_encoder)
        self.use_interaction = bool(use_interaction)
        self.use_self_comp = bool(use_self_comp)
        self.use_inter_comp = bool(use_inter_comp and use_interaction)
        self.compensation_strength = float(compensation_strength)
        self.allocation_prior = float(allocation_prior)
        if self.use_interaction and self.hidden_dim % heads != 0:
            raise ValueError("neurons={} 必须能被 heads={} 整除".format(neurons, heads))
        if not (0.0 < self.allocation_prior < 1.0):
            raise ValueError("allocation_prior 必须在 (0,1) 内")

        self.temporal_encoder = MultiScaleCausalEncoder(dropout) if self.use_temporal_encoder else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.interaction = None
        self.gate_interaction_proj = None
        if self.use_interaction:
            self.interaction = SparseVariableInteraction(
                self.hidden_dim, heads, mode=interaction_mode,
                prior_strength=interaction_prior_strength)
            self.gate_interaction_proj = nn.Linear(self.hidden_dim, 5 * self.hidden_dim, bias=False)

        # Fused projections reduce Python/kernel overhead while preserving an
        # independent parameter block for each of the five CBLSTM-SNP gates.
        self.gate_input_proj = nn.Linear(1, 5 * self.hidden_dim)
        self.gate_state_proj = nn.Linear(self.hidden_dim, 5 * self.hidden_dim, bias=False)

        self.self_comp_proj = nn.Linear(1 + self.hidden_dim, self.hidden_dim) if self.use_self_comp else None
        self.inter_comp_proj = nn.Linear(2 * self.hidden_dim, self.hidden_dim) if self.use_inter_comp else None
        self.alloc = nn.Linear(1 + 3 * self.hidden_dim, 2 * self.hidden_dim) if (self.use_self_comp and self.use_inter_comp) else None
        self.forecast_head = nn.Linear(self.input_len * self.hidden_dim, self.pred_len)

        neighbor_idx, neighbor_mask, neighbor_corr = graph
        self.register_buffer("neighbor_idx", torch.as_tensor(neighbor_idx, dtype=torch.long))
        self.register_buffer("neighbor_mask", torch.as_tensor(neighbor_mask, dtype=torch.bool))
        self.register_buffer("neighbor_corr", torch.as_tensor(neighbor_corr, dtype=torch.float32))
        self._initialize_parameters()

    def _initialize_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Orthogonal initialization for each recurrent gate matrix.
        for block in self.gate_state_proj.weight.chunk(5, dim=0):
            nn.init.orthogonal_(block)
        if self.gate_interaction_proj is not None:
            for block in self.gate_interaction_proj.weight.chunk(5, dim=0):
                nn.init.xavier_uniform_(block)
        if self.interaction is not None:
            if self.interaction.qkv_proj is not None:
                nn.init.xavier_uniform_(self.interaction.qkv_proj.weight)
            if self.interaction.v_proj is not None:
                nn.init.xavier_uniform_(self.interaction.v_proj.weight)
            nn.init.xavier_uniform_(self.interaction.out_proj.weight)

    def forward(self, x, return_aux=False):
        # x: [B,L,N]
        if x.ndim != 3 or x.size(-1) != self.n_vars:
            raise ValueError("输入应为 [B,L,{}]，实际形状 {}".format(self.n_vars, tuple(x.shape)))
        last_observed = x[:, -1, :]
        x = self.temporal_encoder(x)
        b, length, n = x.shape
        u = x.new_zeros((b, n, self.hidden_dim))
        h = x.new_zeros((b, n, self.hidden_dim))
        # Input projections are independent across gates but computed in one call.
        x_gate_seq = self.gate_input_proj(x.unsqueeze(-1))
        outputs = []
        alpha_self_sum = x.new_zeros(())
        alpha_inter_sum = x.new_zeros(())
        gate_k_sum = x.new_zeros(())
        gate_r_sum = x.new_zeros(())
        gate_c_sum = x.new_zeros(())
        alpha_self_steps = []
        alpha_inter_steps = []
        attention_steps = []
        message_norm_steps = []

        for t in range(length):
            xt = x[:, t, :].unsqueeze(-1)
            if self.use_interaction:
                if return_aux:
                    m, attention_t = self.interaction(
                        h, self.neighbor_idx, self.neighbor_mask, self.neighbor_corr, return_attention=True)
                    attention_steps.append(attention_t[0].detach())
                else:
                    m = self.interaction(h, self.neighbor_idx, self.neighbor_mask, self.neighbor_corr)
            else:
                m = torch.zeros_like(u)
                if return_aux:
                    attention_steps.append(x.new_zeros((n, self.neighbor_idx.size(1))))
            if return_aux:
                message_norm_steps.append(torch.linalg.vector_norm(m[0], dim=-1).detach())

            x_parts = x_gate_seq[:, t].chunk(5, dim=-1)
            u_parts = self.gate_state_proj(u).chunk(5, dim=-1)
            if self.use_interaction:
                m_parts = self.gate_interaction_proj(m).chunk(5, dim=-1)
                gates = [torch.sigmoid(x_parts[i] + u_parts[i] + m_parts[i]) for i in range(5)]
            else:
                gates = [torch.sigmoid(x_parts[i] + u_parts[i]) for i in range(5)]
            r, c, o, a, k = gates
            consumption = c * a

            z_self = None
            z_inter = None
            if self.use_self_comp:
                z_self = torch.sigmoid(self.self_comp_proj(torch.cat([xt, u], dim=-1)))
            if self.use_inter_comp:
                z_inter = torch.sigmoid(self.inter_comp_proj(torch.cat([m, u], dim=-1)))

            if self.use_self_comp and self.use_inter_comp:
                allocation_input = torch.cat([xt, u, m, consumption], dim=-1)
                alpha_logits = self.alloc(allocation_input).view(b, n, 2, self.hidden_dim)
                prior_logit = math.log(self.allocation_prior / (1.0 - self.allocation_prior))
                alpha_logits = torch.stack([
                    alpha_logits[:, :, 0, :],
                    alpha_logits[:, :, 1, :] + prior_logit
                ], dim=2)
                alpha = torch.softmax(alpha_logits, dim=2)
                z = alpha[:, :, 0, :] * z_self + alpha[:, :, 1, :] * z_inter
                alpha_self_sum = alpha_self_sum + alpha[:, :, 0, :].mean()
                alpha_inter_sum = alpha_inter_sum + alpha[:, :, 1, :].mean()
                if return_aux:
                    alpha_self_steps.append(alpha[0, :, 0, :].mean(dim=-1).detach())
                    alpha_inter_steps.append(alpha[0, :, 1, :].mean(dim=-1).detach())
            elif self.use_self_comp:
                z = z_self
                alpha_self_sum = alpha_self_sum + 1.0
                if return_aux:
                    alpha_self_steps.append(x.new_ones((n,)))
                    alpha_inter_steps.append(x.new_zeros((n,)))
            elif self.use_inter_comp:
                z = z_inter
                alpha_inter_sum = alpha_inter_sum + 1.0
                if return_aux:
                    alpha_self_steps.append(x.new_zeros((n,)))
                    alpha_inter_steps.append(x.new_ones((n,)))
            else:
                z = torch.zeros_like(u)
                if return_aux:
                    alpha_self_steps.append(x.new_zeros((n,)))
                    alpha_inter_steps.append(x.new_zeros((n,)))

            u = r * u - consumption + self.compensation_strength * k * z
            h = o * a  # Exact CBLSTM-SNP output form.
            outputs.append(self.dropout(h))
            gate_k_sum = gate_k_sum + k.mean()
            gate_r_sum = gate_r_sum + r.mean()
            gate_c_sum = gate_c_sum + c.mean()

        hidden_seq = torch.stack(outputs, dim=1)  # [B,L,N,D]
        per_var = hidden_seq.permute(0, 2, 1, 3).contiguous().view(b, n, length * self.hidden_dim)
        delta = self.forecast_head(per_var).transpose(1, 2).contiguous()
        prediction = last_observed.unsqueeze(1) + delta

        if not return_aux:
            return prediction
        denom = float(max(1, length))
        aux = {
            "alpha_self": float((alpha_self_sum / denom).detach().cpu()),
            "alpha_inter": float((alpha_inter_sum / denom).detach().cpu()),
            "gate_k": float((gate_k_sum / denom).detach().cpu()),
            "gate_r": float((gate_r_sum / denom).detach().cpu()),
            "gate_c": float((gate_c_sum / denom).detach().cpu()),
            "diagnostics": {
                "alpha_self": torch.stack(alpha_self_steps, dim=0).detach().cpu().numpy(),
                "alpha_inter": torch.stack(alpha_inter_steps, dim=0).detach().cpu().numpy(),
                "interaction_attention": torch.stack(attention_steps, dim=0).detach().cpu().numpy(),
                "message_norm": torch.stack(message_norm_steps, dim=0).detach().cpu().numpy(),
                "neighbor_idx": self.neighbor_idx.detach().cpu().numpy(),
                "neighbor_mask": self.neighbor_mask.detach().cpu().numpy(),
            },
        }
        return prediction, aux


def build_model(input_len, pred_len, n_vars, graph, model_cfg, ablation=None):
    ablation = ablation or {}
    return MICSNPv2(
        input_len=input_len,
        pred_len=pred_len,
        n_vars=n_vars,
        graph=graph,
        neurons=int(ablation.get("neurons", model_cfg.get("neurons", 8))),
        heads=int(ablation.get("heads", model_cfg.get("heads", 4))),
        dropout=float(model_cfg.get("dropout", 0.1)),
        use_temporal_encoder=bool(ablation.get("use_temporal_encoder", model_cfg.get("use_temporal_encoder", True))),
        use_interaction=bool(ablation.get("use_interaction", True)),
        use_self_comp=bool(ablation.get("use_self_comp", True)),
        use_inter_comp=bool(ablation.get("use_inter_comp", True)),
        interaction_mode=ablation.get("interaction_mode", model_cfg.get("interaction_mode", "dynamic")),
        interaction_prior_strength=float(model_cfg.get("interaction_prior_strength", 0.5)),
        compensation_strength=float(ablation.get("compensation_strength", model_cfg.get("compensation_strength", 1.0))),
        allocation_prior=float(ablation.get("allocation_prior", model_cfg.get("allocation_prior", 0.5))),
    )
