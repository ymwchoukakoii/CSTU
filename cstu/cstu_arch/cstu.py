import math

import torch
from torch import nn

from .mask import Mask
from .graphwavenet import GraphWaveNet


class CSTU(nn.Module):
    """Spatio-Temporal-Decoupled Masked Pre-training for Traffic Forecasting"""

    def __init__(self, dataset_name, pre_trained_tmae_path,pre_trained_smae_path, mask_args, backend_args, fusion_args=None):
        super().__init__()
        self.dataset_name = dataset_name
        self.pre_trained_tmae_path = pre_trained_tmae_path
        self.pre_trained_smae_path = pre_trained_smae_path
        fusion_args = fusion_args or {}
        self.fusion_pool_len = int(fusion_args.get("pool_len", 1))
        self.use_fusion_gate = bool(fusion_args.get("use_gate", False))
        self.gate_type = fusion_args.get("gate_type", "scaled_residual")
        self.use_temporal_pretrain = bool(fusion_args.get("use_temporal_pretrain", True))
        self.use_spatial_pretrain = bool(fusion_args.get("use_spatial_pretrain", True))
        if not self.use_temporal_pretrain and not self.use_spatial_pretrain:
            raise ValueError("At least one pre-trained branch must be enabled.")
        if self.use_fusion_gate and not (self.use_temporal_pretrain and self.use_spatial_pretrain):
            raise ValueError("Residual fusion gate requires both temporal and spatial pre-trained branches.")
        if self.fusion_pool_len < 1:
            raise ValueError("fusion_args['pool_len'] must be >= 1.")
        if self.gate_type != "scaled_residual":
            raise ValueError("Only gate_type='scaled_residual' is enabled in this stable branch.")
        node_prior = fusion_args.get("node_prior", None)
        self.use_node_aware_fusion = node_prior is not None
        self.node_prior_scale = float(fusion_args.get("node_prior_scale", 0.5))
        if self.node_prior_scale < 0:
            raise ValueError("fusion_args['node_prior_scale'] must be >= 0.")
        if self.use_node_aware_fusion:
            node_prior = torch.as_tensor(node_prior, dtype=torch.float32).view(1, -1, 1)
            self.register_buffer("node_prior", node_prior)

        dynamic_node_residual = bool(fusion_args.get("dynamic_node_residual", False))
        node_static_prior = fusion_args.get("node_static_prior", None)
        self.use_dynamic_node_residual = dynamic_node_residual
        if self.use_dynamic_node_residual:
            if node_static_prior is None:
                raise ValueError("dynamic_node_residual requires fusion_args['node_static_prior'].")
            node_static_prior = torch.as_tensor(node_static_prior, dtype=torch.float32).view(1, -1)
            self.register_buffer("node_static_prior", node_static_prior)
            node_mix_init = float(fusion_args.get("node_mix_init", 0.7))
            node_residual_max = float(fusion_args.get("node_residual_max", 0.5))
            if not 0.0 < node_mix_init < 1.0:
                raise ValueError("fusion_args['node_mix_init'] must be in (0, 1).")
            if not 0.0 < node_residual_max <= 1.0:
                raise ValueError("fusion_args['node_residual_max'] must be in (0, 1].")
            self.node_residual_max = node_residual_max
            self.node_mix_logit = nn.Parameter(torch.tensor(math.log(node_mix_init / (1.0 - node_mix_init))))
            # Starts at zero so the first update matches the scaled-residual baseline.
            self.node_residual_raw = nn.Parameter(torch.tensor(0.0))
        # iniitalize 
        self.tmae = Mask(**mask_args) if self.use_temporal_pretrain else None
        self.smae = Mask(**mask_args) if self.use_spatial_pretrain else None

        embed_dim = mask_args["embed_dim"]
        if self.use_fusion_gate:
            self.fusion_gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Sigmoid()
            )
            self.temporal_res_scale = nn.Parameter(torch.tensor(float(fusion_args.get("temporal_res_scale", 0.0))))
            self.spatial_res_scale = nn.Parameter(torch.tensor(float(fusion_args.get("spatial_res_scale", 0.0))))

        self.backend = GraphWaveNet(**backend_args)

        # load pre-trained model
        self.load_pre_trained_model()


    def load_pre_trained_model(self):
        """Load pre-trained model"""

        # load parameters
        if self.use_temporal_pretrain:
            checkpoint_dict = torch.load(self.pre_trained_tmae_path)
            self.tmae.load_state_dict(checkpoint_dict["model_state_dict"])
            for param in self.tmae.parameters():
                param.requires_grad = False
            self.tmae.eval()

        if self.use_spatial_pretrain:
            checkpoint_dict = torch.load(self.pre_trained_smae_path)
            self.smae.load_state_dict(checkpoint_dict["model_state_dict"])
            self.smae.spatial = True
            for param in self.smae.parameters():
                param.requires_grad = False
            self.smae.eval()

    def pool_hidden_states(self, hidden_states):
        pool_len = min(self.fusion_pool_len, hidden_states.size(2))
        return hidden_states[:, :, -pool_len:, :].mean(dim=2)

    def dynamic_node_score(self, history_data):
        """Measure each node's short-term flow variation within the current sample."""
        flow = history_data[..., 0]
        variation = (flow[:, 1:, :] - flow[:, :-1, :]).abs().mean(dim=1)
        mean = variation.mean(dim=1, keepdim=True)
        std = variation.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return torch.sigmoid((variation - mean) / std)
        
    def forward(self, history_data: torch.Tensor, long_history_data: torch.Tensor, future_data: torch.Tensor, batch_seen: int, epoch: int, **kwargs) -> torch.Tensor:
        """Feed forward of CSTU.

        Args:
            history_data (torch.Tensor): Short-term historical data. shape: [B, L, N, 3]
            long_history_data (torch.Tensor): Long-term historical data. shape: [B, L * P, N, 3]

        Returns:
            torch.Tensor: prediction with shape [B, N, L].
        """

        # reshape
        short_term_history = history_data     # [B, L, N, 1]

        batch_size, _, num_nodes, _ = history_data.shape

        with torch.no_grad():
            if self.use_temporal_pretrain:
                hidden_states_t = self.tmae(long_history_data[..., [0]])
                hidden_states_t = self.pool_hidden_states(hidden_states_t)
            if self.use_spatial_pretrain:
                hidden_states_s = self.smae(long_history_data[..., [0]])
                hidden_states_s = self.pool_hidden_states(hidden_states_s)

        if self.use_fusion_gate:
            fusion_input = torch.cat((hidden_states_t, hidden_states_s), dim=-1)
            gate = self.fusion_gate(fusion_input)
            temporal_scale = torch.sigmoid(self.temporal_res_scale) * 2.0
            spatial_scale = torch.sigmoid(self.spatial_res_scale) * 2.0
            if self.use_dynamic_node_residual:
                dynamic_score = self.dynamic_node_score(history_data)
                static_weight = torch.sigmoid(self.node_mix_logit)
                importance = static_weight * self.node_static_prior + (1.0 - static_weight) * dynamic_score
                residual_strength = self.node_residual_max * torch.tanh(self.node_residual_raw)
                node_weight = 1.0 + residual_strength * (2.0 * importance - 1.0)
                node_weight = node_weight.unsqueeze(-1)
            elif self.use_node_aware_fusion:
                node_weight = 1.0 + self.node_prior_scale * self.node_prior
            else:
                node_weight = 1.0
            hidden_states_t = hidden_states_t + temporal_scale * node_weight * gate * hidden_states_t
            hidden_states_s = hidden_states_s + spatial_scale * node_weight * (1.0 - gate) * hidden_states_s
        else:
            gate = None
        if self.use_temporal_pretrain and self.use_spatial_pretrain:
            hidden_states = torch.cat((hidden_states_t, hidden_states_s), dim=-1)
            pretrain_mode = "both"
        elif self.use_temporal_pretrain:
            hidden_states = hidden_states_t
            pretrain_mode = "temporal"
        else:
            hidden_states = hidden_states_s
            pretrain_mode = "spatial"
        y_hat = self.backend(
            short_term_history,
            hidden_states=hidden_states,
            pretrain_mode=pretrain_mode,
        ).transpose(1, 2).unsqueeze(-1)

        if gate is not None and epoch is not None:
            return y_hat, gate
        return y_hat
